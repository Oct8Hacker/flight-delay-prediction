"""The one-time test run: refit every tuned model on all development data, score the test period once.

Why "once" is enforced in code (brief §4.2): every look at the test set that changes a decision
turns it into a second validation set, and the reported score stops being an honest estimate of
the future. So:

* **Two locks.** ``reports/test/.running`` is an OS file lock held for the whole run (forced runs
  too), so two runs can never overlap; the OS drops it if the process dies. ``reports/test/LOCK``
  is the durable marker, created with an exclusive open before any test row is read; if it
  exists the run stops with :class:`HoldoutAlreadyUsed`. A run that crashes half-way still counts
  as a look (status stays ``started``), so re-running needs an explicit ``force=True`` /
  ``--force``, which is recorded in LOCK.
* **Every input is checked before LOCK is claimed**, without reading any row: tuned params,
  full CV coverage (every model × checkpoint × fold × seed), and each feature file's Parquet
  footer/schema. A typo or a half-written file does not burn the one run.
* **Only development rows are used to fit** — scalers, encoders, PCA and model weights all come from
  ``dev_idx`` of :func:`flightdelay.split.make_splits`; test rows only receive ``predict_proba``.
* **What runs on test is fixed in advance:** the metrics of every model × seed × checkpoint, plus
  the analyses passed as ``analyses`` (calibration, weekly drift, slices, SHAP for the model with the
  best mean validation PR-AUC — chosen from CV, never from test).
* Predictions and metrics are saved for every checkpoint before analyses start. LOCK tracks
  scoring status and analysis status separately.
"""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from flightdelay.benchmark import atomic_output
from flightdelay.config import REPO_ROOT, Config
from flightdelay.evaluate import score
from flightdelay.models.registry import build_model
from flightdelay.split import make_splits, time_stratified_sample

TUNED_DIR = REPO_ROOT / "configs" / "tuned"
META_COLS = ["flight_id", "sched_dep_utc", "origin", "late", "dep_delay_min"]
# kept in the predictions file so the test-period slices need no second read of the features
SLICE_COLS = ["g1_hour_local", "g4_ts", "g4_snow", "g4_wx_missing"]
logger = logging.getLogger(__name__)


class HoldoutAlreadyUsed(RuntimeError):
    """The test period has already been scored; pass ``force`` to score it again."""


class RunInProgress(RuntimeError):
    """Another test run holds the process lock; ``force`` does not override it."""


@contextmanager
def exclusive_run(path: Path) -> Iterator[None]:
    """Hold an OS-level exclusive lock on ``path`` for the duration of the block."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise RunInProgress(f"{path} is locked: another test run is in progress") from None
    try:
        yield
    finally:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        f.close()


def _h(h: float) -> str:
    return str(int(h)) if float(h).is_integer() else str(h)


def features_path(cfg: Config, h: float) -> Path:
    return cfg.paths["processed"] / f"features_T{_h(h)}h.parquet"


def settings_path(tuned_dir: Path, model: str, h: float) -> Path:
    return Path(tuned_dir) / f"{model}_T{_h(h)}h.json"


def claim_lock(path: Path, info: dict, *, force: bool) -> None:
    """Create the lock file atomically; raise :class:`HoldoutAlreadyUsed` if it exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if force:
        path.unlink(missing_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise HoldoutAlreadyUsed(
            f"{path} exists: the test period was already scored. Re-run only with --force."
        ) from None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def check_features_file(path: Path) -> None:
    """Validate a feature file from its Parquet footer only (no rows are read)."""
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        schema = pq.read_schema(path)
    except (pa.ArrowException, OSError) as e:
        raise ValueError(f"{path} is not a readable Parquet file: {e}") from None
    missing = [c for c in META_COLS if c not in schema.names]
    if missing:
        raise ValueError(f"{path} lacks required columns {missing}")
    t = schema.field("sched_dep_utc").type
    # Same rule as split._utc_times: aliases like Etc/UTC would pass here but fail after LOCK.
    if not (pa.types.is_timestamp(t) and t.tz == "UTC"):
        raise ValueError(f"{path}: sched_dep_utc must be a UTC timestamp, got {t}")
    if not any(n[:3] in {f"g{k}_" for k in range(1, 6)} for n in schema.names):
        raise ValueError(f"{path} has no G1-G5 predictors")


def check_cv_coverage(cv: pd.DataFrame, models: Sequence[str], checkpoints, n_folds: int,
                      seeds: Sequence[int]) -> None:
    """Every model × checkpoint needs every fold × seed before a best model can be chosen."""
    want = {(f, s) for f in range(n_folds) for s in seeds}
    gaps = []
    for h in checkpoints:
        for m in models:
            rows = cv[(cv["model"] == m) & (cv["checkpoint"].astype(float) == float(h))]
            have = set(zip(rows["fold"].astype(int), rows["seed"].astype(int)))
            if not want <= have:
                gaps.append(f"{m} T-{_h(h)}h: {len(want & have)}/{len(want)}")
    if gaps:
        raise ValueError("CV results are incomplete: " + "; ".join(gaps))


def best_cv_model(cv: pd.DataFrame, h: float, models: Sequence[str]) -> str:
    """Model with the highest mean validation PR-AUC at checkpoint ``h`` (decided before test)."""
    rows = cv[(cv["checkpoint"].astype(float) == float(h)) & cv["model"].isin(models)]
    if rows.empty:
        raise ValueError(f"no CV results for checkpoint {h} and models {list(models)}")
    return rows.groupby("model")["pr_auc"].mean().idxmax()


def _load(cfg: Config, h: float) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    path = features_path(cfg, h)
    frame = pd.read_parquet(path, filters=[("sched_dep_utc", ">=", cfg.window_start),
                                           ("sched_dep_utc", "<=", cfg.test_end)])
    frame = frame.reset_index(drop=True)
    splits = make_splits(frame, cfg)
    cols = frame.filter(regex=r"^g[1-5]_").columns.tolist()
    if not cols:
        raise ValueError(f"no G1-G5 predictors in {path}")
    return frame.iloc[splits.dev_idx], frame.iloc[splits.test_idx], cols


def refit_and_predict(name: str, params: dict, dev: pd.DataFrame, test: pd.DataFrame,
                      cols: list[str], cfg: Config, seed: int):
    """Fit ``name`` on development rows (a fixed-size sample for slow models) and score test."""
    train = dev
    if name in cfg.sample_only_models and len(dev) > cfg.sample_only_rows:
        pos = time_stratified_sample(np.arange(len(dev)), dev.reset_index(drop=True),
                                     n=cfg.sample_only_rows, seed=seed)
        train = dev.iloc[pos]
    model = build_model(name, dict(params), seed)  # copy: some builders pop keys
    start = perf_counter()
    model.fit(train[cols], train["late"])
    fit_seconds = perf_counter() - start
    proba = model.predict_proba(test[cols])
    p = proba[:, np.asarray(model.classes_) == 1].sum(axis=1)
    return p, fit_seconds, len(train), model


def run_test(
    cfg: Config,
    models: Sequence[str],
    *,
    force: bool = False,
    tuned_dir: Path = TUNED_DIR,
    cv_path: Path | None = None,
    analyses: Callable[..., list[dict[str, str]] | None] | None = None,
) -> pd.DataFrame:
    """Score the test period once for every model × seed × checkpoint; return the metric rows.

    Writes ``reports/test/{test_metrics.csv, test_predictions_T{h}h.parquet, LOCK}``.
    After scoring is saved, ``analyses`` is called once per checkpoint with keyword arguments
    ``checkpoint, predictions, test, feature_cols, best_model, estimator, out_dir``.
    It may return records with an ``artifact`` and ``error`` for outputs that failed.
    """
    out_dir = cfg.paths["reports"] / "test"
    cv_path = Path(cv_path) if cv_path else cfg.paths["reports"] / "tables" / "cv_raw.csv"

    # 1) check every input before touching the test period
    checkpoints = list(cfg.checkpoint_hours)
    settings = {}
    for h in checkpoints:
        check_features_file(features_path(cfg, h))
        for m in models:
            settings[m, h] = json.loads(settings_path(tuned_dir, m, h).read_text(encoding="utf-8"))
    cv = pd.read_csv(cv_path)
    check_cv_coverage(cv, models, checkpoints, len(cfg.val_months), cfg.seeds)
    best = {h: best_cv_model(cv, h, models) for h in checkpoints}

    # 2) one run at a time (forced or not), then claim the durable marker
    with exclusive_run(out_dir / ".running"):
        return _scored_run(cfg, models, checkpoints, settings, best, force, analyses, out_dir)


def _scored_run(cfg, models, checkpoints, settings, best, force, analyses, out_dir) -> pd.DataFrame:
    lock_path = out_dir / "LOCK"
    info = {
        "status": "started",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_start": str(cfg.test_start),
        "test_end": str(cfg.test_end),
        "models": list(models),
        "seeds": list(cfg.seeds),
        "best_model_by_cv": {_h(h): m for h, m in best.items()},
        "forced": force,
    }
    claim_lock(lock_path, info, force=force)

    # 3) refit on dev, score test
    rows, n_test, pending = [], {}, {}
    for h in checkpoints:
        dev, test, cols = _load(cfg, h)
        n_test[_h(h)] = len(test)
        keep = META_COLS + [c for c in SLICE_COLS if c in test.columns]
        pred = test[keep].reset_index(drop=True)
        best_estimator = None
        for m in models:
            for seed in cfg.seeds:
                p, secs, n_train, est = refit_and_predict(m, settings[m, h], dev, test, cols, cfg, seed)
                pred[f"p_{m}_s{seed}"] = p.astype("float32")
                rows.append(dict(model=m, checkpoint=h, seed=seed,
                                 **score(test["late"], p, test["dep_delay_min"]),
                                 fit_seconds=secs, n_train=n_train, n_test=len(test)))
                if analyses is not None and m == best[h] and seed == cfg.seeds[0]:
                    best_estimator = est
        pred.to_parquet(out_dir / f"test_predictions_T{_h(h)}h.parquet", index=False)
        if analyses is not None:
            pending[h] = (best_estimator, cols)
        del dev, test, pred

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "test_metrics.csv", index=False)

    info.update(status="complete", n_test=n_test,
                finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                analysis_status="running" if analyses is not None else "skipped", analysis_failures=[])
    _write_status(lock_path, info)
    if analyses is not None:
        _run_analyses(cfg, best, pending, analyses, out_dir, info)
    return metrics


def _write_status(path: Path, info: dict) -> None:
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(info, indent=2), encoding="utf-8")


def _run_analyses(cfg, best, pending, analyses, out_dir, info) -> None:
    lock_path = out_dir / "LOCK"
    failures = info["analysis_failures"]
    for h, (estimator, feature_cols) in pending.items():
        artifact = "analysis_inputs"
        try:
            predictions = pd.read_parquet(out_dir / f"test_predictions_T{_h(h)}h.parquet")
            test = pd.read_parquet(features_path(cfg, h), filters=[
                ("sched_dep_utc", ">=", cfg.test_start), ("sched_dep_utc", "<=", cfg.test_end),
            ]).reset_index(drop=True)
            if not test["flight_id"].equals(predictions["flight_id"]):
                raise ValueError("Holdout feature rows do not match the saved flight predictions")
            artifact = "analysis_callback"
            problems = analyses(checkpoint=h, predictions=predictions, test=test, feature_cols=feature_cols,
                                best_model=best[h], estimator=estimator, out_dir=out_dir) or []
        except Exception as exc:
            problems = [{"artifact": artifact, "error": f"{type(exc).__name__}: {exc}"}]
        for problem in problems:
            failures.append({"checkpoint": h, **problem})
            logger.warning("T-%sh analysis failed for %s: %s", _h(h), problem["artifact"], problem["error"])
        if problems:
            _write_status(lock_path, info)
    info["analysis_status"] = "incomplete" if failures else "complete"
    _write_status(lock_path, info)
