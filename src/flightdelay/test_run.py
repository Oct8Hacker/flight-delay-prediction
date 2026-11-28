"""The one-time test run: refit every tuned model on all development data, score the test period once.

Why "once" is enforced in code (brief §4.2): every look at the test set that changes a decision
turns it into a second validation set, and the reported score stops being an honest estimate of
the future. So:

* **The lock is claimed before any test row is read.** ``reports/test/LOCK`` is created with an
  exclusive open; if it already exists the run stops with :class:`HoldoutAlreadyUsed`. A run that
  crashes half-way still counts as a look (status stays ``started``), so re-running needs an
  explicit ``force=True`` / ``--force``, which is visible in git history.
* **Every input is checked before the lock is claimed** (tuned params, CV results, feature files),
  so a typo does not burn the one run.
* **Only development rows are used to fit** — scalers, encoders, PCA and model weights all come from
  ``dev_idx`` of :func:`flightdelay.split.make_splits`; test rows only receive ``predict_proba``.
* **What runs on test is fixed in advance:** the metrics of every model × seed × checkpoint, plus
  the analyses passed as ``analyses`` (calibration, weekly drift, slices, SHAP for the model with the
  best mean validation PR-AUC — chosen from CV, never from test).
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from flightdelay.config import REPO_ROOT, Config
from flightdelay.evaluate import score
from flightdelay.models.registry import build_model
from flightdelay.split import make_splits, time_stratified_sample

TUNED_DIR = REPO_ROOT / "configs" / "tuned"
META_COLS = ["flight_id", "sched_dep_utc", "origin", "late", "dep_delay_min"]
# kept in the predictions file so the test-period slices need no second read of the features
SLICE_COLS = ["g1_hour_local", "g4_ts", "g4_snow", "g4_wx_missing"]


class HoldoutAlreadyUsed(RuntimeError):
    """The test period has already been scored; pass ``force`` to score it again."""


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
    analyses: Callable[..., None] | None = None,
) -> pd.DataFrame:
    """Score the test period once for every model × seed × checkpoint; return the metric rows.

    Writes ``reports/test/{test_metrics.csv, test_predictions_T{h}h.parquet, LOCK}``.
    ``analyses`` (if given) is called once per checkpoint with keyword arguments
    ``checkpoint, predictions, test, feature_cols, best_model, estimator, out_dir``.
    """
    out_dir = cfg.paths["reports"] / "test"
    cv_path = Path(cv_path) if cv_path else cfg.paths["reports"] / "tables" / "cv_raw.csv"

    # 1) check every input before touching the test period
    checkpoints = list(cfg.checkpoint_hours)
    settings = {}
    for h in checkpoints:
        if not features_path(cfg, h).exists():
            raise FileNotFoundError(features_path(cfg, h))
        for m in models:
            settings[m, h] = json.loads(settings_path(tuned_dir, m, h).read_text(encoding="utf-8"))
    cv = pd.read_csv(cv_path)
    best = {h: best_cv_model(cv, h, models) for h in checkpoints}

    # 2) claim the one run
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
    rows, n_test = [], {}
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
                if m == best[h] and seed == cfg.seeds[0]:
                    best_estimator = est
        out_dir.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(out_dir / f"test_predictions_T{_h(h)}h.parquet", index=False)
        if analyses is not None:
            analyses(checkpoint=h, predictions=pred, test=test, feature_cols=cols,
                     best_model=best[h], estimator=best_estimator, out_dir=out_dir)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "test_metrics.csv", index=False)

    info.update(status="complete", n_test=n_test,
                finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    lock_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return metrics
