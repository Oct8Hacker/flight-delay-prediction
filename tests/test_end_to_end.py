"""End-to-end check: synthetic flights -> merged feature builders -> CV -> one-time test -> tables.

Each stage has its own unit tests; this one checks that the stages fit together (column names,
dtypes, file names, the CV-row contract between ``run_cv``, ``run_test`` and ``make_tables``)
before the real run, where a crash inside ``run_test`` would already have used up the test set.

The feature frame is joined here from the builders that are on ``main`` (G1, G2, G3, G5). Once
the dataset build (#10) and G4 weather (#18) merge, this should call ``build_features`` instead.
"""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from flightdelay.config import load_config
from flightdelay.evaluate import run_cv
from flightdelay.features.congestion import build_g3_congestion
from flightdelay.features.history import build_g2_history
from flightdelay.features.leak import strip_asof
from flightdelay.features.rotation import build_g5_rotation
from flightdelay.features.schedule import build_g1_schedule
from flightdelay.models.registry import MODEL_NAMES
from flightdelay.split import make_splits
from flightdelay.test_run import META_COLS, run_test
from tests.fixtures.synthetic import _AIRPORTS, make_synthetic_flights

# Small settings so 11 models x 4 folds x 3 seeds x 2 checkpoints stay quick; the point here is
# that every model runs through every stage, not how well it scores.
SMALL_PARAMS = {
    "majority": {},
    "hist_rate": {},
    "decision_tree": {"max_depth": 4, "min_samples_leaf": 20},
    "random_forest": {"n_estimators": 10, "max_depth": 4},
    "logreg": {},
    "pca_logreg": {"n_components": 5},
    "adaboost": {"n_estimators": 10},
    "sklearn_gb": {"n_estimators": 10, "max_depth": 2},
    "xgboost": {"n_estimators": 10, "max_depth": 3},
    "lightgbm": {"n_estimators": 10, "num_leaves": 7},
    "catboost": {"iterations": 10, "depth": 3},
}


def _features(flights: pd.DataFrame, h: float, cfg) -> pd.DataFrame:
    """What ``build_features`` will produce: META columns + every merged G group, per target row."""
    T = flights["sched_dep_utc"] - pd.Timedelta(hours=h)
    groups = [
        build_g1_schedule(flights, tz=_AIRPORTS),
        build_g2_history(flights, flights, T, cfg=cfg),
        build_g3_congestion(flights, flights, T, cfg.congestion_window_h,
                            late_threshold_min=cfg.late_threshold_min),
        build_g5_rotation(flights, flights, T, tz=_AIRPORTS, max_gap_h=cfg.rotation_max_gap_h),
    ]
    return pd.concat([flights[META_COLS], *map(strip_asof, groups)], axis=1)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    cfg = load_config()
    cfg = dataclasses.replace(cfg, paths={**cfg.paths, "processed": root / "processed",
                                          "reports": root / "reports"})
    cfg.paths["processed"].mkdir()
    days = (cfg.window_end - cfg.window_start).days + 1
    flights = make_synthetic_flights(n_days=days, n_airports=4, n_tails=6, seed=0, start="2023-01-01")

    tuned = root / "tuned"
    tuned.mkdir()
    cv_rows, frames = [], {}
    for h in cfg.checkpoint_hours:
        frame = _features(flights, h, cfg)
        frame.to_parquet(cfg.paths["processed"] / f"features_T{h}h.parquet")
        frames[h] = frame = pd.read_parquet(cfg.paths["processed"] / f"features_T{h}h.parquet")
        splits = make_splits(frame, cfg)
        cols = frame.filter(regex=r"^g[1-5]_").columns.tolist()
        for name in MODEL_NAMES:
            (tuned / f"{name}_T{h}h.json").write_text(json.dumps(SMALL_PARAMS[name]))
            cv_rows.append(run_cv(name, frame, splits, SMALL_PARAMS[name], cfg.seeds, cols,
                                  checkpoint=h))
    cv = pd.concat(cv_rows, ignore_index=True)
    tables = cfg.paths["reports"] / "tables"
    tables.mkdir(parents=True)
    cv.to_csv(tables / "cv_raw.csv", index=False)

    from scripts.run_test import make_analyses

    metrics = run_test(cfg, MODEL_NAMES, tuned_dir=tuned, analyses=make_analyses())
    return cfg, flights, frames, cv, metrics


def test_every_merged_group_reaches_the_feature_file(pipeline):
    _, flights, frames, *_ = pipeline
    for frame in frames.values():
        assert len(frame) == len(flights)
        prefixes = {c[:3] for c in frame.columns if c[:1] == "g"}
        assert {"g1_", "g2_", "g3_", "g5_"} <= prefixes
        assert not [c for c in frame.columns if c.startswith("asof__")]


def test_cv_covers_every_model_fold_and_seed(pipeline):
    cfg, _, _, cv, _ = pipeline
    expected = len(MODEL_NAMES) * len(cfg.val_months) * len(cfg.seeds) * len(cfg.checkpoint_hours)
    assert len(cv) == expected
    assert cv[["roc_auc", "pr_auc", "brier"]].notna().all().all()
    assert cv["pr_auc"].between(0, 1).all()


def test_test_run_scores_every_model_once(pipeline):
    cfg, flights, _, _, metrics = pipeline
    out = cfg.paths["reports"] / "test"
    lock = json.loads((out / "LOCK").read_text())
    assert lock["status"] == "complete"
    assert lock["analysis_status"] == "complete"
    assert lock["analysis_failures"] == []
    n_test = int(flights.sched_dep_utc.between(cfg.test_start, cfg.test_end).sum())
    assert lock["n_test"] == {str(h): n_test for h in cfg.checkpoint_hours}
    assert set(metrics["model"]) == set(MODEL_NAMES)
    assert len(metrics) == len(MODEL_NAMES) * len(cfg.seeds) * len(cfg.checkpoint_hours)
    for h in cfg.checkpoint_hours:
        pred = pd.read_parquet(out / f"test_predictions_T{h}h.parquet")
        p = pred.filter(regex=r"^p_")
        assert p.shape[1] == len(MODEL_NAMES) * len(cfg.seeds)
        assert np.isfinite(p.to_numpy()).all() and p.to_numpy().min() >= 0 and p.to_numpy().max() <= 1
        slices = pd.read_csv(out / f"slices_T{h}h.csv")
        assert set(slices["model"]) == set(MODEL_NAMES)
        assert (slices.groupby(["model", "dimension"])["n_flights"].sum() == n_test).all()
        best = lock["best_model_by_cv"][str(h)]
        assert (out / f"shap_{best}_T{h}h.png").is_file()
        assert (out / f"calibration_T{h}h.png").is_file()


def test_make_tables_writes_final_tables(pipeline, monkeypatch):
    cfg, *_ = pipeline
    import scripts.make_tables as make_tables

    monkeypatch.setattr(make_tables, "load_config", lambda: cfg)
    make_tables.main()
    tables = cfg.paths["reports"] / "tables"
    for kind in ("cv", "test"):
        for ext in ("csv", "md", "tex"):
            assert (tables / f"results_{kind}.{ext}").exists()
        assert not list(tables.glob(f"results_{kind}_provisional.*"))
    assert "scored once" in (tables / "results_test.md").read_text(encoding="utf-8")
