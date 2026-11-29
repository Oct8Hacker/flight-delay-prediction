import json
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from flightdelay.config import load_config


@pytest.fixture
def project(tmp_path, monkeypatch):
    from flightdelay import benchmark

    cfg = replace(load_config(), paths={"processed": tmp_path, "reports": tmp_path / "reports"},
                  n_trials=2, tune_sample_frac=0.5)
    monkeypatch.setattr(benchmark, "load_config", lambda: cfg)
    monkeypatch.setattr(benchmark, "TUNED_DIR", tmp_path / "tuned")
    dates = pd.date_range("2023-12-01", "2024-05-10", freq="6h", tz="UTC")
    labels = np.arange(len(dates)) % 3 == 0
    df = pd.DataFrame({"sched_dep_utc": dates, "late": labels.astype(int),
                       "g1_distance": np.arange(len(dates)), "dep_delay_min": labels * 20})
    for horizon in (6, 1):
        df.to_parquet(tmp_path / f"features_T{horizon}h.parquet")

    def make_splits(frame, cfg):
        assert frame.sched_dep_utc.max() <= cfg.dev_end
        dates = frame.sched_dep_utc
        folds = []
        for month in cfg.val_months:
            start = pd.Timestamp(month, tz="UTC")
            train = np.flatnonzero(dates < start - pd.Timedelta(days=1))
            valid = np.flatnonzero((dates >= start) & (dates < start + pd.offsets.MonthBegin()))
            folds.append((train, valid))
        return SimpleNamespace(folds=folds, dev_idx=np.arange(len(frame)))

    def sample(idx, df, *, frac=None, n=None, seed):
        size = n if n is not None else round(len(idx) * frac)
        return np.sort(np.random.default_rng(seed).choice(idx, size, replace=False))

    split = ModuleType("flightdelay.split")
    split.make_splits = make_splits
    split.time_stratified_sample = sample
    monkeypatch.setitem(sys.modules, split.__name__, split)
    return tmp_path


def test_tune_persists_selected_settings_and_validation_trials(project):
    import optuna
    from scripts import tune

    tune.main(["--checkpoint", "6", "--model", "decision_tree"])
    settings = json.loads((project / "tuned/decision_tree_T6h.json").read_text())
    assert 3 <= settings["max_depth"] <= 20
    db, = (project / "reports/tuning").glob("*.db")
    study, = optuna.get_all_study_summaries(storage=tune.storage_url(db))
    assert study.n_trials == 2
    assert study.best_trial.params == settings
def test_benchmark_preserves_both_checkpoints_on_retry(project):
    from scripts import run_cv, tune

    for horizon in ("1", "6"):
        args = ["--checkpoint", horizon, "--model", "majority"]
        tune.main(args)
        run_cv.main(args)
    run_cv.main(args)
    rows = pd.read_csv(project / "reports/tables/cv_raw.csv")
    assert len(rows) == 2 * 4 * 3
    assert not rows.duplicated(["checkpoint", "model", "fold", "seed"]).any()
    assert set(rows.checkpoint) == {1, 6}
    assert np.allclose(rows.dmc_at_10, np.ceil(0.1 * np.array([124,116,124,120]))[rows.fold]
                       / np.array([124,116,124,120])[rows.fold])

def test_pca_tuning_smoke_on_one_predictor(project):
    from scripts import run_cv, tune

    args = ["--checkpoint", "6", "--model", "pca_logreg"]
    tune.main(args)
    params = json.loads((project / "tuned/pca_logreg_T6h.json").read_text())
    assert 0 < params["n_components"] < 1
    run_cv.main(args)
    rows = pd.read_csv(project / "reports/tables/cv_raw.csv")
    assert len(rows) == 12
    assert set(rows.model) == {"pca_logreg"}
    assert np.isfinite(rows.pr_auc).all()
