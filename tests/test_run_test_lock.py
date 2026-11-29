import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from flightdelay.config import load_config
from flightdelay.test_run import HoldoutAlreadyUsed, RunInProgress, claim_lock, exclusive_run, run_test

MODELS = ["majority", "hist_rate", "decision_tree"]


@pytest.fixture
def setup(tmp_path):
    """A tiny features file per checkpoint over the whole window, tuned params and CV results."""
    cfg = load_config()
    paths = {**cfg.paths, "processed": tmp_path / "processed", "reports": tmp_path / "reports"}
    cfg = dataclasses.replace(cfg, paths=paths)
    paths["processed"].mkdir()
    t = pd.date_range(cfg.window_start, cfg.window_end, freq="7h", tz="UTC")
    rng = np.random.default_rng(0)
    in_test = np.asarray(t >= cfg.test_start)
    late = np.where(in_test, 1, rng.random(len(t)) < 0.2).astype("int8")  # test rows all late
    frame = pd.DataFrame({
        "flight_id": np.arange(len(t), dtype="int64"),
        "sched_dep_utc": t,
        "origin": pd.Categorical(rng.choice(["ATL", "ORD"], len(t))),
        "late": late,
        "dep_delay_min": np.where(late == 1, 40.0, 0.0).astype("float32"),
        "g1_origin": pd.Categorical(rng.choice(["ATL", "ORD"], len(t))),
        "g1_hour_local": t.hour.to_numpy().astype("int8"),
        "g1_distance": rng.normal(600, 100, len(t)).astype("float32"),
        "g2_rate_carrier_origin_hour": rng.random(len(t)).astype("float32"),
        "g4_wx_missing": (rng.random(len(t)) < 0.1).astype("int8"),
    })
    for h in cfg.checkpoint_hours:
        frame.to_parquet(paths["processed"] / f"features_T{h}h.parquet")

    tuned = tmp_path / "tuned"
    tuned.mkdir()
    params = {"majority": {}, "hist_rate": {}, "decision_tree": {"max_depth": 3}}
    for h in cfg.checkpoint_hours:
        for m, p in params.items():
            (tuned / f"{m}_T{h}h.json").write_text(json.dumps(p))
    cv = pd.DataFrame([dict(model=m, checkpoint=h, fold=f, seed=seed, pr_auc=s)
                       for h in cfg.checkpoint_hours
                       for m, s in zip(MODELS, [0.2, 0.3, 0.4])
                       for f in range(len(cfg.val_months)) for seed in cfg.seeds])
    cv_path = tmp_path / "cv_raw.csv"
    cv.to_csv(cv_path, index=False)
    return cfg, tuned, cv_path, frame


def _run(setup, **kw):
    cfg, tuned, cv_path, _ = setup
    return run_test(cfg, MODELS, tuned_dir=tuned, cv_path=cv_path, **kw)


def test_writes_metrics_predictions_and_lock(setup):
    cfg, *_ , frame = setup
    metrics = _run(setup)
    out = cfg.paths["reports"] / "test"
    assert len(metrics) == len(MODELS) * len(cfg.seeds) * len(cfg.checkpoint_hours)
    assert (out / "test_metrics.csv").exists()
    n_test = int(((frame.sched_dep_utc >= cfg.test_start) & (frame.sched_dep_utc <= cfg.test_end)).sum())
    lock = json.loads((out / "LOCK").read_text())
    assert lock["status"] == "complete"
    assert lock["test_start"] == str(cfg.test_start)
    assert lock["n_test"] == {str(h): n_test for h in cfg.checkpoint_hours}
    assert set(metrics["n_test"]) == {n_test}
    for h in cfg.checkpoint_hours:
        pred = pd.read_parquet(out / f"test_predictions_T{h}h.parquet")
        assert len(pred) == n_test
        assert pred.sched_dep_utc.min() >= cfg.test_start
        assert pred.sched_dep_utc.max() <= cfg.test_end
        assert {f"p_{m}_s{s}" for m in MODELS for s in cfg.seeds} <= set(pred.columns)
        assert {"g1_hour_local", "g4_wx_missing"} <= set(pred.columns)


def test_refuses_second_run_without_force(setup):
    _run(setup)
    with pytest.raises(HoldoutAlreadyUsed):
        _run(setup)
    _run(setup, force=True)


def test_lock_is_claimed_even_if_the_run_crashes(setup):
    cfg, tuned, cv_path, _ = setup
    (tuned / f"decision_tree_T{cfg.checkpoint_hours[0]}h.json").write_text(json.dumps({"max_depth": -5}))
    with pytest.raises(Exception):
        _run(setup)
    lock = json.loads((cfg.paths["reports"] / "test" / "LOCK").read_text())
    assert lock["status"] == "started"
    with pytest.raises(HoldoutAlreadyUsed):
        _run(setup)


def test_missing_inputs_fail_before_claiming_lock(setup):
    cfg, tuned, cv_path, _ = setup
    (tuned / f"hist_rate_T{cfg.checkpoint_hours[-1]}h.json").unlink()
    with pytest.raises(FileNotFoundError):
        _run(setup)
    assert not (cfg.paths["reports"] / "test" / "LOCK").exists()


def test_refit_sees_only_development_labels(setup):
    """Test rows are all late; a model fitted on dev only must predict the dev late rate."""
    cfg, *_, frame = setup
    _run(setup)
    dev = frame[frame.sched_dep_utc <= cfg.dev_end]
    pred = pd.read_parquet(cfg.paths["reports"] / "test" / f"test_predictions_T{cfg.checkpoint_hours[0]}h.parquet")
    np.testing.assert_allclose(pred["p_majority_s0"], dev.late.mean(), rtol=1e-5)


def test_sample_only_models_train_on_a_sample(setup):
    cfg, tuned, cv_path, _ = setup
    cfg = dataclasses.replace(cfg, sample_only_models=("decision_tree",), sample_only_rows=200)
    metrics = run_test(cfg, MODELS, tuned_dir=tuned, cv_path=cv_path)
    assert set(metrics.loc[metrics.model == "decision_tree", "n_train"]) == {200}
    assert (metrics.loc[metrics.model == "majority", "n_train"] > 200).all()


def test_analyses_get_best_cv_model(setup):
    seen = []
    _run(setup, analyses=lambda **kw: seen.append((kw["checkpoint"], kw["best_model"])))
    cfg = setup[0]
    assert seen == [(h, "decision_tree") for h in cfg.checkpoint_hours]


def test_failed_explanation_preserves_all_holdout_metrics(setup, monkeypatch, caplog):
    from flightdelay.analysis import explain
    from scripts.run_test import make_analyses

    cfg = setup[0]
    out = cfg.paths["reports"] / "test"
    explanation = explain.shap_summary

    def fail_first_explanation(estimator, sample, path):
        # Both checkpoints must be scored and persisted before an explanation can run.
        assert set(pd.read_csv(out / "test_metrics.csv")["checkpoint"]) == set(cfg.checkpoint_hours)
        assert all((out / f"test_predictions_T{h}h.parquet").is_file() for h in cfg.checkpoint_hours)
        if path.name == "shap_decision_tree_T6h.png":
            raise RuntimeError("injected explanation failure")
        return explanation(estimator, sample, path)

    monkeypatch.setattr(explain, "shap_summary", fail_first_explanation)
    metrics = _run(setup, analyses=make_analyses())

    assert set(metrics["checkpoint"]) == set(cfg.checkpoint_hours)
    assert len(pd.read_csv(out / "test_metrics.csv")) == len(metrics)
    lock = json.loads((out / "LOCK").read_text())
    assert lock["status"] == "complete"
    assert lock["analysis_status"] == "incomplete"
    assert lock["analysis_failures"] == [{
        "checkpoint": 6, "artifact": "shap_decision_tree_T6h.png",
        "error": "RuntimeError: injected explanation failure",
    }]
    assert "shap_decision_tree_T6h.png" in caplog.text
    assert (out / "shap_decision_tree_T1h.png").is_file()
    for h in cfg.checkpoint_hours:
        assert (out / f"calibration_T{h}h.csv").is_file()
        assert (out / f"slices_T{h}h.csv").is_file()
    with pytest.raises(HoldoutAlreadyUsed):
        _run(setup)


def test_unexpected_analysis_callback_exception_is_isolated(setup):
    attempted = []

    def analyses(*, checkpoint, **kwargs):
        attempted.append(checkpoint)
        if checkpoint == 6:
            raise RuntimeError("unexpected callback failure")

    cfg = setup[0]
    metrics = _run(setup, analyses=analyses)
    assert attempted == list(cfg.checkpoint_hours)
    assert set(metrics["checkpoint"]) == set(cfg.checkpoint_hours)
    lock = json.loads((cfg.paths["reports"] / "test" / "LOCK").read_text())
    assert lock["status"] == "complete"
    assert lock["analysis_status"] == "incomplete"
    assert lock["analysis_failures"][0]["artifact"] == "analysis_callback"


def test_claim_lock_is_exclusive(tmp_path):
    claim_lock(tmp_path / "LOCK", {"a": 1}, force=False)
    with pytest.raises(HoldoutAlreadyUsed):
        claim_lock(tmp_path / "LOCK", {"a": 1}, force=False)


def test_forced_run_cannot_replace_an_active_run(setup):
    cfg = setup[0]
    out = cfg.paths["reports"] / "test"
    with exclusive_run(out / ".running"):  # another run in progress
        with pytest.raises(RunInProgress):
            _run(setup, force=True)
        assert not (out / "LOCK").exists()
    _run(setup)  # released afterwards


@pytest.mark.parametrize("damage", ["garbage", "missing_column", "naive_time", "etc_utc_alias"])
def test_bad_feature_file_fails_before_lock(setup, damage):
    cfg, *_, frame = setup
    path = cfg.paths["processed"] / f"features_T{cfg.checkpoint_hours[-1]}h.parquet"
    if damage == "garbage":
        path.write_bytes(b"not a parquet file")
    elif damage == "missing_column":
        frame.drop(columns=["dep_delay_min"]).to_parquet(path)
    elif damage == "naive_time":
        frame.assign(sched_dep_utc=frame.sched_dep_utc.dt.tz_localize(None)).to_parquet(path)
    else:  # split.make_splits only accepts tz "UTC", so the alias must fail before LOCK
        frame.assign(sched_dep_utc=frame.sched_dep_utc.dt.tz_convert("Etc/UTC")).to_parquet(path)
    with pytest.raises(ValueError):
        _run(setup)
    assert not (cfg.paths["reports"] / "test" / "LOCK").exists()


def test_incomplete_cv_coverage_fails_before_lock(setup):
    cfg, tuned, cv_path, _ = setup
    cv = pd.read_csv(cv_path)
    cv = cv[~((cv.model == "hist_rate") & (cv.checkpoint == cfg.checkpoint_hours[-1]) & (cv.seed == 2))]
    cv.to_csv(cv_path, index=False)
    with pytest.raises(ValueError, match="hist_rate"):
        _run(setup)
    assert not (cfg.paths["reports"] / "test" / "LOCK").exists()


def test_cli_has_no_model_subset_option():
    import runpy

    cli = runpy.run_path("scripts/run_test.py")
    with pytest.raises(SystemExit):
        cli["main"](["--model", "majority"])
