from dataclasses import replace

import pandas as pd
import pytest

from flightdelay.config import load_config
from flightdelay.features.build import write_features


@pytest.fixture
def analysis_data(tmp_path):
    cfg = load_config()
    cfg = replace(
        cfg, val_months=("2024-01-01",), seeds=(0, 1), time_curve_hours=(12, 6, 3, 1, 0.5),
        paths={**cfg.paths, "processed": tmp_path / "features", "reports": tmp_path / "reports"},
    )
    dates = (
        list(pd.date_range("2023-12-01", periods=4, tz="UTC"))
        + list(pd.date_range("2024-01-01", periods=4, tz="UTC"))
        + [cfg.test_start]
    )
    frame = pd.DataFrame({
        "flight_id": [f"flight-{i}" for i in range(len(dates))],
        "sched_dep_utc": dates,
        # Invalid holdout label makes an accidental fit or score on that row fail.
        "late": [0, 1, 0, 1, 0, 1, 0, 1, 999],
        "dep_delay_min": [0, 25, 0, 25, 0, 25, 0, 25, 0],
        "g1_distance": [500, 500, 700, 700, 500, 500, 700, 700, 500],
        "g2_rate_carrier_origin_hour": [0.2] * len(dates),
        "g3_overdue": [0, 2, 0, 2, 0, 2, 0, 2, 0],
        "g4_ts": [0] * len(dates),
        "g5_prev_arr_delay": [0] * len(dates),
    })
    return cfg, frame


def test_ladder_adds_congestion_and_keeps_the_baselines(analysis_data):
    from flightdelay.analysis.ladder import information_ladder

    cfg, frame = analysis_data
    write_features(frame, cfg, 6)
    runs = information_ladder(cfg, 6, {
        "majority": {}, "hist_rate": {}, "decision_tree": {"max_depth": 1},
    })

    assert len(runs) == (5 + 4 + 5) * 2
    assert set(runs["seed"]) == {0, 1}
    assert set(runs["checkpoint"]) == {6}
    assert set(runs.loc[runs["model"] == "hist_rate", "n_groups"]) == {2, 3, 4, 5}
    assert runs.loc[runs["model"] == "majority", "pr_auc"].tolist() == [0.5] * 10
    tree = runs.loc[runs["model"] == "decision_tree"].groupby("n_groups")["pr_auc"].mean()
    assert tree.to_dict() == {1: 0.5, 2: 0.5, 3: 1.0, 4: 1.0, 5: 1.0}


def test_lead_time_reuses_the_flights_after_reordering(analysis_data):
    from flightdelay.analysis.time_curve import time_curve

    cfg, frame = analysis_data
    for checkpoint in cfg.time_curve_hours:
        features = frame if checkpoint <= 3 else frame.assign(g3_overdue=0)
        if checkpoint == 1:
            features = features.drop(index=8)  # The holdout row is outside the matched cohort.
        write_features(features.sample(frac=1, random_state=int(checkpoint * 10)), cfg, checkpoint)

    runs = time_curve(cfg, {"decision_tree": {"max_depth": 1}}, reference_checkpoint=6)

    assert len(runs) == 5 * 2
    assert set(runs["seed"]) == {0, 1}
    assert set(runs["settings_checkpoint"]) == {6}
    assert runs.groupby("checkpoint")["pr_auc"].mean().to_dict() == {
        12: 0.5, 6: 0.5, 3: 1.0, 1: 1.0, 0.5: 1.0,
    }


def test_lead_time_rejects_a_missing_development_flight(analysis_data):
    from flightdelay.analysis.time_curve import time_curve

    cfg, frame = analysis_data
    for checkpoint in cfg.time_curve_hours:
        write_features(frame.drop(index=4) if checkpoint == 1 else frame, cfg, checkpoint)

    with pytest.raises(ValueError, match="same development flights"):
        time_curve(cfg, {"majority": {}}, reference_checkpoint=6)


def test_analysis_command_writes_fold_scores_summaries_and_figures(analysis_data, tmp_path, monkeypatch):
    from scripts import run_analysis

    cfg, frame = analysis_data
    for checkpoint in cfg.time_curve_hours:
        write_features(frame, cfg, checkpoint)
    tuned = tmp_path / "tuned"
    tuned.mkdir()
    for checkpoint in cfg.checkpoint_hours:
        (tuned / f"majority_T{checkpoint}h.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run_analysis, "load_config", lambda *_: cfg)

    run_analysis.main(["--model", "majority", "--tuned-dir", str(tuned)])

    out = cfg.paths["reports"] / "analysis"
    ladder = pd.read_csv(out / "ladder_cv.csv")
    curve = pd.read_csv(out / "time_curve_cv.csv")
    assert len(ladder) == 2 * 5 * 2
    assert len(curve) == 5 * 2
    assert pd.read_csv(out / "ladder_summary.csv")["pr_auc_mean"].tolist() == [0.5] * 10
    assert pd.read_csv(out / "time_curve_summary.csv")["roc_auc_std"].tolist() == [0.0] * 5
    for figure in ("ladder_T6h.png", "ladder_T1h.png", "time_curve.png"):
        assert (out / figure).read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("all_models", [False, True])
def test_lead_time_default_uses_best_cv_model_with_all_model_opt_in(
    analysis_data, tmp_path, monkeypatch, all_models,
):
    from scripts import run_analysis

    cfg, frame = analysis_data
    models = ["majority", "decision_tree"]
    for checkpoint in cfg.time_curve_hours:
        write_features(frame, cfg, checkpoint)
    tuned = tmp_path / "tuned"
    tuned.mkdir()
    for checkpoint in cfg.checkpoint_hours:
        for model in models:
            (tuned / f"{model}_T{checkpoint}h.json").write_text("{}", encoding="utf-8")
    if not all_models:
        cv_path = cfg.paths["reports"] / "tables" / "cv_raw.csv"
        cv_path.parent.mkdir(parents=True)
        pd.DataFrame([
            dict(checkpoint=h, model=model, fold=0, seed=seed,
                 pr_auc=0.8 if (model == "decision_tree") == (h == 6) else 0.5)
            for h in cfg.checkpoint_hours for model in models for seed in cfg.seeds
        ]).to_csv(cv_path, index=False)
    monkeypatch.setattr(run_analysis, "load_config", lambda *_: cfg)
    monkeypatch.setattr(run_analysis, "MODEL_NAMES", models)
    flags = ["--all-models"] if all_models else []

    run_analysis.main(["--tuned-dir", str(tuned), *flags])

    out = cfg.paths["reports"] / "analysis"
    assert set(pd.read_csv(out / "ladder_cv.csv")["model"]) == set(models)
    assert set(pd.read_csv(out / "time_curve_cv.csv")["model"]) == (
        set(models) if all_models else {"decision_tree"}
    )


@pytest.mark.parametrize(
    ("missing_feature", "missing_settings", "expected_file"),
    [(12, None, "features_T12h.parquet"), (None, 1, "majority_T1h.json")],
)
def test_missing_input_fails_before_writing_analysis_output(
    analysis_data, tmp_path, monkeypatch, missing_feature, missing_settings, expected_file,
):
    from scripts import run_analysis

    cfg, frame = analysis_data
    for checkpoint in cfg.time_curve_hours:
        if checkpoint != missing_feature:
            write_features(frame, cfg, checkpoint)
    tuned = tmp_path / "tuned"
    tuned.mkdir()
    for checkpoint in cfg.checkpoint_hours:
        if checkpoint != missing_settings:
            (tuned / f"majority_T{checkpoint}h.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run_analysis, "load_config", lambda *_: cfg)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("An analysis started with missing input files")

    monkeypatch.setattr(run_analysis, "information_ladder", unexpected_fit)
    monkeypatch.setattr(run_analysis, "time_curve", unexpected_fit)
    with pytest.raises(FileNotFoundError) as failure:
        run_analysis.main(["--model", "majority", "--tuned-dir", str(tuned)])

    assert expected_file in str(failure.value)
    assert not (cfg.paths["reports"] / "analysis").exists()


def test_default_curve_requires_cv_scores_for_each_candidate(analysis_data, tmp_path, monkeypatch):
    from scripts import run_analysis

    cfg, frame = analysis_data
    for checkpoint in cfg.time_curve_hours:
        write_features(frame, cfg, checkpoint)
    cv_path = cfg.paths["reports"] / "tables" / "cv_raw.csv"
    cv_path.parent.mkdir(parents=True)
    pd.DataFrame([
        dict(checkpoint=6, model="majority", fold=0, seed=seed, pr_auc=0.5)
        for seed in cfg.seeds
    ]).to_csv(cv_path, index=False)
    monkeypatch.setattr(run_analysis, "load_config", lambda *_: cfg)
    monkeypatch.setattr(run_analysis, "MODEL_NAMES", ["majority", "decision_tree"])

    with pytest.raises(ValueError, match="CV results are incomplete"):
        run_analysis.main(["--analysis", "time-curve", "--tuned-dir", str(tmp_path)])
