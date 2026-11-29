import sys
from types import ModuleType

import pandas as pd
import pytest


@pytest.mark.parametrize(
    ("probability", "expected_brier"),
    [(0.5, 0.25), (0.75, 0.3125)],
)
def test_reliability_bin_and_brier_for_four_flights(probability, expected_brier):
    from flightdelay.analysis.calibration import calibration_report

    bins, brier = calibration_report([0, 1, 0, 1], [probability] * 4)

    assert bins[["count", "mean_prediction", "observed_rate"]].to_dict("records") == [
        {"count": 4, "mean_prediction": probability, "observed_rate": 0.5}
    ]
    assert brier == pytest.approx(expected_brier)


def test_reliability_bins_keep_both_probability_endpoints():
    from flightdelay.analysis.calibration import calibration_report

    bins, brier = calibration_report([0, 1], [0.0, 1.0])

    assert bins[["count", "mean_prediction", "observed_rate"]].to_dict("records") == [
        {"count": 1, "mean_prediction": 0.0, "observed_rate": 0.0},
        {"count": 1, "mean_prediction": 1.0, "observed_rate": 1.0},
    ]
    assert brier == 0.0


@pytest.mark.parametrize("checkpoint", [6, 1])
def test_final_run_writes_calibration_for_each_model(tmp_path, monkeypatch, checkpoint):
    from scripts.run_test import make_analyses

    # The separately planned analyses are still missing on main.
    slices = ModuleType("flightdelay.analysis.slices")
    slices.slice_metrics = lambda *_args, **_kwargs: pd.DataFrame()
    explain = ModuleType("flightdelay.analysis.explain")
    explain.shap_summary = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, slices.__name__, slices)
    monkeypatch.setitem(sys.modules, explain.__name__, explain)

    predictions = pd.DataFrame({
        "late": [0, 1, 0, 1],
        "sched_dep_utc": pd.date_range("2024-05-02", periods=4, tz="UTC"),
        "p_majority_s0": [0.5] * 4,
        "p_hist_rate_s0": [0.75] * 4,
        "p_lightgbm_s0": [0.0, 0.75, 0.0, 0.75],
        "p_lightgbm_s1": [0.25, 1.0, 0.25, 1.0],
    })
    make_analyses()(
        checkpoint=checkpoint, predictions=predictions, test=pd.DataFrame(index=predictions.index),
        feature_cols=[], best_model="lightgbm", estimator=None, out_dir=tmp_path,
    )

    report = pd.read_csv(tmp_path / f"calibration_T{checkpoint}h.csv")
    assert report.groupby("model")["count"].sum().to_dict() == {
        "majority": 4, "hist_rate": 4, "lightgbm": 4,
    }
    assert report.groupby("model")["brier"].first().to_dict() == pytest.approx({
        "majority": 0.25, "hist_rate": 0.3125, "lightgbm": 0.015625,
    })
    assert report["checkpoint"].unique().tolist() == [checkpoint]
    assert (tmp_path / f"calibration_T{checkpoint}h.png").read_bytes().startswith(b"\x89PNG")
