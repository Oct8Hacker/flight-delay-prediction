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
