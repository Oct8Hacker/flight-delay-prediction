import numpy as np
import pytest

from flightdelay.evaluate import score


def test_perfect_ranking_captures_longest_delay():
    minutes = [-5] * 18 + [20, 80]
    result = score(np.array(minutes) >= 15, [0.1] * 18 + [0.7, 0.9], minutes)
    assert result["roc_auc"] == result["pr_auc"] == result["dmc_at_10"] == 1
    assert result["brier"] == pytest.approx((18 * 0.01 + 0.09 + 0.01) / 20)


def test_tied_baseline_matches_prevalence_and_random_capture():
    minutes = np.arange(100)
    result = score(minutes >= 80, np.full(100, 0.2), minutes)
    assert result["pr_auc"] == pytest.approx(0.2)
    assert result["dmc_at_10"] == pytest.approx(0.1)
