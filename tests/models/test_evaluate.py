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

def test_run_cv_uses_supplied_folds_and_seeds():
    from types import SimpleNamespace

    import pandas as pd

    from flightdelay.evaluate import run_cv

    df = pd.DataFrame({"g1_distance": range(8), "late": [0, 0, 0, 1, 1, 0, 1, 1],
                       "dep_delay_min": [0, 0, 0, 30, 60, 0, 20, 40]})
    splits = SimpleNamespace(folds=[(np.arange(4), np.arange(4, 8))])
    results = run_cv("majority", df, splits, {}, [0, 1], ["g1_distance"], checkpoint=6)
    assert results.seed.tolist() == [0, 1]
    assert results.checkpoint.tolist() == [6, 6]
    assert np.allclose(results.pr_auc, 0.75)
    assert np.allclose(results.brier, (3 * 0.75**2 + 0.25**2) / 4)

def test_run_cv_accepts_a_plain_feature_frame():
    from types import SimpleNamespace

    import pandas as pd

    from flightdelay.evaluate import run_cv

    df = pd.DataFrame({"g1_distance": range(4), "late": [0, 1, 1, 0],
                       "dep_delay_min": [0, 20, 30, 0]})
    splits = SimpleNamespace(folds=[([0, 1], [2, 3])])
    result = run_cv("majority", df, splits, {}, [0], ["g1_distance"])
    assert result.checkpoint.isna().all()
    df.attrs["checkpoint"] = 1
    assert run_cv("majority", df, splits, {}, [0], ["g1_distance"]).checkpoint.tolist() == [1]
