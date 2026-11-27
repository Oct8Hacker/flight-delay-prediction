"""Tests for the reusable leak checks in ``flightdelay.features.leak``.

Each check is shown passing on an honest builder and failing on a deliberately leaky one,
so a green run means the check can actually catch the leak it is meant to catch.
"""
import numpy as np
import pandas as pd
import pytest

from flightdelay.features.leak import (
    ASOF_PREFIX,
    FLIGHT_OUTCOMES,
    WEATHER_OUTCOMES,
    LeakError,
    asof_col,
    assert_asof_before_T,
    assert_no_future_dependence,
    corrupt_after,
    find_asof_violations,
    find_future_dependence,
    known_in_advance,
    strip_asof,
)
from tests.fixtures.synthetic import make_synthetic_flights, make_synthetic_weather

T0 = pd.Timestamp("2024-03-06 12:00", tz="UTC")
MIN = pd.Timedelta(minutes=1)


def _frame(values, asof, T=T0):
    idx = pd.Index([10, 11, 12])
    feats = pd.DataFrame({"g9_x": values, asof_col("g9_x"): pd.to_datetime(asof, utc=True)}, index=idx)
    return feats, pd.Series(T, index=idx)


# ---------------------------------------------------------------- as-of check


def test_asof_col_naming():
    assert asof_col("g5_prev_dep_delay") == "asof__g5_prev_dep_delay"
    assert ASOF_PREFIX == "asof__"


def test_asof_at_or_before_T_passes():
    feats, T = _frame([1.0, 2.0, 3.0], [T0 - pd.Timedelta(hours=2), T0 - MIN, T0])
    assert find_asof_violations(feats, T).empty
    assert_asof_before_T(feats, T)


def test_asof_one_minute_after_T_fails():
    feats, T = _frame([1.0, 2.0, 3.0], [T0 - MIN, T0 + MIN, T0 + MIN])
    v = find_asof_violations(feats, T)
    assert v.to_dict("records") == [
        {"column": "g9_x", "problem": "as-of after T", "n_rows": 2, "example_index": 11}
    ]
    with pytest.raises(LeakError, match="g9_x"):
        assert_asof_before_T(feats, T)


def test_feature_without_asof_column_fails():
    feats, T = _frame([1.0, 2.0, 3.0], [T0] * 3)
    feats["g9_y"] = 0.0
    assert find_asof_violations(feats, T)["problem"].tolist() == ["missing as-of column"]


def test_orphan_asof_column_fails():
    feats, T = _frame([1.0, 2.0, 3.0], [T0] * 3)
    feats[asof_col("g9_gone")] = T0
    v = find_asof_violations(feats, T)
    assert v[["column", "problem"]].values.tolist() == [["g9_gone", "as-of column without feature"]]


def test_missing_value_may_have_no_asof_but_present_value_may_not():
    feats, T = _frame([np.nan, 2.0, 3.0], [pd.NaT, pd.NaT, T0])
    v = find_asof_violations(feats, T)
    assert v.to_dict("records") == [
        {"column": "g9_x", "problem": "value without as-of", "n_rows": 1, "example_index": 11}
    ]


def test_asof_must_be_utc_datetime():
    feats, T = _frame([1.0, 2.0, 3.0], [T0] * 3)
    feats[asof_col("g9_x")] = feats[asof_col("g9_x")].dt.tz_localize(None)
    assert find_asof_violations(feats, T)["problem"].tolist() == ["as-of is not a UTC timestamp"]


def test_known_in_advance_stamp_passes_any_T():
    idx = pd.Index([0, 1])
    feats = pd.DataFrame({"g1_hour": [5, 6]}, index=idx)
    feats[asof_col("g1_hour")] = known_in_advance(idx)
    assert find_asof_violations(feats, pd.Series(pd.Timestamp("2023-01-01", tz="UTC"), index=idx)).empty


def test_T_must_cover_every_row_and_be_utc():
    feats, T = _frame([1.0, 2.0, 3.0], [T0] * 3)
    with pytest.raises(ValueError, match="T"):
        find_asof_violations(feats, T.iloc[:2])
    with pytest.raises(ValueError, match="UTC"):
        find_asof_violations(feats, T.dt.tz_localize(None))


def test_strip_asof_keeps_only_features():
    feats, _ = _frame([1.0, 2.0, 3.0], [T0] * 3)
    assert strip_asof(feats).columns.tolist() == ["g9_x"]


# ---------------------------------------------------------------- toy builders (G5-like and G4-like)


def _prev_leg(flights):
    """Previous leg of the same tail by scheduled departure (the schedule is known in advance)."""
    f = flights.dropna(subset=["tail"]).sort_values(["tail", "sched_dep_utc"], kind="stable")
    prev = f.groupby("tail")[["actual_dep_utc", "dep_delay_min", "actual_arr_utc", "arr_delay_min"]].shift()
    return prev.reindex(flights.index)


def prev_delay_builder(targets, flights, T, masked=True):
    """Previous leg's departure delay. ``masked=False`` is the classic leak: no <= T check."""
    prev = _prev_leg(flights).reindex(targets.index)
    seen = prev["actual_dep_utc"] <= T if masked else prev["actual_dep_utc"].notna()
    out = pd.DataFrame(index=targets.index)
    out["gx_prev_dep_delay"] = prev["dep_delay_min"].where(seen)
    out[asof_col("gx_prev_dep_delay")] = prev["actual_dep_utc"].where(seen)
    return out


def prev_arr_builder(targets, flights, T, masked=True):
    prev = _prev_leg(flights).reindex(targets.index)
    seen = prev["actual_arr_utc"] <= T if masked else prev["actual_arr_utc"].notna()
    out = pd.DataFrame(index=targets.index)
    out["gx_prev_arr_delay"] = prev["arr_delay_min"].where(seen)
    out[asof_col("gx_prev_arr_delay")] = prev["actual_arr_utc"].where(seen)
    return out


def own_delay_builder(targets, flights, T):
    """Reads the target's own outcome: always a leak."""
    out = pd.DataFrame({"gx_own": targets["dep_delay_min"]}, index=targets.index)
    out[asof_col("gx_own")] = targets["actual_dep_utc"]
    return out


def latest_obs_builder(targets, weather, T, direction="backward"):
    q = pd.DataFrame({"origin": targets["origin"], "T": T, "row": targets.index}).sort_values("T")
    w = weather.sort_values("obs_utc")
    m = pd.merge_asof(q, w, left_on="T", right_on="obs_utc", left_by="origin", right_by="iata",
                      direction=direction).set_index("row").reindex(targets.index)
    out = pd.DataFrame({"gx_wind": m["wind_kt"]}, index=targets.index)
    out[asof_col("gx_wind")] = m["obs_utc"]
    return out


@pytest.fixture(scope="module")
def flights():
    return make_synthetic_flights()


def _T(flights, hours):
    return flights["sched_dep_utc"] - pd.Timedelta(hours=hours)


@pytest.mark.parametrize("hours", [6, 1])
def test_asof_check_passes_honest_and_catches_unmasked_prev_leg(flights, hours):
    T = _T(flights, hours)
    assert_asof_before_T(prev_delay_builder(flights, flights, T), T)
    assert_asof_before_T(prev_arr_builder(flights, flights, T), T)
    with pytest.raises(LeakError, match="gx_prev_arr_delay"):
        assert_asof_before_T(prev_arr_builder(flights, flights, T, masked=False), T)


# ---------------------------------------------------------------- corruption test


def test_corrupt_after_changes_only_future_outcomes(flights):
    cutoff = pd.Timestamp("2024-03-08 12:00", tz="UTC")
    bad = corrupt_after(flights, cutoff, FLIGHT_OUTCOMES, seed=0)
    assert bad.dtypes.equals(flights.dtypes)
    dep_future = flights["actual_dep_utc"] > cutoff
    arr_future = flights["actual_arr_utc"] > cutoff
    # the past (and the instant T itself) is untouched
    pd.testing.assert_frame_equal(bad[~dep_future & ~arr_future], flights[~dep_future & ~arr_future])
    # every future departure outcome changed, and its timestamp is still in the future
    assert (bad.loc[dep_future, "dep_delay_min"] != flights.loc[dep_future, "dep_delay_min"]).all()
    assert (bad.loc[dep_future, "late"] != flights.loc[dep_future, "late"]).all()
    assert (bad.loc[dep_future, "actual_dep_utc"] > cutoff).all()
    assert (bad.loc[arr_future, "actual_arr_utc"] > cutoff).all()
    # columns not tied to an outcome timestamp (the schedule) are untouched
    sched = ["flight_id", "tail", "origin", "dest", "sched_dep_utc", "sched_arr_utc"]
    pd.testing.assert_frame_equal(bad[sched], flights[sched])


def test_corrupt_after_accepts_per_row_cutoff(flights):
    T = _T(flights, 1)
    bad = corrupt_after(flights, T, FLIGHT_OUTCOMES, seed=0)
    # each flight's own departure is after its own T, so every own outcome is scrambled
    assert (bad["dep_delay_min"] != flights["dep_delay_min"]).all()


def test_corrupt_after_event_exactly_at_cutoff_is_kept(flights):
    cutoff = flights["actual_dep_utc"].iloc[100]
    bad = corrupt_after(flights, cutoff, FLIGHT_OUTCOMES, seed=0)
    assert bad["dep_delay_min"].iloc[100] == flights["dep_delay_min"].iloc[100]


@pytest.mark.parametrize("hours", [6, 1])
def test_corruption_passes_honest_builders(flights, hours):
    T = _T(flights, hours)
    for build in (prev_delay_builder, prev_arr_builder):
        assert_no_future_dependence(build, flights, flights, T, FLIGHT_OUTCOMES, sample=40, seed=hours)


def test_corruption_catches_unmasked_prev_leg(flights):
    T = _T(flights, 6)
    leaky = lambda t, f, T: prev_delay_builder(t, f, T, masked=False)  # noqa: E731
    problems = find_future_dependence(leaky, flights, flights, T, FLIGHT_OUTCOMES, sample=40, seed=0)
    assert problems, "the unmasked previous-leg delay must be caught"
    assert {col for _, col in problems} >= {"gx_prev_dep_delay"}
    with pytest.raises(LeakError, match="gx_prev_dep_delay"):
        assert_no_future_dependence(leaky, flights, flights, T, FLIGHT_OUTCOMES, sample=40, seed=0)


def test_corruption_catches_target_own_outcome(flights):
    T = _T(flights, 1)
    with pytest.raises(LeakError, match="gx_own"):
        assert_no_future_dependence(own_delay_builder, flights, flights, T, FLIGHT_OUTCOMES, sample=5)


def test_corruption_works_for_weather_events(flights):
    weather = make_synthetic_weather(flights)
    T = _T(flights, 1)
    assert_no_future_dependence(latest_obs_builder, flights, weather, T, WEATHER_OUTCOMES, sample=40)
    peek = lambda t, w, T: latest_obs_builder(t, w, T, direction="forward")  # noqa: E731
    with pytest.raises(LeakError, match="gx_wind"):
        assert_no_future_dependence(peek, flights, weather, T, WEATHER_OUTCOMES, sample=40)


def test_corruption_sample_is_deterministic(flights):
    T = _T(flights, 6)
    leaky = lambda t, f, T: prev_delay_builder(t, f, T, masked=False)  # noqa: E731
    a = find_future_dependence(leaky, flights, flights, T, FLIGHT_OUTCOMES, sample=20, seed=3)
    b = find_future_dependence(leaky, flights, flights, T, FLIGHT_OUTCOMES, sample=20, seed=3)
    assert a == b
