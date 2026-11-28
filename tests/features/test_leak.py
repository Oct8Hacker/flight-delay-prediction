"""Tests for the reusable leak checks in ``flightdelay.features.leak``.

Each check is shown passing on an honest builder and failing on a deliberately leaky one,
so a green run means the check can actually catch the leak it is meant to catch.
"""
import datetime
import zoneinfo

import dateutil.tz
import numpy as np
import pandas as pd
import pytest

from flightdelay.features.leak import (
    ASOF_PREFIX,
    FLIGHT_OUTCOMES,
    UNDATED_OUTCOMES,
    WEATHER_OUTCOMES,
    LeakError,
    _aligned_T,
    _is_utc,
    _vary_rows,
    aligned_T,
    asof_col,
    assert_asof_before_T,
    assert_no_future_dependence,
    corrupt_after,
    edge_case_sample,
    find_asof_violations,
    find_future_dependence,
    is_utc,
    known_in_advance,
    strip_asof,
)
from tests.fixtures.synthetic import _AIRPORTS, make_synthetic_flights, make_synthetic_weather

T0 = pd.Timestamp("2024-03-06 12:00", tz="UTC")
MIN = pd.Timedelta(minutes=1)


def _frame(values, asof, T=T0):
    idx = pd.Index([10, 11, 12])
    feats = pd.DataFrame({"g9_x": values, asof_col("g9_x"): pd.to_datetime(asof, utc=True)}, index=idx)
    return feats, pd.Series(T, index=idx)


# ---------------------------------------------------------------- time helpers


_NAIVE = pd.to_datetime(["2024-01-06 12:00", "2024-07-06 12:00"])  # winter and summer


_GENUINE_UTC = [
    pytest.param("UTC", id="pandas 'UTC'"),
    pytest.param("Etc/UTC", id="'Etc/UTC'"),
    pytest.param(zoneinfo.ZoneInfo("UTC"), id="ZoneInfo('UTC')"),
    pytest.param(zoneinfo.ZoneInfo("Etc/UTC"), id="ZoneInfo('Etc/UTC')"),
    pytest.param(datetime.timezone.utc, id="datetime.timezone.utc"),
    pytest.param(dateutil.tz.UTC, id="dateutil tz.UTC"),
]


@pytest.mark.parametrize("tz", _GENUINE_UTC)
def test_is_utc_accepts_every_utc_representation(tz):
    assert is_utc(pd.Series(_NAIVE.tz_localize(tz)))


@pytest.mark.parametrize("tz", ["UTC", "Etc/UTC"])
def test_is_utc_accepts_any_resolution(tz):
    assert is_utc(pd.Series(_NAIVE.tz_localize(tz)).astype(f"datetime64[s, {tz}]"))


def test_is_utc_accepts_pytz_utc():
    pytz = pytest.importorskip("pytz")
    assert is_utc(pd.Series(_NAIVE.tz_localize(pytz.utc)))


@pytest.mark.parametrize("tz", ["Europe/London", "Etc/GMT", "GMT", "America/Chicago", "Etc/GMT+5", "Asia/Kolkata"])
def test_is_utc_rejects_other_zones_even_at_a_zero_offset(tz):
    # Europe/London and GMT are at UTC+0 in winter but are not UTC
    assert not is_utc(pd.Series(_NAIVE.tz_localize(tz)))


@pytest.mark.parametrize("values", [_NAIVE, ["2024-03-06 12:00Z"], [1.0]], ids=["naive", "strings", "floats"])
def test_is_utc_rejects_values_without_a_time_zone(values):
    assert not is_utc(pd.Series(values))


@pytest.mark.parametrize("tz", ["Etc/UTC", "UTC"])
def test_aligned_T_returns_canonical_utc(tz):
    T = pd.Series(_NAIVE.tz_localize(tz), index=[1, 2])
    out = aligned_T(T, pd.Index([2, 1]))
    assert str(out.dt.tz) == "UTC"
    assert out.tolist() == [T[2], T[1]]


def test_aligned_T_reindexes_to_the_feature_rows():
    T = pd.Series(pd.to_datetime(["2024-03-06 10:00Z", "2024-03-06 11:00Z", "2024-03-06 12:00Z"]),
                  index=[7, 3, 5])
    out = aligned_T(T, pd.Index([5, 7]))
    assert out.index.tolist() == [5, 7]
    assert out.tolist() == [T[5], T[7]]
    assert is_utc(out)


@pytest.mark.parametrize("T, index, message", [
    (pd.Series(pd.to_datetime(["2024-03-06 12:00"]), index=[1]), [1], "tz-aware UTC"),
    (pd.Series(pd.to_datetime(["2024-03-06 12:00"]).tz_localize("America/Chicago"), index=[1]), [1],
     "tz-aware UTC"),
    (pd.Series(pd.to_datetime(["2024-03-06 12:00Z"]), index=[1]), [1, 2], "no checkpoint"),
    (pd.Series(pd.to_datetime(["2024-03-06 12:00Z", None], utc=True), index=[1, 2]), [1, 2], "missing"),
])
def test_aligned_T_rejects_bad_checkpoints(T, index, message):
    with pytest.raises(ValueError, match=message):
        aligned_T(T, pd.Index(index))


def test_private_aliases_still_point_to_the_public_helpers():
    # #18 (G4 weather) imports the old names; drop this test with the aliases.
    assert _is_utc is is_utc and _aligned_T is aligned_T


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
    bad = corrupt_after(flights, cutoff, FLIGHT_OUTCOMES, seed=0, rows_known_in_advance=True)
    assert bad.dtypes.equals(flights.dtypes)
    dep_future = flights["actual_dep_utc"] > cutoff
    arr_future = flights["actual_arr_utc"] > cutoff
    # the past (and the instant T itself) is untouched, apart from the undated flags
    past = ~dep_future & ~arr_future
    dated = [c for c in flights.columns if c not in UNDATED_OUTCOMES]
    pd.testing.assert_frame_equal(bad.loc[past, dated], flights.loc[past, dated])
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
    bad = corrupt_after(flights, T, FLIGHT_OUTCOMES, seed=0, rows_known_in_advance=True)
    # each flight's own departure is after its own T, so every own outcome is scrambled
    assert (bad["dep_delay_min"] != flights["dep_delay_min"]).all()


def test_corrupt_after_event_exactly_at_cutoff_is_kept(flights):
    cutoff = flights["actual_dep_utc"].iloc[100]
    bad = corrupt_after(flights, cutoff, FLIGHT_OUTCOMES, seed=0)
    assert bad["dep_delay_min"].iloc[100] == flights["dep_delay_min"].iloc[100]


@pytest.mark.parametrize("hours", [6, 1])
def test_corruption_passes_honest_builders(flights, hours):
    # the previous leg is chosen from the raw schedule, whose rows are known in advance
    schedule = _with_cancellations(flights)
    targets = schedule.loc[~schedule["cancelled"]]
    T = _T(targets, hours)
    for build in (prev_delay_builder, prev_arr_builder):
        assert_no_future_dependence(build, targets, schedule, T, FLIGHT_OUTCOMES, sample=40, seed=hours,
                                    tz=_AIRPORTS, rows_known_in_advance=True)


@pytest.mark.parametrize("hours", [6, 1])
def test_previous_leg_from_the_cleaned_table_fails(flights, hours):
    # The cleaned table has no cancelled flights, and a flight that has not departed by T may
    # still be cancelled. Choosing the previous leg there uses which rows exist after T.
    T = _T(flights, hours)
    with pytest.raises(LeakError, match="gx_prev_dep_delay"):
        assert_no_future_dependence(prev_delay_builder, flights, flights, T, FLIGHT_OUTCOMES, sample=40,
                                    seed=hours, tz=_AIRPORTS)


def test_corruption_catches_unmasked_prev_leg(flights):
    T = _T(flights, 6)
    leaky = lambda t, f, T: prev_delay_builder(t, f, T, masked=False)  # noqa: E731
    problems = find_future_dependence(leaky, flights, flights, T, FLIGHT_OUTCOMES, sample=40, seed=0,
                                      tz=_AIRPORTS)
    assert problems, "the unmasked previous-leg delay must be caught"
    assert {col for _, col in problems} >= {"gx_prev_dep_delay"}
    with pytest.raises(LeakError, match="gx_prev_dep_delay"):
        assert_no_future_dependence(leaky, flights, flights, T, FLIGHT_OUTCOMES, sample=40, seed=0,
                                    tz=_AIRPORTS)


def test_corruption_catches_target_own_outcome(flights):
    T = _T(flights, 1)
    with pytest.raises(LeakError, match="gx_own"):
        assert_no_future_dependence(own_delay_builder, flights, flights, T, FLIGHT_OUTCOMES, sample=5,
                                    tz=_AIRPORTS)


def test_corruption_works_for_weather_events(flights):
    weather = make_synthetic_weather(flights)
    T = _T(flights, 1)
    assert_no_future_dependence(latest_obs_builder, flights, weather, T, WEATHER_OUTCOMES, sample=40,
                                tz=_AIRPORTS)
    peek = lambda t, w, T: latest_obs_builder(t, w, T, direction="forward")  # noqa: E731
    with pytest.raises(LeakError, match="gx_wind"):
        assert_no_future_dependence(peek, flights, weather, T, WEATHER_OUTCOMES, sample=40, tz=_AIRPORTS)


def test_corruption_sample_is_deterministic(flights):
    T = _T(flights, 6)
    leaky = lambda t, f, T: prev_delay_builder(t, f, T, masked=False)  # noqa: E731
    a = find_future_dependence(leaky, flights, flights, T, FLIGHT_OUTCOMES, sample=20, seed=3,
                               tz=_AIRPORTS)
    b = find_future_dependence(leaky, flights, flights, T, FLIGHT_OUTCOMES, sample=20, seed=3,
                               tz=_AIRPORTS)
    assert a == b


# ---------------------------------------------------------------- undated outcomes (diverted, cancelled)


def test_undated_outcomes_are_listed():
    assert set(UNDATED_OUTCOMES) == {"diverted", "cancelled"}
    dated = {c for cols in FLIGHT_OUTCOMES.values() for c in cols}
    assert not dated & set(UNDATED_OUTCOMES)


def _with_cancellations(flights):
    """A raw-schedule-like table: the cleaned flights plus a few cancelled rows."""
    f = flights.copy()
    f["cancelled"] = False
    f.loc[f.index % 7 == 3, "cancelled"] = True
    # a cancelled flight never departs or arrives
    for c in ["actual_dep_utc", "actual_arr_utc", "dep_delay_min", "arr_delay_min"]:
        f.loc[f["cancelled"], c] = pd.NA
    return f


def test_undated_flags_are_scrambled_for_every_row(flights):
    sched = _with_cancellations(flights)
    bad = corrupt_after(sched, pd.Timestamp("2030-01-01", tz="UTC"), FLIGHT_OUTCOMES, seed=0,
                        rows_known_in_advance=True)
    assert (bad["cancelled"] != sched["cancelled"]).all()
    assert (bad["diverted"] != sched["diverted"]).all()


def skip_cancelled_prev_builder(targets, schedule, T):
    """Leaky: picks the previous leg among *non-cancelled* flights. Whether a flight will be
    cancelled is not known at T, so the choice of leg itself uses the future."""
    honest_prev = prev_delay_builder(targets, schedule.loc[~schedule["cancelled"]], T)
    return honest_prev.reindex(targets.index)


def prev_diverted_builder(targets, flights, T):
    """Leaky: exposes the previous leg's diverted flag, which has no timestamp."""
    f = flights.dropna(subset=["tail"]).sort_values(["tail", "sched_dep_utc"], kind="stable")
    prev = f.groupby("tail")["diverted"].shift().reindex(targets.index)
    out = pd.DataFrame({"gx_prev_diverted": prev.astype("float")}, index=targets.index)
    out[asof_col("gx_prev_diverted")] = known_in_advance(targets.index).where(prev.notna())
    return out


def test_corruption_flags_reading_cancelled_of_other_flights(flights):
    sched = _with_cancellations(flights)
    targets = sched.loc[~sched["cancelled"]]
    T = _T(targets, 1)
    with pytest.raises(LeakError, match="gx_prev_dep_delay"):
        assert_no_future_dependence(skip_cancelled_prev_builder, targets, sched, T, sample=40,
                                    tz=_AIRPORTS, rows_known_in_advance=True)
    # the honest builder, which keeps cancelled legs in the schedule, passes on the same data
    assert_no_future_dependence(prev_delay_builder, targets, sched, T, sample=40, tz=_AIRPORTS,
                                rows_known_in_advance=True)


def test_corruption_flags_reading_diverted(flights):
    T = _T(flights, 1)
    with pytest.raises(LeakError, match="gx_prev_diverted"):
        assert_no_future_dependence(prev_diverted_builder, flights, flights, T, sample=40, tz=_AIRPORTS)


# ---------------------------------------------------------------- which rows exist
#
# A cleaned-flights row exists only if the flight was not cancelled, which is known only once it
# has departed. So the corruption check also drops cleaned rows that depart after T (or never)
# and adds not-yet-departed ones. Rows of the raw schedule are known in advance and never change.


def next_hour_count_builder(targets, events, T):
    """Departures scheduled at the target's origin in the hour after T. The schedule is known in
    advance, so the count is stamped as such, but it is honest only on the raw schedule."""
    count = np.zeros(len(targets))
    origin = targets["origin"].to_numpy()
    T_ns = T.reindex(targets.index).dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
    for ap, grp in events.groupby("origin"):
        sched = np.sort(grp["sched_dep_utc"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]"))
        m = origin == ap
        hi = np.searchsorted(sched, T_ns[m] + np.timedelta64(1, "h"), side="right")
        count[m] = hi - np.searchsorted(sched, T_ns[m], side="right")
    out = pd.DataFrame({"gx_sched_next1h": count}, index=targets.index)
    out[asof_col("gx_sched_next1h")] = known_in_advance(targets.index)
    return out


@pytest.mark.parametrize("hours", [6, 1])
def test_next_hour_count_from_the_cleaned_table_fails(flights, hours):
    T = _T(flights, hours)
    assert_asof_before_T(next_hour_count_builder(flights, flights, T), T)  # its stamps look fine
    with pytest.raises(LeakError, match="gx_sched_next1h"):
        assert_no_future_dependence(next_hour_count_builder, flights, flights, T, sample=40, seed=hours,
                                    tz=_AIRPORTS)


@pytest.mark.parametrize("hours", [6, 1])
def test_next_hour_count_from_the_raw_schedule_passes(flights, hours):
    schedule = _with_cancellations(flights)
    targets = schedule.loc[~schedule["cancelled"]]
    T = _T(targets, hours)
    assert_no_future_dependence(next_hour_count_builder, targets, schedule, T, sample=40, seed=hours,
                                tz=_AIRPORTS, rows_known_in_advance=True)


def test_corrupt_after_varies_cleaned_rows_that_depart_after_the_cutoff(flights):
    cutoff = pd.Timestamp("2024-03-08 12:00", tz="UTC")
    bad = corrupt_after(flights, cutoff, FLIGHT_OUTCOMES, seed=0)
    assert bad.dtypes.equals(flights.dtypes)
    departed = flights["actual_dep_utc"] <= cutoff
    # every row that departed by the cutoff is still there, apart from the undated flags unchanged
    dated = [c for c in flights.columns if c not in UNDATED_OUTCOMES]
    kept = bad.index.isin(flights.index)
    assert flights.index[departed].isin(bad.index).all()
    still = flights.index[departed & ~(flights["actual_arr_utc"] > cutoff)]
    pd.testing.assert_frame_equal(bad.loc[still, dated], flights.loc[still, dated])
    # some rows departing after the cutoff are dropped
    dropped = flights.index[~flights.index.isin(bad.index)]
    assert len(dropped) and (flights.loc[dropped, "actual_dep_utc"] > cutoff).all()
    # synthetic rows are added: not yet departed, scheduled after the cutoff, with new ids
    added = bad.loc[~kept]
    assert len(added) == len(dropped)
    assert (added["sched_dep_utc"] > cutoff).all() and (added["actual_dep_utc"] > cutoff).all()
    assert not added["flight_id"].isin(flights["flight_id"]).any()
    assert bad["flight_id"].is_unique and bad.index.is_unique


@pytest.mark.parametrize("seed", range(5))
def test_synthetic_rows_stay_scheduled_after_the_cutoff(flights, seed):
    # every unknown row is scheduled one minute after the cutoff, so any jitter towards the
    # past would put a synthetic copy before T
    cutoff = pd.Timestamp("2024-03-08 12:00", tz="UTC")
    tight = flights.iloc[:60].copy()
    tight["sched_dep_utc"] = cutoff + MIN
    tight["actual_dep_utc"] = cutoff + 5 * MIN
    bad = corrupt_after(tight, cutoff, FLIGHT_OUTCOMES, seed=seed)
    added = bad.loc[~bad.index.isin(tight.index)]
    assert len(added)
    assert (added["sched_dep_utc"] > cutoff).all() and (added["actual_dep_utc"] > cutoff).all()


@pytest.mark.parametrize("seed", range(5))
def test_synthetic_rows_of_early_departures_stay_departed_after_the_cutoff(flights, seed):
    # every unknown row is scheduled 20 minutes after the cutoff but pushed back 18 minutes
    # early, so keeping only its schedule after the cutoff would put its departure before T
    cutoff = pd.Timestamp("2024-03-08 12:00", tz="UTC")
    early = flights.iloc[:60].copy()
    early["sched_dep_utc"] = cutoff + 20 * MIN
    early["actual_dep_utc"] = cutoff + 2 * MIN
    early["actual_arr_utc"] = cutoff + 95 * MIN
    bad = corrupt_after(early, cutoff, FLIGHT_OUTCOMES, seed=seed)
    added = bad.loc[~bad.index.isin(early.index)]
    assert len(added)
    assert (added["sched_dep_utc"] > cutoff).all() and (added["actual_dep_utc"] > cutoff).all()
    # before the outcomes are scrambled, every timestamp of a copy moves by one jitter, so the
    # arrival moves with the departure
    varied, _ = _vary_rows(early, pd.Series(cutoff, index=early.index), np.random.default_rng(seed))
    copies = varied.loc[~varied.index.isin(early.index)]
    assert len(copies) and (copies["actual_dep_utc"] > cutoff).all()
    assert (copies["actual_arr_utc"] - copies["actual_dep_utc"] == 93 * MIN).all()
    assert (copies["sched_dep_utc"] - copies["actual_dep_utc"] == 18 * MIN).all()


def completed_days_builder(targets, flights, T, extra_days=0):
    """G2-style: network late rate over departures in the completed UTC days before T, stamped
    with the latest departure it counts. ``extra_days=1`` (leaky) also counts T's own day."""
    done = flights.dropna(subset=["actual_dep_utc"]).sort_values("actual_dep_utc")
    dep = done["actual_dep_utc"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
    cum_late = np.concatenate([[0], np.cumsum(done["late"].to_numpy(dtype="int64"))])
    until = (T.reindex(targets.index).dt.floor("D") + pd.Timedelta(days=extra_days))
    n = np.searchsorted(dep, until.dt.tz_localize(None).to_numpy("datetime64[ns]"), side="left")
    out = pd.DataFrame({"gx_rate_done": np.where(n > 0, cum_late[n] / np.maximum(n, 1), np.nan)},
                       index=targets.index)
    stamp = pd.Series(pd.NaT, index=targets.index, dtype="datetime64[ns, UTC]")
    stamp[n > 0] = done["actual_dep_utc"].to_numpy()[n[n > 0] - 1]
    out[asof_col("gx_rate_done")] = stamp
    return out


def _early_just_after_midnight(flights):
    """Every flight pushes back 20 minutes early, and a third of them are scheduled 00:30-00:50
    UTC, so at T = 00:10 UTC many not-yet-departed rows depart less than 30 minutes after T."""
    f = flights.copy()
    moved = f.index % 3 == 0
    slot = f["sched_dep_utc"].dt.floor("D") + pd.to_timedelta(30 + f.index % 21, unit="min")
    block = f["sched_arr_utc"] - f["sched_dep_utc"]
    f.loc[moved, "sched_dep_utc"] = slot[moved]
    f.loc[moved, "sched_arr_utc"] = slot[moved] + block[moved]
    f["dep_delay_min"] = -20.0
    f["actual_dep_utc"] = f["sched_dep_utc"] - 20 * MIN
    f["actual_arr_utc"] = f["actual_dep_utc"] + block
    f["late"] = np.int8(0)
    f.loc[f.index % 4 == 1, "late"] = np.int8(1)  # any outcome mix will do, it is never read past T
    return f.sort_values("sched_dep_utc")


def test_completed_days_rate_passes_with_T_just_after_midnight(flights):
    # Regression: synthetic copies of early departures used to be jittered to before T, here
    # into the previous UTC day, so an honest "completed days before T" rate changed.
    events = _early_just_after_midnight(flights)
    T = events["sched_dep_utc"].dt.floor("D") + 10 * MIN
    assert_asof_before_T(completed_days_builder(events, events, T), T)
    assert_no_future_dependence(completed_days_builder, events, events, T, FLIGHT_OUTCOMES,
                                sample=40, seed=0, tz=_AIRPORTS)


def test_completed_days_rate_that_counts_the_day_of_T_fails(flights):
    events = _early_just_after_midnight(flights)
    T = events["sched_dep_utc"].dt.floor("D") + 10 * MIN
    leaky = lambda t, f, T: completed_days_builder(t, f, T, extra_days=1)  # noqa: E731
    with pytest.raises(LeakError, match="gx_rate_done"):
        assert_no_future_dependence(leaky, events, events, T, FLIGHT_OUTCOMES, sample=40, seed=0,
                                    tz=_AIRPORTS)


def test_corrupt_after_never_varies_rows_known_in_advance(flights):
    schedule = _with_cancellations(flights)
    bad = corrupt_after(schedule, pd.Timestamp("2024-03-08 12:00", tz="UTC"), FLIGHT_OUTCOMES, seed=0,
                        rows_known_in_advance=True)
    assert bad.index.equals(schedule.index)
    sched_cols = ["flight_id", "tail", "origin", "dest", "sched_dep_utc", "sched_arr_utc"]
    pd.testing.assert_frame_equal(bad[sched_cols], schedule[sched_cols])


def test_targets_rows_are_never_varied(flights):
    seen = []

    def spy(targets, events, T):
        seen.append(targets.index)
        return next_hour_count_builder(targets, events, T)

    schedule = _with_cancellations(flights)
    targets = schedule.loc[~schedule["cancelled"]]
    find_future_dependence(spy, targets, schedule, _T(targets, 1), sample=3, tz=_AIRPORTS,
                           rows_known_in_advance=True)
    assert all(idx.equals(targets.index) for idx in seen)


# ---------------------------------------------------------------- stratified edge cases


def test_edge_case_sample_covers_every_stratum(flights):
    edges = edge_case_sample(flights, tz=_AIRPORTS, per_stratum=3, seed=0)
    assert set(edges) == {"nan_tail", "first_leg_of_day", "after_midnight_local", "dst_day"}
    assert all(len(idx) == 3 for idx in edges.values())
    assert flights.loc[edges["nan_tail"], "tail"].isna().all()
    for i in edges["after_midnight_local"]:
        assert flights.at[i, "sched_dep_utc"].tz_convert(_AIRPORTS[flights.at[i, "origin"]]).hour < 4
    for i in edges["dst_day"]:
        local = flights.at[i, "sched_dep_utc"].tz_convert(_AIRPORTS[flights.at[i, "origin"]])
        assert str(local.date()) == "2024-03-10"
        assert flights.at[i, "origin"] != "PHX"  # Phoenix has no DST
    for i in edges["first_leg_of_day"]:
        row = flights.loc[i]
        local_day = lambda s, o: s.tz_convert(_AIRPORTS[o]).date()  # noqa: E731
        same = flights[(flights["tail"] == row["tail"])]
        same = same[[local_day(s, o) == local_day(row.sched_dep_utc, row.origin)
                     for s, o in zip(same.sched_dep_utc, same.origin)]]
        assert row["sched_dep_utc"] == same["sched_dep_utc"].min()


def test_edge_case_sample_warns_without_tz(flights):
    with pytest.warns(UserWarning, match="after_midnight_local"):
        edges = edge_case_sample(flights, tz=None)
    assert set(edges) == {"nan_tail"}


def own_delay_if_no_tail_builder(targets, flights, T):
    """Leaks only on NaN-tail rows, which a small random sample can easily miss."""
    leak = targets["dep_delay_min"].where(targets["tail"].isna())
    out = pd.DataFrame({"gx_rare": leak}, index=targets.index)
    out[asof_col("gx_rare")] = known_in_advance(targets.index).where(leak.notna())
    return out


def test_edge_cases_are_always_checked(flights):
    T = _T(flights, 1)
    # no random targets at all: only the edge-case strata are checked, and they catch the leak
    problems = find_future_dependence(own_delay_if_no_tail_builder, flights, flights, T,
                                      sample=0, tz=_AIRPORTS)
    assert problems and {c for _, c in problems} == {"gx_rare"}
