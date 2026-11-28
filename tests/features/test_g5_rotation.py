"""G5 rotation: the same aircraft's earlier legs, as far as they are known at T.

Small hand-built chains pin down each rule. A brute-force recomputation and both leak checks
then run on the shared synthetic data.
"""
from functools import partial

import numpy as np
import pandas as pd
import pytest

from flightdelay.config import load_config
from flightdelay.features.leak import (
    LeakError,
    assert_asof_before_T,
    assert_no_future_dependence,
    strip_asof,
)
from flightdelay.features.rotation import G5_AUDIT_ROWS, G5_FEATURES, build_g5_rotation
from tests.fixtures.synthetic import _AIRPORTS, FLIGHTS_SCHEMA, make_synthetic_flights

TZ = {"ORD": "America/Chicago", "PHX": "America/Phoenix", "LAS": "America/Los_Angeles",
      "DEN": "America/Denver", "ATL": "America/New_York"}
H = pd.Timedelta(hours=1)
_cfg = load_config()
# every checkpoint the project uses: the model checkpoints plus the time-curve analysis
CHECKPOINTS = sorted(set(_cfg.checkpoint_hours) | set(_cfg.time_curve_hours), reverse=True)
MIN = pd.Timedelta(minutes=1)


def _utc(s):
    ts = pd.Timestamp(s)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def leg(tail, origin, dest, dep, arr, delay=0.0, arr_delay=None, diverted=False,
        cancelled=False, carrier="G4", flight_num=100, fl_date=None):
    """One cleaned-schema row. Times are UTC strings. ``arr_delay`` defaults to ``delay``.

    ``cancelled`` means cancelled with no recorded departure, and ``diverted`` means it never
    reached its destination. Legs cancelled after pushback, or diverted legs that did arrive,
    are built from raw BTS rows below (``_from_raw``)."""
    dep, arr = _utc(dep), _utc(arr)
    arr_delay = delay if arr_delay is None else arr_delay
    gone = cancelled or diverted
    return dict(
        fl_date=pd.Timestamp(fl_date) if fl_date else dep.tz_convert(TZ[origin]).tz_localize(None).normalize(),
        carrier=carrier, tail=tail, flight_num=flight_num, origin=origin, dest=dest,
        distance=1000.0, crs_elapsed_min=(arr - dep).total_seconds() / 60,
        sched_dep_utc=dep, sched_arr_utc=arr,
        actual_dep_utc=pd.NaT if cancelled else dep + pd.Timedelta(minutes=delay),
        actual_arr_utc=pd.NaT if gone else arr + pd.Timedelta(minutes=arr_delay),
        dep_delay_min=np.nan if cancelled else delay,
        arr_delay_min=np.nan if gone else arr_delay,
        diverted=diverted, late=int(not cancelled and delay >= 15), cancelled=cancelled,
    )


def table(*legs, start_id=0):
    df = pd.DataFrame(legs)
    df.insert(0, "flight_id", np.arange(start_id, start_id + len(df)))
    cancelled = df.pop("cancelled")
    return df.astype(FLIGHTS_SCHEMA), cancelled


def build(flights, hours=1.0, targets=None, **kw):
    targets = flights if targets is None else targets
    T = targets["sched_dep_utc"] - pd.Timedelta(hours=hours)
    out = build_g5_rotation(targets, flights, T, tz=TZ, **kw)
    assert_asof_before_T(out, T)  # every hand-built case must also pass the as-of check
    return out


# Base chain for the Allegiant tail N323NV: prev ORD->PHX 16:00-19:00Z, target PHX->ORD 20:00Z.
# At T-1h, T = 19:00Z.
def chain(prev_delay=0.0, prev_arr_delay=None, diverted=False, tail="N323NV"):
    flights, _ = table(
        leg(tail, "ORD", "PHX", "2024-03-06 16:00", "2024-03-06 19:00", prev_delay, prev_arr_delay,
            diverted=diverted),
        leg(tail, "PHX", "ORD", "2024-03-06 20:00", "2024-03-06 23:00", flight_num=101),
    )
    return flights


def target_row(out):
    return out.iloc[1]


# ---------------------------------------------------------------- output contract


def test_columns_index_and_audit_rows():
    flights = chain()
    flights.index = flights.index + 100  # non-default index must be kept
    out = build(flights)
    assert out.index.equals(flights.index)
    assert strip_asof(out).columns.tolist() == G5_FEATURES
    assert all(c.startswith("g5_") for c in G5_FEATURES)
    rows = {r[0]: r for r in G5_AUDIT_ROWS}
    assert set(rows) == set(G5_FEATURES)
    types = ("known-in-advance", "observed-by-T", "static", "outcome-like")
    assert all(r[2] in types and r[3].strip() for r in rows.values())
    for c in ["g5_has_prev_leg", "g5_sched_turn_min", "g5_prev_same_station", "g5_legs_sched_before"]:
        assert rows[c][2] == "known-in-advance", c


def test_unknown_origin_tz_raises():
    flights = chain()
    with pytest.raises(ValueError, match="time zone"):
        build_g5_rotation(flights, flights, flights["sched_dep_utc"] - H, tz={"ORD": "America/Chicago"})


# ---------------------------------------------------------------- previous leg, as known at T


def test_g5_hides_delay_not_yet_observed():
    # prev leaves at T+5min (185 min late): its delay must not appear
    r = target_row(build(chain(prev_delay=185)))
    assert r["g5_has_prev_leg"] == 1
    assert r["g5_sched_turn_min"] == 60
    assert r["g5_prev_departed_by_T"] == 0
    assert np.isnan(r["g5_prev_dep_delay"])
    assert r["g5_prev_arrived_by_T"] == 0
    assert np.isnan(r["g5_prev_arr_delay"])


def test_g5_lower_bound_when_overdue():
    # not departed by T = 19:00Z, scheduled 16:00Z -> at least 180 min late
    r = target_row(build(chain(prev_delay=185)))
    assert r["g5_prev_min_delay_by_T"] == 180
    # earliest arrival = T + 180 min block = 22:00Z, two hours after the target's 20:00Z departure
    assert r["g5_inbound_slack_min"] == -120
    assert r["g5_known_late_inbound"] == 1


def test_lower_bound_is_zero_before_prev_sched_dep():
    # at T-6h (14:00Z) the prev leg (16:00Z) is not due yet
    r = target_row(build(chain(prev_delay=185), hours=6))
    assert r["g5_prev_departed_by_T"] == 0
    assert r["g5_prev_min_delay_by_T"] == 0
    assert r["g5_inbound_slack_min"] == 60  # scheduled turn
    assert r["g5_known_late_inbound"] == 0


def test_departed_but_not_arrived():
    r = target_row(build(chain(prev_delay=30, prev_arr_delay=25)))  # dep 16:30, arr 19:25 > T
    assert r["g5_prev_departed_by_T"] == 1
    assert r["g5_prev_dep_delay"] == 30
    assert r["g5_prev_min_delay_by_T"] == 30
    assert r["g5_prev_arrived_by_T"] == 0
    assert np.isnan(r["g5_prev_arr_delay"])
    assert r["g5_inbound_slack_min"] == 30  # 20:00 - (16:30 + 180 min)


def test_arrival_exactly_at_T_is_visible_one_minute_later_is_not():
    at_T = target_row(build(chain(prev_arr_delay=0)))
    assert at_T["g5_prev_arrived_by_T"] == 1
    assert at_T["g5_prev_arr_delay"] == 0
    assert at_T["g5_inbound_slack_min"] == 60
    late = target_row(build(chain(prev_arr_delay=1)))
    assert late["g5_prev_arrived_by_T"] == 0
    assert np.isnan(late["g5_prev_arr_delay"])


def test_known_late_inbound_from_departed_leg():
    r = target_row(build(chain(prev_delay=120)))  # left 18:00Z, earliest arrival 21:00Z
    assert r["g5_inbound_slack_min"] == -60
    assert r["g5_known_late_inbound"] == 1


def test_diverted_prev_is_departed_not_arrived():
    r = target_row(build(chain(prev_delay=10, diverted=True), hours=0.5))
    assert r["g5_prev_departed_by_T"] == 1
    assert r["g5_prev_dep_delay"] == 10
    assert r["g5_prev_arrived_by_T"] == 0
    assert np.isnan(r["g5_prev_arr_delay"])
    assert r["g5_inbound_slack_min"] == 50  # 20:00 - (16:10 + 180 min)


def test_prev2_dep_delay():
    flights, _ = table(
        leg("N323NV", "DEN", "ORD", "2024-03-06 10:00", "2024-03-06 13:00", delay=15),
        leg("N323NV", "ORD", "PHX", "2024-03-06 16:00", "2024-03-06 19:00", flight_num=101),
        leg("N323NV", "PHX", "ORD", "2024-03-06 20:00", "2024-03-06 23:00", flight_num=102),
    )
    out = build(flights)
    assert out.iloc[2]["g5_prev2_dep_delay"] == 15
    assert np.isnan(out.iloc[1]["g5_prev2_dep_delay"])  # the second leg has only one before it


def test_prev2_never_comes_from_another_tail():
    # N100AA's leg sorts right before N323NV's first leg in the chain and fits inside the gap,
    # but it is a different aircraft
    flights, _ = table(
        leg("N100AA", "DEN", "ORD", "2024-03-06 10:00", "2024-03-06 13:00", delay=15),
        leg("N323NV", "ORD", "PHX", "2024-03-06 16:00", "2024-03-06 19:00", flight_num=101),
        leg("N323NV", "PHX", "ORD", "2024-03-06 20:00", "2024-03-06 23:00", flight_num=102),
    )
    r = build(flights).iloc[2]
    assert r["g5_has_prev_leg"] == 1
    assert np.isnan(r["g5_prev2_dep_delay"])


# ---------------------------------------------------------------- missing or invalid tails, gaps


@pytest.mark.parametrize("tail", [None, "", "  "])
def test_g5_nan_or_empty_tail_has_no_prev(tail):
    out = build(chain(tail=tail))
    r = target_row(out)
    assert r["g5_has_prev_leg"] == 0
    assert strip_asof(out).iloc[1].drop("g5_has_prev_leg").isna().all()


def test_tail_format_is_left_to_the_cleaner():
    """clean.py owns tail validity. Any non-empty tail it lets through is used as-is."""
    assert target_row(build(chain(tail="N")))["g5_has_prev_leg"] == 1


def test_nan_tail_legs_are_never_someone_elses_prev():
    flights, _ = table(
        leg(None, "ORD", "PHX", "2024-03-06 16:00", "2024-03-06 19:00"),
        leg("N323NV", "PHX", "ORD", "2024-03-06 20:00", "2024-03-06 23:00", flight_num=101),
    )
    assert target_row(build(flights))["g5_has_prev_leg"] == 0


@pytest.mark.parametrize("gap, has_prev", [(pd.Timedelta(hours=18), 1), (pd.Timedelta(hours=18) + MIN, 0)])
def test_g5_gap_over_18h_no_prev(gap, has_prev):
    arr = _utc("2024-03-05 20:00")
    flights, _ = table(
        leg("N323NV", "ORD", "PHX", "2024-03-05 17:00", str(arr)),
        leg("N323NV", "PHX", "ORD", str(arr + gap), str(arr + gap + 3 * H), flight_num=101),
    )
    assert target_row(build(flights))["g5_has_prev_leg"] == has_prev


def test_overnight_prev_from_another_station_is_kept_and_flagged():
    flights, _ = table(
        leg("N323NV", "ORD", "DEN", "2024-03-05 20:00", "2024-03-05 23:00"),  # lands at DEN
        leg("N323NV", "PHX", "ORD", "2024-03-06 14:00", "2024-03-06 17:00", flight_num=101),
    )
    r = target_row(build(flights))
    assert r["g5_has_prev_leg"] == 1
    assert r["g5_prev_same_station"] == 0
    assert r["g5_legs_sched_before"] == 0  # first leg of its local day
    assert target_row(build(chain()))["g5_prev_same_station"] == 1


def test_tied_sched_dep_is_deterministic_and_never_self():
    a = leg("N323NV", "ORD", "PHX", "2024-03-06 16:00", "2024-03-06 18:00", flight_num=1)
    b = leg("N323NV", "ORD", "PHX", "2024-03-06 16:00", "2024-03-06 19:00", flight_num=2)
    t1 = leg("N323NV", "PHX", "ORD", "2024-03-06 20:00", "2024-03-06 23:00", flight_num=3)
    t2 = leg("N323NV", "PHX", "DEN", "2024-03-06 20:00", "2024-03-06 22:00", flight_num=4)
    flights, _ = table(a, b, t1, t2)
    out = build(flights)
    # both 20:00Z legs take the later-arriving 16:00Z leg as prev (ties break on sched_arr,
    # then flight_num), never each other
    assert out.loc[[2, 3], "g5_sched_turn_min"].tolist() == [60, 60]
    assert out.loc[[2, 3], "g5_legs_sched_before"].tolist() == [2, 2]
    # tied legs are never each other's prev, and the result does not depend on row order
    shuffled = build(flights.iloc[[3, 1, 2, 0]])
    pd.testing.assert_frame_equal(shuffled.sort_index(), out)


# ---------------------------------------------------------------- legs today (origin-local date)


def test_2400_leg_counts_on_the_local_day_it_departs():
    # PHX is UTC-7 all year. The 2400 leg of BTS date 2024-03-05 departs 2024-03-06 00:00 local.
    flights, _ = table(
        leg("N323NV", "ORD", "PHX", "2024-03-06 03:00", "2024-03-06 06:00"),  # 03-05 20:00 local
        leg("N323NV", "PHX", "LAS", "2024-03-06 07:00", "2024-03-06 08:00", flight_num=2400,
            fl_date="2024-03-05"),  # "2400" of 03-05
        leg("N323NV", "LAS", "PHX", "2024-03-06 17:00", "2024-03-06 18:00", flight_num=101),
        leg("N323NV", "PHX", "ORD", "2024-03-06 22:00", "2024-03-07 01:00", flight_num=102),
    )
    out = build(flights, hours=6)  # T = 16:00Z
    target = out.iloc[3]
    assert target["g5_legs_sched_before"] == 2  # 00:00 and 10:00 local, not the 20:00 leg of 03-05
    assert target["g5_legs_flown_by_T"] == 1  # only the 00:00 local leg had left by 16:00Z


def test_first_leg_of_day_has_zero_legs_before():
    r = build(chain()).iloc[0]
    assert r["g5_legs_sched_before"] == 0
    assert r["g5_legs_flown_by_T"] == 0
    assert r["g5_has_prev_leg"] == 0


# ---------------------------------------------------------------- cancelled previous leg


def _with_cancelled_prev():
    rows = [
        leg("N323NV", "DEN", "ORD", "2024-03-06 10:00", "2024-03-06 13:00"),
        leg("N323NV", "ORD", "PHX", "2024-03-06 16:00", "2024-03-06 19:00", cancelled=True, flight_num=101),
        leg("N323NV", "PHX", "ORD", "2024-03-06 20:00", "2024-03-06 23:00", flight_num=102),
    ]
    schedule, cancelled = table(*rows)
    schedule["cancelled"] = cancelled.to_numpy()
    flights = schedule.loc[~schedule["cancelled"]].drop(columns="cancelled")
    return flights, schedule


def test_cancelled_prev_in_schedule_is_not_departed_by_T():
    flights, schedule = _with_cancelled_prev()
    r = build(flights, targets=flights, schedule=schedule).loc[2]
    assert r["g5_has_prev_leg"] == 1
    assert r["g5_sched_turn_min"] == 60
    assert r["g5_prev_departed_by_T"] == 0
    assert r["g5_prev_min_delay_by_T"] == 180
    assert r["g5_legs_sched_before"] == 2


# ---------------------------------------------------------------- delays come from timestamps

SCHEDULE_COLUMNS = ["flight_id", "fl_date", "carrier", "tail", "flight_num", "origin", "dest",
                    "sched_dep_utc", "sched_arr_utc", "actual_dep_utc", "actual_arr_utc",
                    "cancelled", "diverted"]


def test_delays_are_derived_from_actual_minus_scheduled_times():
    # prev departs 30 min late and lands 20 min late, both by T = 20:00Z (T-0.5h)
    flights = chain(prev_delay=30, prev_arr_delay=20)
    wrong = flights.assign(dep_delay_min=999.0, arr_delay_min=999.0)  # must never be read
    r = build(wrong, hours=0.5).iloc[1]
    assert r["g5_prev_dep_delay"] == 30
    assert r["g5_prev_min_delay_by_T"] == 30
    assert r["g5_prev_arr_delay"] == 20


def test_schedule_with_only_raw_schedule_columns():
    flights = chain(prev_delay=30, prev_arr_delay=20)
    schedule = flights.assign(cancelled=False)[SCHEDULE_COLUMNS]  # no delay minutes at all
    from_schedule = build(flights, hours=0.5, schedule=schedule)
    pd.testing.assert_frame_equal(from_schedule, build(flights, hours=0.5))


# ---------------------------------------------------------------- real schedule from raw BTS rows
#
# Raw rows go through the cleaner's clean_bts_with_schedule, so these tests use the schedule
# exactly as the dataset build writes it (no delay columns, cancelled and diverted legs kept).
# Aircraft 323NV on 2024-01-15: DEN->ORD 11:00-13:30Z, ORD->PHX 16:00-19:00Z, then the target
# PHX->ORD at 20:00Z. At T-0.5h, T = 19:30Z.

_RAW_AIRPORTS = pd.DataFrame({"iata": list(TZ), "tz": list(TZ.values())})


def _raw_leg(flight_num, origin, dest, crs_dep, elapsed, **kw):
    return {
        "FlightDate": "2024-01-15", "Reporting_Airline": "G4", "Tail_Number": "323NV",
        "Flight_Number_Reporting_Airline": str(flight_num), "Origin": origin, "Dest": dest,
        "CRSDepTime": crs_dep, "DepTime": None, "DepDelay": 0.0, "CRSArrTime": None,
        "ArrDelay": 0.0, "CRSElapsedTime": float(elapsed), "Cancelled": 0.0, "Diverted": 0.0,
        "Distance": 1000.0, "DivReachedDest": None, "DivArrDelay": None,
    } | kw


def _from_raw(**prev):
    """Clean the three raw legs. ``prev`` overrides BTS fields of the ORD->PHX leg."""
    from flightdelay.clean import clean_bts_with_schedule

    raw = pd.DataFrame([
        _raw_leg(100, "DEN", "ORD", "0400", 150),
        _raw_leg(101, "ORD", "PHX", "1000", 180, **prev),
        _raw_leg(102, "PHX", "ORD", "1300", 180),
    ])
    raw["DivReachedDest"] = raw["DivReachedDest"].astype("Int8")
    flights, schedule, _ = clean_bts_with_schedule(raw, _RAW_AIRPORTS, _cfg)
    assert schedule.columns.tolist() == SCHEDULE_COLUMNS
    return flights, schedule


def _target_from_raw(flights, schedule):
    target = flights.loc[flights["flight_num"].eq(102)]
    return build(flights, hours=0.5, targets=target, schedule=schedule).iloc[0]


def test_raw_schedule_keeps_cancelled_previous_leg_in_the_chain():
    flights, schedule = _from_raw(Cancelled=1.0, DepDelay=None, ArrDelay=None)
    assert 101 not in flights["flight_num"].tolist()
    r = _target_from_raw(flights, schedule)
    assert r["g5_has_prev_leg"] == 1
    assert r["g5_sched_turn_min"] == 60          # the cancelled ORD->PHX leg, not DEN->ORD
    assert r["g5_prev_same_station"] == 1
    assert r["g5_prev_departed_by_T"] == 0
    assert r["g5_prev_min_delay_by_T"] == 210    # T 19:30Z - scheduled 16:00Z
    assert r["g5_inbound_slack_min"] == -150     # can't leave before T, then 180 min block
    assert r["g5_legs_sched_before"] == 2
    assert r["g5_legs_flown_by_T"] == 1


def test_raw_schedule_cancelled_after_pushback_counts_as_departed():
    # BTS records a departure (5 min late) for a flight that was cancelled afterwards. The
    # pushback was observable at 16:05Z, so G5 shows it. The cancellation has no timestamp
    # and is never read.
    flights, schedule = _from_raw(Cancelled=1.0, DepDelay=5.0, ArrDelay=None)
    r = _target_from_raw(flights, schedule)
    assert r["g5_sched_turn_min"] == 60
    assert r["g5_prev_departed_by_T"] == 1
    assert r["g5_prev_dep_delay"] == 5
    assert r["g5_prev_arrived_by_T"] == 0
    assert np.isnan(r["g5_prev_arr_delay"])
    assert r["g5_inbound_slack_min"] == 55       # 20:00Z - (16:05Z + 180 min)
    assert r["g5_legs_flown_by_T"] == 2


@pytest.mark.parametrize("prev", [
    {"Cancelled": 1.0, "DepDelay": 5.0, "ArrDelay": None},
    {"Cancelled": 1.0, "DepDelay": None, "ArrDelay": None},
    {"Diverted": 1.0, "ArrDelay": None, "DivReachedDest": 1, "DivArrDelay": 20.0},
])
def test_g5_never_reads_the_cancelled_or_diverted_flags(prev):
    flights, schedule = _from_raw(**prev)
    expected = _target_from_raw(flights, schedule)
    for flipped in (schedule.drop(columns=["cancelled", "diverted"]),
                    schedule.assign(cancelled=~schedule["cancelled"], diverted=~schedule["diverted"])):
        pd.testing.assert_series_equal(_target_from_raw(flights, flipped), expected)


def test_raw_schedule_diverted_leg_that_reached_its_destination_arrives():
    # BTS DivArrDelay: the diverted leg reached PHX 20 min late, at 19:20Z <= T
    flights, schedule = _from_raw(Diverted=1.0, ArrDelay=None, DivReachedDest=1, DivArrDelay=20.0)
    r = _target_from_raw(flights, schedule)
    assert r["g5_prev_arrived_by_T"] == 1
    assert r["g5_prev_arr_delay"] == 20
    assert r["g5_inbound_slack_min"] == 40


def test_raw_schedule_diverted_leg_that_never_reached_its_destination():
    flights, schedule = _from_raw(Diverted=1.0, ArrDelay=None, DivReachedDest=0, DivArrDelay=None)
    r = _target_from_raw(flights, schedule)
    assert r["g5_prev_departed_by_T"] == 1
    assert r["g5_prev_arrived_by_T"] == 0
    assert np.isnan(r["g5_prev_arr_delay"])


def test_raw_allegiant_tail_links_through_the_raw_schedule():
    flights, schedule = _from_raw()
    assert set(schedule["tail"]) == {"N323NV"}
    assert _target_from_raw(flights, schedule)["g5_has_prev_leg"] == 1


# ---------------------------------------------------------------- Allegiant tails


def test_allegiant_tail_links_legs():
    r = target_row(build(chain(tail="N323NV")))
    assert r["g5_has_prev_leg"] == 1


def test_raw_allegiant_tail_is_normalised_by_cleaning():
    from flightdelay.clean import clean_bts
    from flightdelay.config import load_config

    raw = pd.DataFrame([{
        "FlightDate": "2024-01-15", "Reporting_Airline": "G4", "Tail_Number": "323NV",
        "Flight_Number_Reporting_Airline": "42", "Origin": "LAS", "Dest": "PHX",
        "CRSDepTime": "1010", "DepTime": "1015", "DepDelay": 5.0, "CRSArrTime": "1120",
        "ArrDelay": 0.0, "CRSElapsedTime": 70.0, "Cancelled": 0, "Diverted": 0, "Distance": 255.0,
    }])
    airports = pd.DataFrame({"iata": ["LAS", "PHX"], "tz": ["America/Los_Angeles", "America/Phoenix"]})
    flights, _ = clean_bts(raw, airports, load_config())
    assert flights.loc[0, "tail"] == "N323NV"


# ---------------------------------------------------------------- synthetic data: naive + leak checks


@pytest.fixture(scope="module")
def synth():
    return make_synthetic_flights()


def _naive(flights, i, T, max_gap_h=18):
    """Brute-force G5 for one target, straight from the definitions."""
    t = flights.loc[i]
    nan = dict.fromkeys(G5_FEATURES, np.nan) | {"g5_has_prev_leg": 0}
    tail = t["tail"]
    if pd.isna(tail) or not tail.strip():
        return nan
    legs = flights[(flights["tail"] == tail) & (flights["sched_dep_utc"] < t["sched_dep_utc"])]
    legs = legs.sort_values(["sched_dep_utc", "sched_arr_utc", "flight_num"])
    zone = _AIRPORTS[t["origin"]]
    day_start = t["sched_dep_utc"].tz_convert(zone).normalize().tz_convert("UTC")
    today = legs[legs["sched_dep_utc"] >= day_start]
    out = dict(nan)
    out["g5_legs_sched_before"] = len(today)
    out["g5_legs_flown_by_T"] = int((today["actual_dep_utc"] <= T).sum())
    if legs.empty:
        return out
    p = legs.iloc[-1]
    gap = t["sched_dep_utc"] - p["sched_arr_utc"]
    if not gap <= pd.Timedelta(hours=max_gap_h):
        return out
    mins = lambda d: d.total_seconds() / 60  # noqa: E731
    dep = p["actual_dep_utc"] <= T
    arr = p["actual_arr_utc"] <= T
    out |= {
        "g5_has_prev_leg": 1,
        "g5_sched_turn_min": mins(gap),
        "g5_prev_same_station": float(p["dest"] == t["origin"]),
        "g5_prev_departed_by_T": float(dep),
        "g5_prev_dep_delay": p["dep_delay_min"] if dep else np.nan,
        "g5_prev_min_delay_by_T": p["dep_delay_min"] if dep else max(0.0, mins(T - p["sched_dep_utc"])),
        "g5_prev_arrived_by_T": float(arr),
        "g5_prev_arr_delay": p["arr_delay_min"] if arr else np.nan,
    }
    block = p["sched_arr_utc"] - p["sched_dep_utc"]
    eta = p["actual_arr_utc"] if arr else (p["actual_dep_utc"] + block if dep
                                           else max(p["sched_dep_utc"], T) + block)
    out["g5_inbound_slack_min"] = mins(t["sched_dep_utc"] - eta)
    out["g5_known_late_inbound"] = float(out["g5_inbound_slack_min"] < 0)
    if len(legs) >= 2:
        p2 = legs.iloc[-2]
        if p["sched_dep_utc"] - p2["sched_arr_utc"] <= pd.Timedelta(hours=max_gap_h) \
                and p2["actual_dep_utc"] <= T:
            out["g5_prev2_dep_delay"] = p2["dep_delay_min"]
    return out


@pytest.mark.parametrize("hours", CHECKPOINTS)
def test_g5_matches_naive(synth, hours):
    T = synth["sched_dep_utc"] - pd.Timedelta(hours=hours)
    out = build_g5_rotation(synth, synth, T, tz=_AIRPORTS)
    rng = np.random.default_rng(int(hours * 10))
    for i in rng.choice(synth.index.to_numpy(), size=80, replace=False):
        expected = _naive(synth, i, T.loc[i])
        for col in G5_FEATURES:
            got, want = out.at[i, col], expected[col]
            assert (np.isnan(got) and np.isnan(want)) or np.isclose(got, want), (i, col, got, want)


@pytest.mark.parametrize("hours", CHECKPOINTS)
def test_g5_passes_asof_check_on_synthetic(synth, hours):
    T = synth["sched_dep_utc"] - pd.Timedelta(hours=hours)
    assert_asof_before_T(build_g5_rotation(synth, synth, T, tz=_AIRPORTS), T)


def test_checkpoints_cover_config():
    assert CHECKPOINTS == [12, 6, 3, 1, 0.5]


def _raw_style_schedule(flights):
    """The synthetic flights as a raw schedule: every ninth leg cancelled (no actual times)."""
    schedule = flights.copy()
    schedule["cancelled"] = flights.index % 9 == 4
    for c in ["actual_dep_utc", "actual_arr_utc", "dep_delay_min", "arr_delay_min"]:
        schedule.loc[schedule["cancelled"], c] = pd.NA
    return schedule


@pytest.mark.parametrize("hours", CHECKPOINTS)
def test_g5_passes_corruption_check(synth, hours):
    """G5 chains on the raw schedule, whose rows are known in advance, so the check keeps its
    rows fixed. It still scrambles every outcome after T and the undated ``cancelled`` flag on
    every row, which G5 must not read."""
    schedule = _raw_style_schedule(synth)
    targets = synth.loc[~schedule["cancelled"]]
    T = targets["sched_dep_utc"] - pd.Timedelta(hours=hours)
    g5 = lambda t, events, T: build_g5_rotation(t, None, T, tz=_AIRPORTS, schedule=events)  # noqa: E731
    assert_no_future_dependence(g5, targets, schedule, T, sample=30, seed=int(hours * 10), tz=_AIRPORTS,
                                rows_known_in_advance=True)


@pytest.mark.parametrize("hours", [6, 1])
def test_g5_fallback_without_schedule_fails_the_leak_check(synth, hours):
    """By design: chaining on the cleaned flights uses which rows exist after T (a flight that
    has not departed by T may still be cancelled), and the corruption check varies those rows."""
    T = synth["sched_dep_utc"] - pd.Timedelta(hours=hours)
    g5 = partial(build_g5_rotation, tz=_AIRPORTS)
    with pytest.raises(LeakError):
        assert_no_future_dependence(g5, synth, synth, T, sample=30, seed=int(hours * 10), tz=_AIRPORTS)
