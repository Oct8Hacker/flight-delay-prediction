import numpy as np
import pandas as pd
import pytest


CHECKPOINT = pd.Timestamp("2024-05-10 17:00Z")
TIME_COLUMNS = ["sched_dep_utc", "actual_dep_utc", "sched_arr_utc", "actual_arr_utc"]


@pytest.fixture
def schedule():
    rows = [
        (1, "ORD", "PHX", "16:15", "16:20", None, None, False),
        (2, "ORD", "PHX", "16:35", "17:00", None, None, True),
        (3, "ORD", "PHX", "16:00", "17:01", None, None, False),
        (4, "ORD", "PHX", "13:15", "14:00", None, None, False),
        (5, "ORD", "PHX", "16:45", None, None, None, True),
        (6, "LAX", "PHX", "15:00", "16:40", None, None, False),
        (7, "PHX", "ORD", "13:00", "13:05", "15:55", "16:00", False),
        (8, "PHX", "ORD", "13:40", "14:05", "16:35", "17:00", False),
        (9, "PHX", "ORD", "13:05", "14:06", "16:00", "17:01", False),
        (10, "PHX", "BOS", "12:00", "12:30", "16:00", "16:30", False),
    ]
    table = pd.DataFrame(rows, columns=["flight_id", "origin", "dest", *TIME_COLUMNS, "cancelled"])
    for column in TIME_COLUMNS:
        table[column] = pd.to_datetime("2024-05-10 " + table[column].astype("string"), utc=True)
    return table


def test_g3_departure_summary_respects_checkpoint(schedule):
    from flightdelay.features.congestion import build_g3_congestion

    targets = pd.DataFrame({"flight_id": [100], "origin": ["ORD"]}, index=[25])
    checkpoints = pd.Series(CHECKPOINT, index=targets.index)
    row = build_g3_congestion(targets, schedule, checkpoints).loc[25]

    assert row["g3_deps_last3h"] == 2
    assert row["g3_mean_delay_last3h"] == 15
    assert row["g3_late_share_last3h"] == 0.5


def test_g3_arrival_share_uses_observed_arrivals_at_target_origin(schedule):
    from flightdelay.features.congestion import build_g3_congestion

    targets = pd.DataFrame({"flight_id": [100, 101], "origin": ["ORD", "ATL"]}, index=[25, 8])
    checkpoints = pd.Series(CHECKPOINT, index=[8, 25])
    result = build_g3_congestion(targets, schedule, checkpoints)

    assert result.index.equals(targets.index)
    assert result.at[25, "g3_dest_arr_late_share_last3h"] == 0.5
    assert result.at[8, "g3_deps_last3h"] == 0
    assert result.loc[8, ["g3_dest_arr_late_share_last3h",
                         "g3_mean_delay_last3h", "g3_late_share_last3h"]].isna().all()
    assert result.filter(like="asof__").shape[1] == 5
    assert result.filter(like="asof__").eq(CHECKPOINT).all().all()


@pytest.mark.parametrize(("scheduled_departure", "actual_departure"), [
    ("2024-05-10 14:00Z", "2024-05-10 17:05Z"),
    ("2024-05-10 14:00Z", None),
    ("2024-05-10 17:05Z", "2024-05-10 14:00Z"),
    (None, "2024-05-10 14:00Z"),
])
def test_g3_arrivals_require_a_valid_prior_departure(schedule, scheduled_departure, actual_departure):
    from flightdelay.features.congestion import build_g3_congestion

    # Flight 8 is a valid late arrival. Flight 7 appears on time, but either
    # its scheduled or its actual chronology is missing or impossible.
    arrivals = schedule.loc[schedule["flight_id"].isin([7, 8])].copy()
    suspect = arrivals["flight_id"].eq(7)
    arrivals.loc[suspect, "sched_dep_utc"] = pd.to_datetime(scheduled_departure, utc=True)
    arrivals.loc[suspect, "actual_dep_utc"] = pd.to_datetime(actual_departure, utc=True)
    targets = pd.DataFrame({"flight_id": [100], "origin": ["ORD"]})
    checkpoints = pd.Series(CHECKPOINT, index=targets.index)

    result = build_g3_congestion(targets, arrivals, checkpoints)

    assert result.iloc[0]["g3_dest_arr_late_share_last3h"] == 1.0


def test_g3_excludes_the_target_flights_own_departure(schedule):
    from flightdelay.features.congestion import build_g3_congestion

    # Even a record with a very early actual departure is its own target's outcome.
    targets = pd.DataFrame({"flight_id": [1], "origin": ["ORD"]}, index=[25])
    checkpoints = pd.Series(CHECKPOINT, index=targets.index)
    row = build_g3_congestion(targets, schedule, checkpoints).loc[25]

    assert row["g3_deps_last3h"] == 1
    assert row["g3_mean_delay_last3h"] == 25
    assert row["g3_late_share_last3h"] == 1.0


def test_g3_uses_supplied_window_and_late_threshold(schedule):
    from flightdelay.features.congestion import build_g3_congestion

    targets = pd.DataFrame({"flight_id": [100], "origin": ["ORD"]})
    checkpoints = pd.Series(CHECKPOINT, index=targets.index)
    row = build_g3_congestion(
        targets, schedule, checkpoints, window_h=0.5, late_threshold_min=26
    ).iloc[0]

    assert row["g3_deps_last3h"] == 1
    assert row["g3_mean_delay_last3h"] == 25
    assert row["g3_late_share_last3h"] == 0.0
    assert row["g3_dest_arr_late_share_last3h"] == 0.0


def test_g3_overdue_counts_scheduled_legs_until_they_depart(schedule):
    from flightdelay.features.congestion import build_g3_congestion

    targets = pd.DataFrame({"flight_id": [100, 101], "origin": ["ORD", "ORD"]})
    checkpoints = pd.Series([CHECKPOINT, CHECKPOINT + pd.Timedelta(minutes=1)])
    result = build_g3_congestion(targets, schedule, checkpoints)

    # The late flight and the unobserved flight count at 17:00. The late flight
    # stops counting when its actual departure becomes visible at 17:01.
    assert result["g3_overdue_now"].tolist() == [2, 1]
    assert result["asof__g3_overdue_now"].tolist() == checkpoints.tolist()
    schedule["cancelled"] = ~schedule["cancelled"]
    assert build_g3_congestion(targets, schedule, checkpoints)["g3_overdue_now"].tolist() == [2, 1]


def test_g3_overdue_respects_scheduled_window_and_airport(schedule):
    from flightdelay.features.congestion import build_g3_congestion

    events = schedule.loc[[4] * 6].reset_index(drop=True)
    events["flight_id"] = [11, 12, 13, 14, 15, 16]
    events["origin"] = ["ORD", "ORD", "ORD", "ORD", "ORD", "LAX"]
    events["sched_dep_utc"] = pd.to_datetime([
        "2024-05-10 13:59Z", "2024-05-10 14:00Z", "2024-05-10 17:00Z",
        "2024-05-10 16:50Z", "2024-05-10 16:45Z", "2024-05-10 16:45Z",
    ])
    events.loc[3, "actual_dep_utc"] = pd.Timestamp("2024-05-10 16:49Z")
    events.loc[4, "actual_dep_utc"] = CHECKPOINT
    targets = pd.DataFrame({"flight_id": [100, 12, 101], "origin": ["ORD", "ORD", "LAX"]})
    checkpoints = pd.Series(CHECKPOINT, index=targets.index)

    # At ORD, only the unobserved flight at the exact lower bound qualifies.
    # A target's own flight ID never contributes, even with this synthetic T.
    assert build_g3_congestion(targets, events, checkpoints)["g3_overdue_now"].tolist() == [1, 0, 1]
    shorter = build_g3_congestion(targets, events, checkpoints, window_h=2)
    assert shorter["g3_overdue_now"].tolist() == [0, 0, 1]


@pytest.mark.parametrize("hours", [12, 6, 3, 1, 0.5])
def test_g3_uses_only_information_available_at_checkpoint(hours):
    from flightdelay.features.congestion import build_g3_congestion
    from flightdelay.features.leak import assert_asof_before_T, assert_no_future_dependence
    from tests.fixtures.synthetic import make_synthetic_flights

    flights = make_synthetic_flights(n_days=4, n_airports=4, n_tails=8)
    targets = flights.sample(8, random_state=17)
    checkpoints = targets["sched_dep_utc"] - pd.Timedelta(hours=hours)
    schedule = flights[["flight_id", "origin", "dest", *TIME_COLUMNS]].assign(cancelled=False)

    # This scheduled flight was due 15 minutes before the first target's checkpoint.
    target_index = targets.index[0]
    overdue_departure = checkpoints.at[target_index] - pd.Timedelta(minutes=15)
    unobserved = schedule.loc[[target_index]].assign(
        flight_id=schedule["flight_id"].max() + 1,
        sched_dep_utc=overdue_departure,
        sched_arr_utc=overdue_departure + pd.Timedelta(hours=2),
        cancelled=True,
    )
    unobserved.loc[:, ["actual_dep_utc", "actual_arr_utc"]] = pd.NaT
    raw_schedule = pd.concat([schedule, unobserved], ignore_index=True)

    result = build_g3_congestion(targets, raw_schedule, checkpoints)
    baseline = build_g3_congestion(targets, schedule, checkpoints)
    assert result.at[target_index, "g3_overdue_now"] == baseline.at[target_index, "g3_overdue_now"] + 1
    assert_asof_before_T(result, checkpoints)
    assert_no_future_dependence(
        build_g3_congestion, targets, raw_schedule, checkpoints,
        sample=None, rows_known_in_advance=True,
    )


def test_g3_matches_naive_filtering():
    from flightdelay.features.congestion import build_g3_congestion
    from tests.fixtures.synthetic import make_synthetic_flights

    schedule = make_synthetic_flights(n_days=4, n_airports=4, n_tails=8)
    targets = schedule.sample(12, random_state=17)
    schedule = schedule.sample(frac=1, random_state=42)
    checkpoints = targets["sched_dep_utc"] - pd.Timedelta(hours=1)
    result = build_g3_congestion(targets, schedule, checkpoints)
    for idx, target in targets.iterrows():
        T = checkpoints.at[idx]
        start = T - pd.Timedelta(hours=3)
        others = schedule.loc[schedule["flight_id"].ne(target["flight_id"])]
        at_origin = others["origin"].eq(target["origin"])
        dep = others.loc[at_origin & others["actual_dep_utc"].between(start, T, inclusive="right")]
        arr = others.loc[others["dest"].eq(target["origin"])
                         & others["actual_arr_utc"].between(start, T, inclusive="right")
                         & others["sched_dep_utc"].le(others["sched_arr_utc"])
                         & others["actual_dep_utc"].le(others["actual_arr_utc"])]
        overdue = (at_origin & others["sched_dep_utc"].between(start, T, inclusive="left")
                   & (others["actual_dep_utc"].isna() | others["actual_dep_utc"].gt(T)))
        np.testing.assert_allclose(
            result.loc[idx, ["g3_deps_last3h", "g3_mean_delay_last3h", "g3_late_share_last3h",
                             "g3_dest_arr_late_share_last3h", "g3_overdue_now"]].to_numpy(dtype=float),
            [len(dep), dep["dep_delay_min"].mean(), dep["dep_delay_min"].ge(15).mean(),
             arr["arr_delay_min"].ge(15).mean(), overdue.sum()],
        )
