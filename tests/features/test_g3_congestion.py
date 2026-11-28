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
        (7, "PHX", "ORD", None, None, "15:55", "16:00", False),
        (8, "PHX", "ORD", None, None, "16:35", "17:00", False),
        (9, "PHX", "ORD", None, None, "16:00", "17:01", False),
        (10, "PHX", "BOS", None, None, "16:00", "16:30", False),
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
    assert result.filter(like="asof__").shape[1] == 4
    assert result.filter(like="asof__").eq(CHECKPOINT).all().all()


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
