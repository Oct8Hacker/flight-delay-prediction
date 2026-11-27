import numpy as np
import pandas as pd

from flightdelay.features.history import _window_counts
from tests.fixtures.synthetic import make_synthetic_flights


def test_g2_uses_day_before_T_not_flight_date():
    departure = pd.Timestamp("2024-02-10 03:00Z")
    cutoff = (departure - pd.Timedelta(hours=6)).floor("D")
    dates = [cutoff - pd.Timedelta(days=91), cutoff - pd.Timedelta(days=90),
             cutoff - pd.Timedelta(seconds=1), cutoff, cutoff + pd.Timedelta(hours=12)]
    history = pd.DataFrame({"day": pd.DatetimeIndex(dates).floor("D"), "late": [1, 1, 0, 1, 1]})
    counts = _window_counts(history, pd.DataFrame({"day": [cutoff]}), [], 90)
    assert counts.iloc[0].to_dict() == {"late": 1, "total": 2}

def test_g2_matches_naive():
    from flightdelay.features.history import build_g2_history

    flights = make_synthetic_flights()
    targets = flights.sample(20, random_state=12)
    checkpoints = targets.sched_dep_utc - pd.Timedelta(hours=6)
    rates = build_g2_history(targets, flights, checkpoints)
    assert rates.index.equals(targets.index)
    for i, target in targets.iterrows():
        day = checkpoints[i].floor("D")
        past = flights.loc[flights.actual_dep_utc.between(
            day - pd.Timedelta(days=90), day, inclusive="left")]
        groups = {"carrier": past.carrier == target.carrier,
                  "origin": past.origin == target.origin,
                  "route": (past.origin == target.origin) & (past.dest == target.dest)}
        groups["carrier_origin_hour"] = (groups["carrier"] & groups["origin"] &
                                         (past.sched_dep_utc.dt.hour == target.sched_dep_utc.hour))
        for key, mask in groups.items():
            labels = past.loc[mask, "late"]
            expected = (labels.sum() + 50 * past.late.mean()) / (len(labels) + 50)
            np.testing.assert_allclose(rates.loc[i, "g2_rate_" + key], expected)
