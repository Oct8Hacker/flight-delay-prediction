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
