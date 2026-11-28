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

def test_g2_stamps_include_the_network_prior_and_freeze_test_history():
    from flightdelay.config import load_config
    from flightdelay.features.history import build_g2_history

    cfg = load_config()
    dates = pd.to_datetime(["2024-04-27 01:00Z", "2024-04-28 11:30Z",
                            "2024-04-30 23:59Z", "2024-05-02 01:00Z"])
    events = pd.DataFrame({"actual_dep_utc": dates, "sched_dep_utc": dates,
                           "late": [1, 0, 1, 0], "carrier": ["AA", "UA", "UA", "AA"],
                           "origin": "DEN", "dest": "LAX"})
    times = pd.Series(pd.to_datetime(["2024-04-25 03:00Z", "2024-04-29 03:00Z",
                                      "2024-05-08 03:00Z", "2024-06-15 03:00Z"]))
    targets = events.iloc[[0] * len(times)].reset_index(drop=True).assign(sched_dep_utc=times)
    result = build_g2_history(targets, events, times - pd.Timedelta(hours=1))
    names = result.filter(regex="^g2_").columns
    assert len(names) == 4
    for name in names:
        stamp = result["asof__" + name]
        assert str(stamp.dt.tz) == "UTC"
        assert pd.isna(stamp[0]) and pd.isna(result[name][0])
        assert stamp[1] == dates[1]  # newest network outcome is from another carrier
        assert stamp[2] == stamp[3] == cfg.dev_end
        assert result[name][2] == result[name][3]
    assert np.isclose(result.g2_rate_origin[2], 2 / 3)


def test_g2_passes_shared_leak_checks():
    import pytest
    from flightdelay.config import load_config
    from flightdelay.features.history import build_g2_history
    from tests.fixtures.synthetic import _AIRPORTS

    leak = pytest.importorskip("flightdelay.features.leak", exc_type=ModuleNotFoundError,
                               reason="shared leak checks arrive in PR #7")
    flights = make_synthetic_flights(n_days=8, n_tails=4)
    targets = flights.sample(24, random_state=1)
    for hours in load_config().time_curve_hours:
        checkpoint = targets.sched_dep_utc - pd.Timedelta(hours=hours)
        leak.assert_asof_before_T(build_g2_history(targets, flights, checkpoint), checkpoint)
        leak.assert_no_future_dependence(build_g2_history, targets, flights, checkpoint,
                                         leak.FLIGHT_OUTCOMES, sample=4, tz=_AIRPORTS)

def test_midnight_checkpoint_and_custom_development_end():
    from dataclasses import replace

    from flightdelay.config import load_config
    from flightdelay.features.history import build_g2_history

    cfg = replace(load_config(), dev_end=pd.Timestamp("2024-04-27 23:59:59Z"))
    dates = pd.to_datetime(["2024-04-25 01:00Z", "2024-04-26 23:59Z",
                            "2024-04-27 00:00Z", "2024-04-30 01:00Z"])
    events = pd.DataFrame({"actual_dep_utc": dates, "sched_dep_utc": dates.normalize(),
                           "late": [0, 1, 1, 0], "carrier": "AA", "origin": "DEN", "dest": "ORD"})
    T = pd.Series(pd.to_datetime(["2024-04-26 23:59Z", "2024-04-27 00:00Z", "2024-05-02 00:00Z"]))
    targets = events.iloc[:3].copy()
    targets["sched_dep_utc"] = T.dt.ceil("D")
    result = build_g2_history(targets, events, T, cfg=cfg)
    for col in result.filter(regex="^g2_"):
        np.testing.assert_allclose(result[col], [0, 0.5, 2 / 3])
        assert result["asof__" + col].tolist() == [dates[0], dates[1], cfg.dev_end]
