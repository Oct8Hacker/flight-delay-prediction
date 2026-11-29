import numpy as np
import pandas as pd
import pytest

from flightdelay.config import load_config
from flightdelay.features.leak import WEATHER_OUTCOMES, assert_asof_before_T, assert_no_future_dependence
from tests.fixtures.synthetic import WEATHER_SCHEMA, make_synthetic_flights, make_synthetic_weather


def _weather(*observations):
    rows = [
        dict(iata=iata, obs_utc=pd.Timestamp(timestamp, tz="UTC"), temp_f=temp,
             wind_kt=7, gust_kt=12, vis_mi=8, ceiling_ft=2500, precip_in=0.1,
             wx_ts=1, wx_snow=0, wx_fog=0, wx_rain=1)
        for iata, timestamp, temp in observations
    ]
    return pd.DataFrame(rows, columns=list(WEATHER_SCHEMA)).astype(WEATHER_SCHEMA)


def test_g4_never_uses_future_obs():
    from flightdelay.features.weather import build_g4_weather

    targets = pd.DataFrame({"origin": ["ATL", "PHX"]}, index=[29, 17])
    T = pd.Series(pd.Timestamp("2024-06-15 12:00Z"), index=targets.index)
    weather = _weather(("ATL", "2024-06-15 11:50", 74), ("ATL", "2024-06-15 12:01", 85),
                       ("PHX", "2024-06-15 12:01", 100))

    features = build_g4_weather(targets, weather, T)

    assert features.loc[29, "g4_temp_f"] == 74
    assert features.loc[29, "asof__g4_temp_f"] == pd.Timestamp("2024-06-15 11:50Z")
    assert pd.isna(features.loc[17, "g4_temp_f"])
    assert features.loc[17, "g4_wx_missing"] == 1
    assert features.loc[17, "asof__g4_wx_missing"] == T.loc[17]
    assert_asof_before_T(features, T)


def test_g4_stale_obs_is_missing():
    from flightdelay.features.weather import build_g4_weather

    targets = pd.DataFrame({"origin": ["ORD", "ORD"]})
    T = pd.Series(pd.to_datetime(["2024-06-15 12:00Z", "2024-06-15 12:01Z"]))
    weather = _weather(("ORD", "2024-06-15 09:00", 60))

    features = build_g4_weather(targets, weather, T)

    assert features["g4_wx_missing"].tolist() == [0, 1]
    assert features.loc[0, "g4_obs_age_min"] == 180
    assert features.loc[1, "g4_ts":"g4_obs_age_min"].isna().all()
    assert pd.isna(features.loc[1, "asof__g4_temp_f"])
    assert_asof_before_T(features, T)


def test_g4_picks_latest_before_T_at_the_same_airport():
    from flightdelay.features.weather import build_g4_weather

    targets = pd.DataFrame({"origin": ["ORD", "ATL", "ORD"]}, index=pd.Index([9, 4, 9], name="flight"))
    T = pd.Series(pd.to_datetime(["2024-06-15 13:00Z", "2024-06-15 12:00Z", "2024-06-15 11:00Z"]),
                  index=targets.index)
    weather = _weather(("ORD", "2024-06-15 13:00", 75), ("ATL", "2024-06-15 12:00", 90),
                       ("ORD", "2024-06-15 10:00", 45), ("ORD", "2024-06-15 11:30", 68),
                       ("ATL", "2024-06-15 12:00", 92))

    features = build_g4_weather(targets, weather, T)

    assert features.index.equals(targets.index)
    assert features["g4_temp_f"].tolist() == [75, 92, 45]
    assert features["g4_obs_age_min"].tolist() == [0, 0, 60]
    assert_asof_before_T(features, T)


def test_g4_prefers_the_most_complete_report_at_the_same_time():
    from flightdelay.features.weather import build_g4_weather

    targets = pd.DataFrame({"origin": ["FLL", "FLL"]})
    T = pd.Series(pd.to_datetime(["2024-01-08 16:55Z", "2024-01-08 16:56Z"]))
    weather = _weather(
        ("FLL", "2024-01-08 16:55", 74),
        ("FLL", "2024-01-08 16:55", 85),
        ("FLL", "2024-01-08 16:56", 92),
    )
    weather.loc[1, ["temp_f", "precip_in"]] = np.nan
    weather.loc[2, "precip_in"] = np.nan

    out = build_g4_weather(targets, weather, T)

    assert out["g4_temp_f"].tolist() == [74, 92]
    assert out["g4_precip_in"].iloc[0] == pytest.approx(0.1)
    assert pd.isna(out["g4_precip_in"].iloc[1])
    assert_asof_before_T(out, T)


def test_g4_keeps_schema_without_matching_weather():
    from flightdelay.features.weather import G4_AUDIT_ROWS, G4_FEATURES, build_g4_weather

    targets = pd.DataFrame({"origin": ["ORD", None]})
    T = pd.Series(pd.Timestamp("2024-06-15 12:00Z"), index=targets.index)

    result = build_g4_weather(targets, _weather(), T)

    assert [row[0] for row in G4_AUDIT_ROWS] == G4_FEATURES
    assert result[G4_FEATURES[:-1]].isna().all().all()
    assert result["g4_wx_missing"].tolist() == [1, 1]
    assert_asof_before_T(result, T)


def test_g4_uses_the_configured_age_limit_with_partial_observations():
    from flightdelay.features.weather import build_g4_weather

    targets = pd.DataFrame({"origin": ["ORD", "ORD"]})
    T = pd.Series(pd.to_datetime(["2024-06-15 12:00Z", "2024-06-15 12:01Z"]))
    weather = _weather(("ORD", "2024-06-15 11:00", 60))
    weather["gust_kt"] = np.float32(np.nan)

    result = build_g4_weather(targets, weather, T, max_age_h=1)

    assert result["g4_wx_missing"].tolist() == [0, 1]
    assert result["g4_gust_kt"].isna().all()
    assert result.loc[0, "g4_temp_f"] == 60
    assert_asof_before_T(result, T)


@pytest.mark.parametrize("checkpoint_h", load_config().time_curve_hours)
def test_g4_matches_naive_and_passes_shared_leak_checks(checkpoint_h):
    from flightdelay.features.weather import build_g4_weather

    flights = make_synthetic_flights(n_days=4, n_tails=8)
    weather = make_synthetic_weather(flights)
    targets = flights.sample(60, random_state=7)
    T = targets["sched_dep_utc"] - pd.Timedelta(hours=checkpoint_h)
    features = build_g4_weather(targets, weather.sample(frac=1, random_state=10), T)

    for index, target in targets.iterrows():
        cutoff = T.loc[index]
        candidates = weather.loc[
            weather["iata"].eq(target["origin"])
            & weather["obs_utc"].between(cutoff - pd.Timedelta(hours=3), cutoff)
        ].sort_values("obs_utc")
        if candidates.empty:
            assert features.loc[index, "g4_wx_missing"] == 1
            assert pd.isna(features.loc[index, "g4_temp_f"])
            continue
        expected = candidates.iloc[-1]
        assert features.loc[index, "g4_wx_missing"] == 0
        assert features.loc[index, "asof__g4_temp_f"] == expected["obs_utc"]
        assert np.isclose(features.loc[index, "g4_temp_f"], expected["temp_f"])
        assert np.isclose(features.loc[index, "g4_obs_age_min"],
                          (cutoff - expected["obs_utc"]).total_seconds() / 60)

    assert_asof_before_T(features, T)
    tz = {
        "ATL": "America/New_York",
        "ORD": "America/Chicago",
        "DEN": "America/Denver",
        "PHX": "America/Phoenix",
    }
    assert_no_future_dependence(
        build_g4_weather, targets, weather, T, WEATHER_OUTCOMES, sample=40, tz=tz
    )
