import pandas as pd

from tests.fixtures.synthetic import (
    FLIGHTS_SCHEMA,
    WEATHER_SCHEMA,
    make_synthetic_flights,
    make_synthetic_weather,
)


def test_synthetic_matches_schema():
    flights = make_synthetic_flights()
    assert list(flights.columns) == list(FLIGHTS_SCHEMA)
    for col, dtype in FLIGHTS_SCHEMA.items():
        assert str(flights[col].dtype) == dtype, col
    weather = make_synthetic_weather(flights)
    assert list(weather.columns) == list(WEATHER_SCHEMA)
    for col, dtype in WEATHER_SCHEMA.items():
        assert str(weather[col].dtype) == dtype, col


def test_synthetic_contains_edge_cases():
    f = make_synthetic_flights()
    assert f["flight_id"].is_unique
    assert f["tail"].isna().any(), "needs NaN tails"
    assert f["diverted"].any(), "needs diverted flights"
    assert f.loc[f["diverted"], "actual_arr_utc"].isna().all()
    assert (f["late"] == (f["dep_delay_min"] >= 15).astype("int8")).all()
    assert (f["actual_dep_utc"] == f["sched_dep_utc"] + pd.to_timedelta(f["dep_delay_min"], unit="min")).all()
    # spans the 2024-03-10 US DST switch
    assert f["sched_dep_utc"].min() < pd.Timestamp("2024-03-10", tz="UTC") < f["sched_dep_utc"].max()
    # aircraft fly multiple legs so rotation features have something to find
    assert f.dropna(subset=["tail"]).groupby("tail").size().max() > 3


def test_synthetic_is_deterministic():
    pd.testing.assert_frame_equal(make_synthetic_flights(seed=1), make_synthetic_flights(seed=1))
