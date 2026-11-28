from dataclasses import replace
import sys
from zipfile import ZipFile

import pandas as pd
import pytest

from flightdelay.config import load_config
from tests.fixtures.synthetic import FLIGHTS_SCHEMA


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def airports():
    return pd.DataFrame({"iata": ["ORD", "PHX"], "tz": ["America/Chicago", "America/Phoenix"]})


def _raw(*overrides):
    base = {
        "FlightDate": "2024-01-15",
        "Reporting_Airline": "AA",
        "Tail_Number": "N123AA",
        "Flight_Number_Reporting_Airline": "42",
        "Origin": "ORD",
        "Dest": "PHX",
        "CRSDepTime": "1010",
        "DepTime": "1110",
        "DepDelay": 15.0,
        "CRSArrTime": "1201",
        "ArrDelay": -5.0,
        "CRSElapsedTime": 205.0,
        "Cancelled": 0,
        "Diverted": 0,
        "DivReachedDest": None,
        "DivArrDelay": None,
        "Distance": 1440.0,
    }
    return pd.DataFrame(
        [base | {"Flight_Number_Reporting_Airline": str(42 + i)} | row
         for i, row in enumerate(overrides)]
    )


def test_2400_rolls_to_next_day(airports, cfg):
    from flightdelay.clean import clean_bts

    flights, _ = clean_bts(_raw({"CRSDepTime": "2400"}), airports, cfg)

    assert flights.loc[0, "fl_date"] == pd.Timestamp("2024-01-15")
    assert flights.loc[0, "sched_dep_utc"] == pd.Timestamp("2024-01-16 06:00Z")
    assert dict(zip(flights.columns, flights.dtypes.astype(str), strict=True)) == FLIGHTS_SCHEMA


def test_actual_dep_uses_delay(airports, cfg):
    from flightdelay.clean import clean_bts

    raw = _raw({"CRSDepTime": "2350", "DepTime": "1700", "DepDelay": 30})
    flights, _ = clean_bts(raw, airports, cfg)

    assert flights.loc[0, "actual_dep_utc"] == pd.Timestamp("2024-01-16 06:20Z")
    assert flights.loc[0, "sched_arr_utc"] == pd.Timestamp("2024-01-16 09:15Z")
    assert flights.loc[0, "actual_arr_utc"] == pd.Timestamp("2024-01-16 09:10Z")


@pytest.mark.parametrize(("day", "expected"), [
    ("2023-03-12", "2023-03-12 08:00Z"),
    ("2024-03-10", "2024-03-10 08:00Z"),
])
def test_dst_spring_forward(airports, cfg, day, expected):
    from flightdelay.clean import clean_bts

    raw = _raw(
        {"FlightDate": day, "CRSDepTime": "0230"},
        {"FlightDate": day, "CRSDepTime": "0300"},
    )
    flights, _ = clean_bts(raw, airports, cfg)

    assert flights["sched_dep_utc"].tolist() == [pd.Timestamp(expected)] * 2
    assert flights["flight_id"].tolist() == [0, 1]


def test_dst_fall_back_uses_first_occurrence(airports, cfg):
    from flightdelay.clean import clean_bts

    raw = _raw({"FlightDate": "2023-11-05", "CRSDepTime": "0130"})
    flights, _ = clean_bts(raw, airports, cfg)

    assert flights.loc[0, "sched_dep_utc"] == pd.Timestamp("2023-11-05 06:30Z")


def test_cancelled_dropped_diverted_kept(airports, cfg):
    from flightdelay.clean import clean_bts

    raw = _raw({"Cancelled": 1, "DepDelay": None}, {"Diverted": 1})
    flights, report = clean_bts(raw, airports, cfg)

    assert report["dropped_cancelled"] == 1
    assert report["dropped_missing_dep_delay"] == 0
    assert flights["diverted"].tolist() == [True]
    assert flights["actual_dep_utc"].notna().all()
    assert flights["actual_arr_utc"].isna().all()


def test_raw_schedule_keeps_unobserved_legs_and_shares_ids(airports, cfg):
    from flightdelay.clean import clean_bts_with_schedule

    raw = _raw(
        {"Cancelled": 1, "DepDelay": None, "ArrDelay": None, "Tail_Number": None},
        {"DepDelay": None, "ArrDelay": None, "CRSDepTime": "2400"},
        {"Diverted": 1, "Tail_Number": "323NV"},
        {"Origin": "ZZZ"},
        {"CRSDepTime": "1260"},
        {"Flight_Number_Reporting_Airline": "?"},
    )
    flights, schedule, report = clean_bts_with_schedule(raw, airports, cfg)

    assert schedule["flight_id"].tolist() == [0, 1, 2]
    assert flights["flight_id"].tolist() == [2]
    assert schedule["cancelled"].tolist() == [True, False, False]
    assert schedule["diverted"].tolist() == [False, False, True]
    assert pd.isna(schedule.loc[0, "tail"])
    assert schedule.loc[2, "tail"] == "N323NV"
    assert schedule.loc[1, "sched_dep_utc"] == pd.Timestamp("2024-01-16 06:00Z")
    assert schedule.loc[2, "actual_dep_utc"] == pd.Timestamp("2024-01-15 16:25Z")
    assert schedule["actual_arr_utc"].isna().all()
    assert schedule.loc[:1, "actual_dep_utc"].isna().all()
    assert report["schedule_output_rows"] == 3
    assert report["schedule_dropped_unknown_origin_tz"] == 1
    assert report["schedule_dropped_invalid_schedule"] == 1
    assert report["schedule_dropped_invalid_flight_number"] == 1


def test_schedule_uses_diverted_arrival_only_at_scheduled_destination(airports, cfg):
    from flightdelay.clean import clean_bts_with_schedule

    raw = _raw(
        {"Diverted": 1, "DivReachedDest": 1, "DivArrDelay": 30},
        {"Diverted": 1, "DivReachedDest": 0, "DivArrDelay": 10},
        {"Cancelled": 1, "DepDelay": 60, "ArrDelay": None},
    )
    flights, schedule, _ = clean_bts_with_schedule(raw, airports, cfg)

    assert schedule.loc[0, "actual_arr_utc"] == pd.Timestamp("2024-01-15 20:05Z")
    assert pd.isna(schedule.loc[1, "actual_arr_utc"])
    assert schedule.loc[2, "actual_dep_utc"] == pd.Timestamp("2024-01-15 17:10Z")
    assert flights["actual_arr_utc"].isna().all()


def test_late_label_boundary(airports, cfg):
    from flightdelay.clean import clean_bts

    flights, _ = clean_bts(_raw({"DepDelay": 14}, {"DepDelay": 15}), airports, cfg)

    assert flights["late"].tolist() == [0, 1]
    assert flights["late"].dtype == "int8"


def test_allegiant_tail_is_normalized_and_only_empty_tails_are_missing(airports, cfg):
    from flightdelay.clean import clean_bts

    raw = _raw(
        {"Tail_Number": None}, {"Tail_Number": " "}, {"Tail_Number": "N123AA"},
        {"Reporting_Airline": "G4", "Tail_Number": "323NV"},
        {"Reporting_Airline": "G4", "Tail_Number": "SS1"},
    )
    flights, report = clean_bts(raw, airports, cfg)

    assert flights["tail"].isna().tolist() == [True, True, False, False, False]
    assert flights["tail"].dropna().tolist() == ["N123AA", "N323NV", "SS1"]
    assert report["missing_or_invalid_tail"] == 2


def test_invalid_and_duplicate_rows_are_counted(airports, cfg):
    from flightdelay.clean import clean_bts

    cancelled = {"Cancelled": 1, "Origin": "ZZZ", "Flight_Number_Reporting_Airline": "1"}
    missing_delay = {"DepDelay": None, "CRSDepTime": "1260", "Flight_Number_Reporting_Airline": "2"}
    raw = _raw(
        cancelled, cancelled, missing_delay, missing_delay,
        {"Origin": "ZZZ"}, {"CRSDepTime": "1260"},
        {"Flight_Number_Reporting_Airline": "BAD"}, {}, {},
    )
    flights, report = clean_bts(raw, airports, cfg)

    assert report["dropped_cancelled"] == 2
    assert report["dropped_missing_dep_delay"] == 2
    assert report["dropped_unknown_origin_tz"] == 1
    assert report["dropped_invalid_schedule"] == 1
    assert report["dropped_invalid_flight_number"] == 1
    assert report["duplicate_rows"] == 2
    assert report["output_rows"] == len(flights) == 2
    assert flights["flight_id"].tolist() == [7, 8]


def test_rejects_duplicate_flight_keys(airports, cfg):
    from flightdelay.clean import clean_bts

    raw = _raw(
        {"Flight_Number_Reporting_Airline": "42"},
        {"Flight_Number_Reporting_Airline": "42", "CRSDepTime": "1230"},
    )

    with pytest.raises(ValueError, match="Duplicate BTS flight key"):
        clean_bts(raw, airports, cfg)


def test_schedule_rejects_duplicate_key_even_if_one_leg_is_cancelled(airports, cfg):
    from flightdelay.clean import clean_bts_with_schedule

    raw = _raw(
        {"Flight_Number_Reporting_Airline": "42"},
        {"Flight_Number_Reporting_Airline": "42", "Cancelled": 1, "DepDelay": None},
    )

    with pytest.raises(ValueError, match="Duplicate BTS flight key"):
        clean_bts_with_schedule(raw, airports, cfg)


def test_top_airports_uses_development_dates_and_stable_ties(cfg):
    from flightdelay.clean import top_airports

    flights = pd.DataFrame({
        "origin": ["PHX", "ORD", "BOS", "PHX", "PHX", "PHX", "SJU"],
        "sched_dep_utc": pd.to_datetime([
            "2023-01-01", "2024-04-30", "2024-04-30", "2024-05-01",
            "2024-05-02", "2022-12-31", "2024-05-01",
        ], utc=True),
    })

    assert top_airports(flights, replace(cfg, n_top_airports=2)) == ["BOS", "ORD"]


@pytest.mark.parametrize("override_airports_file", [False, True])
def test_clean_stage_writes_partitioned_flights_and_dev_airports(
    cfg, tmp_path, monkeypatch, override_airports_file
):
    from scripts import build_dataset

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "airports.csv").write_text(
        "ident,iso_country,iata_code,latitude_deg,longitude_deg\n"
        "KORD,US,ORD,41.9786,-87.9048\nKPHX,US,PHX,33.4343,-112.0116\n",
        encoding="utf-8",
    )
    for month, day, origin in [(4, "2024-04-30", "ORD"), (5, "2024-05-02", "PHX")]:
        name = f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_{month}.zip"
        completed = {"FlightDate": day, "Origin": origin}
        if month == 5:
            completed |= {"Diverted": 1, "DivReachedDest": 1, "DivArrDelay": 30}
        rows = [completed]
        if month == 4:
            rows.insert(0, completed | {"Cancelled": 1, "DepDelay": None, "ArrDelay": None})
        with ZipFile(raw / name, "w") as archive:
            archive.writestr("flights.csv", _raw(*rows).to_csv(index=False))
    interim = tmp_path / "interim"
    reports = tmp_path / "reports"
    config_file = tmp_path / "default.yaml"
    monkeypatch.setattr(build_dataset, "DEFAULT_CONFIG", config_file)
    monkeypatch.setattr(build_dataset, "load_config", lambda _: replace(
        cfg,
        window_start=pd.Timestamp("2024-04-01", tz="UTC"),
        window_end=pd.Timestamp("2024-05-31 23:59:59", tz="UTC"),
        n_top_airports=2,
        paths={"raw": raw, "interim": interim, "reports": reports},
    ))
    args = ["build_dataset.py", "--stage", "clean"]
    airports_file = tmp_path / "airports_top2.txt"
    if override_airports_file:
        airports_file = tmp_path / "custom-airports.txt"
        args.extend(["--airports-file", str(airports_file)])
    monkeypatch.setattr(sys, "argv", args)

    def unexpected_parquet_reread(*args, **kwargs):
        pytest.fail("Development counts should be aggregated while writing monthly batches")

    with monkeypatch.context() as stage:
        stage.setattr(build_dataset.pd, "read_parquet", unexpected_parquet_reread)
        build_dataset.main()

    flights = pd.read_parquet(interim / "flights.parquet")
    schedule = pd.read_parquet(interim / "schedule.parquet")
    assert flights["flight_id"].tolist() == [1, 2]
    assert schedule["flight_id"].tolist() == [0, 1, 2]
    assert schedule["cancelled"].tolist() == [True, False, False]
    assert flights["origin"].tolist() == ["ORD", "PHX"]
    common = [column for column in schedule if column in flights and column != "actual_arr_utc"]
    pd.testing.assert_frame_equal(schedule.loc[1:, common].reset_index(drop=True), flights[common])
    assert schedule.loc[2, "actual_arr_utc"] == pd.Timestamp("2024-05-02 21:05Z")
    assert pd.isna(flights.loc[1, "actual_arr_utc"])
    assert airports_file.read_text(encoding="utf-8") == "ORD\n"
    report = pd.read_csv(reports / "tables" / "cleaning_report.csv").set_index("rule")
    assert report.loc["input_rows", "count"] == report.loc["schedule_output_rows", "count"] == 3
    assert report.loc["output_rows", "count"] == 2

    may_archive = raw / "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_5.zip"
    with ZipFile(may_archive, "w") as archive:
        archive.writestr(
            "flights.csv", _raw({"FlightDate": "2024-05-02", "Origin": "ORD"}).to_csv(index=False)
        )

    def fail_report(*args, **kwargs):
        raise OSError("report destination unavailable")

    with monkeypatch.context() as stage:
        stage.setattr(pd.DataFrame, "to_csv", fail_report)
        with pytest.raises(OSError, match="report destination"):
            build_dataset.main()

    assert pd.read_parquet(interim / "flights.parquet")["origin"].tolist() == ["ORD", "PHX"]
    assert pd.read_parquet(interim / "schedule.parquet")["origin"].tolist() == ["ORD", "ORD", "PHX"]
