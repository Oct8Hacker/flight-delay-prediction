"""Normalize BTS flights without using actual clock fields to infer dates."""

from collections import Counter

import numpy as np
import pandas as pd

from flightdelay.config import Config


def normalize_tail_numbers(values: pd.Series) -> pd.Series:
    """Restore omitted US registration prefixes and retain recorded identifiers."""
    tails = values.astype("string").str.strip()
    us_without_prefix = tails.str.fullmatch(r"[0-9]{1,4}[A-Z]{0,2}", na=False)
    return tails.mask(us_without_prefix, "N" + tails).mask(tails.eq(""))


def _scheduled_departures(
    dates: pd.Series, clocks: pd.Series, zones: pd.Series
) -> pd.Series:
    minutes = (clocks // 100) * 60 + clocks % 100
    # 2400 becomes 1440 minutes and rolls into the following local day.
    local = dates + pd.to_timedelta(minutes.astype("int64"), unit="min")
    utc = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns, UTC]")
    for zone, indices in zones.groupby(zones, sort=False).groups.items():
        localized = local.loc[indices].dt.tz_localize(
            zone, nonexistent="shift_forward", ambiguous=True
        )
        utc.loc[indices] = localized.dt.tz_convert("UTC")
    return utc


def clean_bts(
    raw: pd.DataFrame, airports: pd.DataFrame, cfg: Config
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean a batch of BTS records and count each exclusion once."""
    raw = raw.reset_index(drop=True)
    zones = raw["Origin"].map(airports.set_index("iata")["tz"])
    dates = pd.to_datetime(raw["FlightDate"], format="%Y-%m-%d", errors="coerce").astype(
        "datetime64[ns]"
    )
    clocks = pd.to_numeric(raw["CRSDepTime"], errors="coerce").astype("float64")
    valid_clock = (
        clocks.between(0, 2359) & clocks.mod(100).lt(60) & clocks.mod(1).eq(0)
    ) | clocks.eq(2400)
    dep_delay = pd.to_numeric(raw["DepDelay"], errors="coerce").astype("float64")
    flight_num = pd.to_numeric(
        raw["Flight_Number_Reporting_Airline"], errors="coerce"
    ).astype("float64")
    valid_flight_num = flight_num.between(0, np.iinfo(np.int32).max) & flight_num.mod(1).eq(0)
    report = {"input_rows": len(raw)}
    keep = pd.Series(True, index=raw.index)
    for rule, drop in (
        ("dropped_cancelled", raw["Cancelled"].eq(1).fillna(False)),
        ("dropped_missing_dep_delay", ~np.isfinite(dep_delay)),
        ("dropped_unknown_origin_tz", zones.isna()),
        ("dropped_invalid_schedule", dates.isna() | ~valid_clock),
        ("dropped_invalid_flight_number", ~valid_flight_num),
    ):
        report[rule] = int((keep & drop).sum())
        keep &= ~drop

    rows = raw.loc[keep]
    sched_dep = _scheduled_departures(dates.loc[keep], clocks.loc[keep], zones.loc[keep])
    dep_delay = dep_delay.loc[keep].astype("float32")
    elapsed = rows["CRSElapsedTime"].astype("float32").replace([np.inf, -np.inf], np.nan)
    arr_delay = rows["ArrDelay"].astype("float32").replace([np.inf, -np.inf], np.nan)
    sched_arr = sched_dep + pd.to_timedelta(elapsed, unit="min")
    diverted = rows["Diverted"].eq(1).fillna(False).astype("bool")
    tail = normalize_tail_numbers(rows["Tail_Number"])

    flights = pd.DataFrame(
        {
            "flight_id": np.arange(len(rows), dtype="int64"),
            "fl_date": dates.loc[keep],
            "carrier": rows["Reporting_Airline"].astype("string"),
            "tail": tail,
            "flight_num": flight_num.loc[keep].astype("int32"),
            "origin": rows["Origin"].astype("string"),
            "dest": rows["Dest"].astype("string"),
            "distance": rows["Distance"].astype("float32"),
            "crs_elapsed_min": elapsed,
            "sched_dep_utc": sched_dep,
            "sched_arr_utc": sched_arr,
            # Delay minutes are relative to the scheduled instant, even at midnight.
            "actual_dep_utc": sched_dep + pd.to_timedelta(dep_delay, unit="min"),
            "actual_arr_utc": (sched_arr + pd.to_timedelta(arr_delay, unit="min")).mask(diverted),
            "dep_delay_min": dep_delay,
            "arr_delay_min": arr_delay,
            "diverted": diverted,
            "late": dep_delay.ge(cfg.late_threshold_min).astype("int8"),
        },
        index=rows.index,
    ).reset_index(drop=True)
    flight_key = ["carrier", "flight_num", "fl_date", "origin"]
    duplicates = flights.duplicated(flight_key)
    if duplicates.any():
        duplicate_key = flights.loc[duplicates, flight_key].iloc[0].to_dict()
        raise ValueError(f"Duplicate BTS flight key: {duplicate_key}")
    report["duplicate_rows"] = int(raw.duplicated().sum())
    report["missing_or_invalid_tail"] = int(tail.isna().sum())
    report["missing_elapsed_time"] = int(elapsed.isna().sum())
    report["diverted_kept"] = int(diverted.sum())
    report["output_rows"] = len(flights)
    return flights, report


def development_airport_counts(flights: pd.DataFrame, cfg: Config) -> Counter[str]:
    """Count origins that depart within the development period."""
    in_dev = flights["sched_dep_utc"].between(cfg.window_start, cfg.dev_end)
    return Counter(flights.loc[in_dev, "origin"].value_counts().to_dict())


def rank_airports(counts: Counter[str], limit: int) -> list[str]:
    """Rank origins by departure count, breaking ties by IATA code."""
    return sorted(counts, key=lambda airport: (-counts[airport], airport))[:limit]


def top_airports(flights: pd.DataFrame, cfg: Config) -> list[str]:
    """Rank origins using only development departures."""
    return rank_airports(development_airport_counts(flights, cfg), cfg.n_top_airports)
