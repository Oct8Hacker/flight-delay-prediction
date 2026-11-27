"""Shared synthetic data for development and tests, until the real BTS/IEM data lands.

``make_synthetic_flights`` returns a table with the *exact* schema of the cleaned flights table
(Task 3, ``data/interim/flights.parquet``); ``make_synthetic_weather`` matches ``clean_asos``
(Task 2). Every feature builder (G1-G5) is developed and tested against these.

Aircraft fly realistic chains of legs (each leg leaves from where the previous one landed,
after a turnaround), delays propagate along the chain, and the data deliberately includes the
awkward cases the plan's Review Focus names: a US DST switch (2024-03-10), a departure at
exactly local midnight (BTS "2400"), missing tail numbers, diverted flights and early departures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FLIGHTS_SCHEMA: dict[str, str] = {
    "flight_id": "int64",
    "fl_date": "datetime64[ns]",
    "carrier": "string",
    "tail": "string",
    "flight_num": "int32",
    "origin": "string",
    "dest": "string",
    "distance": "float32",
    "crs_elapsed_min": "float32",
    "sched_dep_utc": "datetime64[ns, UTC]",
    "sched_arr_utc": "datetime64[ns, UTC]",
    "actual_dep_utc": "datetime64[ns, UTC]",
    "actual_arr_utc": "datetime64[ns, UTC]",
    "dep_delay_min": "float32",
    "arr_delay_min": "float32",
    "diverted": "bool",
    "late": "int8",
}

WEATHER_SCHEMA: dict[str, str] = {
    "iata": "string",
    "obs_utc": "datetime64[ns, UTC]",
    "temp_f": "float32",
    "wind_kt": "float32",
    "gust_kt": "float32",
    "vis_mi": "float32",
    "ceiling_ft": "float32",
    "precip_in": "float32",
    "wx_ts": "int8",
    "wx_snow": "int8",
    "wx_fog": "int8",
    "wx_rain": "int8",
}

# real airports so timezone handling (incl. Phoenix, which has no DST) is exercised
_AIRPORTS = {
    "ATL": "America/New_York",
    "ORD": "America/Chicago",
    "DEN": "America/Denver",
    "PHX": "America/Phoenix",
    "LAX": "America/Los_Angeles",
    "JFK": "America/New_York",
}
_CARRIERS = ["AA", "DL", "UA", "WN"]


def make_synthetic_flights(
    n_days: int = 10,
    n_airports: int = 4,
    n_tails: int = 30,
    seed: int = 0,
    start: str = "2024-03-05",
) -> pd.DataFrame:
    """Synthetic cleaned-flights table (Task 3 schema), sorted by ``sched_dep_utc``."""
    rng = np.random.default_rng(seed)
    airports = list(_AIRPORTS)[:n_airports]
    late_thr = 15
    rows = []
    day0 = pd.Timestamp(start)
    nan_tails = set(rng.choice(n_tails, size=max(1, n_tails // 15), replace=False).tolist())

    for d in range(n_days):
        day = day0 + pd.Timedelta(days=d)
        for t in range(n_tails):
            carrier = _CARRIERS[t % len(_CARRIERS)]
            here = airports[rng.integers(len(airports))]
            tz = _AIRPORTS[here]
            # first leg between 05:00 and 09:00 local
            local = day + pd.Timedelta(minutes=int(rng.integers(5 * 60, 9 * 60)))
            sched_dep = local.tz_localize(tz, nonexistent="shift_forward", ambiguous=True).tz_convert("UTC")
            prev_arr_delay = 0.0
            for _leg in range(int(rng.integers(3, 6))):
                dest = rng.choice([a for a in airports if a != here])
                elapsed = float(rng.integers(60, 300))
                sched_arr = sched_dep + pd.Timedelta(minutes=elapsed)
                # delay propagates from the inbound leg, plus airport noise; some early departures
                inherited = max(0.0, prev_arr_delay - float(rng.integers(0, 40)))
                noise = rng.exponential(12.0) - 6.0 if rng.random() > 0.05 else rng.exponential(90.0)
                dep_delay = float(round(inherited + noise))
                diverted = bool(rng.random() < 0.02)
                arr_delay = np.nan if diverted else float(round(dep_delay + rng.normal(0, 8)))
                rows.append(
                    dict(
                        fl_date=sched_dep.tz_convert(_AIRPORTS[here]).tz_localize(None).normalize(),
                        carrier=carrier,
                        tail=None if t in nan_tails else f"N{1000 + t}{carrier}",
                        flight_num=int(rng.integers(100, 9999)),
                        origin=here,
                        dest=str(dest),
                        distance=elapsed * 7.5,
                        crs_elapsed_min=elapsed,
                        sched_dep_utc=sched_dep,
                        sched_arr_utc=sched_arr,
                        dep_delay_min=dep_delay,
                        arr_delay_min=arr_delay,
                        diverted=diverted,
                    )
                )
                prev_arr_delay = 0.0 if diverted else arr_delay
                here = str(dest)
                sched_dep = sched_arr + pd.Timedelta(minutes=int(rng.integers(30, 90)))

    # one departure at exactly local midnight (what BTS encodes as "2400" of the previous day)
    midnight = (day0 + pd.Timedelta(days=1)).tz_localize(_AIRPORTS[airports[0]]).tz_convert("UTC")
    rows.append(
        dict(
            fl_date=day0 + pd.Timedelta(days=1), carrier="DL", tail="N9999DL", flight_num=2400,
            origin=airports[0], dest=airports[1], distance=900.0, crs_elapsed_min=120.0,
            sched_dep_utc=midnight, sched_arr_utc=midnight + pd.Timedelta(minutes=120),
            dep_delay_min=20.0, arr_delay_min=15.0, diverted=False,
        )
    )

    df = pd.DataFrame(rows)
    df["sched_dep_utc"] = df["sched_dep_utc"].dt.tz_convert("UTC")
    df["sched_arr_utc"] = df["sched_arr_utc"].dt.tz_convert("UTC")
    df["actual_dep_utc"] = df["sched_dep_utc"] + pd.to_timedelta(df["dep_delay_min"], unit="min")
    df["actual_arr_utc"] = df["sched_arr_utc"] + pd.to_timedelta(df["arr_delay_min"], unit="min")
    df["late"] = (df["dep_delay_min"] >= late_thr).astype("int8")
    df = df.sort_values(["sched_dep_utc", "carrier", "flight_num"], kind="stable").reset_index(drop=True)
    df.insert(0, "flight_id", np.arange(len(df), dtype="int64"))
    return df[list(FLIGHTS_SCHEMA)].astype(FLIGHTS_SCHEMA)


def make_synthetic_weather(flights: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Hourly METAR-like observations (``clean_asos`` schema) for every airport in ``flights``.

    Observations are at :53 past the hour like real METARs, with a deliberate 5-hour outage at
    the first airport so the 'stale observation -> missing' rule can be tested.
    """
    rng = np.random.default_rng(seed)
    start = flights["sched_dep_utc"].min().floor("D") - pd.Timedelta(days=1)
    end = flights["sched_dep_utc"].max().ceil("D") + pd.Timedelta(days=1)
    hours = pd.date_range(start, end, freq="h", tz="UTC") + pd.Timedelta(minutes=53)
    airports = sorted(set(flights["origin"]) | set(flights["dest"]))
    frames = []
    for i, ap in enumerate(airports):
        obs = hours
        if i == 0:  # outage
            gap_start = hours[len(hours) // 2]
            obs = hours[(hours < gap_start) | (hours >= gap_start + pd.Timedelta(hours=5))]
        n = len(obs)
        wx = rng.random(n)
        frames.append(
            pd.DataFrame(
                dict(
                    iata=ap,
                    obs_utc=obs,
                    temp_f=rng.normal(50, 15, n),
                    wind_kt=rng.gamma(2.0, 5.0, n),
                    gust_kt=np.where(rng.random(n) < 0.2, rng.gamma(4.0, 6.0, n), np.nan),
                    vis_mi=np.clip(rng.normal(9, 3, n), 0.25, 10),
                    ceiling_ft=np.where(rng.random(n) < 0.5, 99999.0, rng.integers(2, 250, n) * 100.0),
                    precip_in=np.where(wx < 0.15, rng.exponential(0.05, n), 0.0),
                    wx_ts=(wx < 0.03).astype("int8"),
                    wx_snow=((wx >= 0.03) & (wx < 0.06)).astype("int8"),
                    wx_fog=((wx >= 0.06) & (wx < 0.10)).astype("int8"),
                    wx_rain=(wx < 0.15).astype("int8"),
                )
            )
        )
    df = pd.concat(frames, ignore_index=True).sort_values(["iata", "obs_utc"]).reset_index(drop=True)
    return df[list(WEATHER_SCHEMA)].astype(WEATHER_SCHEMA)
