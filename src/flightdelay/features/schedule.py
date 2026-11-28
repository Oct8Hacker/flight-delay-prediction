"""G1 — schedule features: what is known about a flight before it is ever flown.

Everything here comes from the published schedule (carrier, route, scheduled times, distance)
or the calendar. Airlines publish schedules weeks ahead, so these values are available at
*any* checkpoint T. That is why every column is stamped ``asof__g1_* = 1970-01-01`` (the shared
"known in advance" stamp from ``flightdelay.features.leak``) and why the column audit lists
them as ``known-in-advance``.

Leak-safety rules this module follows (for the viva):

* It reads **only** schedule columns of the target flight: ``carrier, origin, dest,
  sched_dep_utc, distance, crs_elapsed_min``. It never reads actual times, delays, ``late`` or
  ``diverted``; ``tests/features/test_g1_schedule.py`` scrambles all of those and checks the
  output is unchanged.
* It does **not** count scheduled departures from the cleaned table. Cancelled flights are
  removed during cleaning and a cancellation is only known on the day, so a count built from
  cleaned rows would quietly encode "how many flights were cancelled" — a leak. Airport load
  from the raw schedule (cancellations included) belongs to G3 congestion.
* Calendar values use the **origin's local time**, because passengers, crews and airports run
  on local time (an evening bank of departures at 18:00 local is 23:00Z in New York but 01:00Z
  in Los Angeles). Daylight-saving switches are handled by the IANA time zone database.
"""
from __future__ import annotations

from collections.abc import Mapping

import holidays
import numpy as np
import pandas as pd

ASOF_PREFIX = "asof__"
KNOWN_IN_ADVANCE = pd.Timestamp("1970-01-01", tz="UTC")  # same stamp as flightdelay.features.leak

HOLIDAY_CAP_DAYS = 8  # "no holiday within a week" -> 8, so trees see one value for "far"

G1_COLUMNS: tuple[str, ...] = (
    "g1_hour_local",
    "g1_dow",
    "g1_month",
    "g1_days_to_next_holiday",
    "g1_days_since_holiday",
    "g1_carrier",
    "g1_origin",
    "g1_dest",
    "g1_distance",
    "g1_sched_block_min",
)

_SRC = "BTS schedule"
G1_AUDIT_ROWS: list[tuple[str, str, str, str]] = [
    ("g1_hour_local", f"{_SRC}: CRSDepTime, origin time zone", "known-in-advance",
     "Scheduled departure hour in the origin's local time; fixed when the schedule is published."),
    ("g1_dow", f"{_SRC}: CRSDepTime, origin time zone", "known-in-advance",
     "Local day of week of the scheduled departure (Mon=0); calendar fact known in advance."),
    ("g1_month", f"{_SRC}: CRSDepTime, origin time zone", "known-in-advance",
     "Local month of the scheduled departure; calendar fact known in advance."),
    ("g1_days_to_next_holiday", "US federal holiday calendar (python-holidays)", "known-in-advance",
     "Days until the next US federal holiday (capped at 8); holiday dates are fixed in advance."),
    ("g1_days_since_holiday", "US federal holiday calendar (python-holidays)", "known-in-advance",
     "Days since the last US federal holiday (capped at 8); holiday dates are fixed in advance."),
    ("g1_carrier", f"{_SRC}: Reporting_Airline", "static",
     "Reporting (operating) carrier of the flight; identity fixed in the schedule."),
    ("g1_origin", f"{_SRC}: Origin", "static", "Departure airport; identity fixed in the schedule."),
    ("g1_dest", f"{_SRC}: Dest", "static", "Arrival airport; identity fixed in the schedule."),
    ("g1_distance", f"{_SRC}: Distance", "known-in-advance",
     "Great-circle route distance; property of the scheduled route."),
    ("g1_sched_block_min", f"{_SRC}: CRSElapsedTime", "known-in-advance",
     "Scheduled gate-to-gate time; published with the schedule (padding is a known airline choice)."),
]


def _local_times(targets: pd.DataFrame, tz: Mapping[str, str]) -> pd.Series:
    """Each target's scheduled departure as naive origin-local wall-clock time."""
    t = targets["sched_dep_utc"]
    if not isinstance(t.dtype, pd.DatetimeTZDtype) or str(t.dtype.tz) != "UTC":
        raise ValueError(f"sched_dep_utc must be tz-aware UTC timestamps, got {t.dtype}")
    origins = targets["origin"].astype("string")
    missing = sorted(set(origins.dropna().unique()) - set(tz))
    if missing:
        raise ValueError(f"no time zone for origin airport(s): {missing}")
    # work by position, not label: a duplicated index label must never pull in another row's zone
    local = np.full(len(targets), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    codes = origins.to_numpy(dtype=object, na_value=None)
    for airport in set(codes) - {None}:
        pos = np.flatnonzero(codes == airport)
        local[pos] = t.iloc[pos].dt.tz_convert(tz[airport]).dt.tz_localize(None).to_numpy()
    return pd.Series(local, index=targets.index)


def _holiday_distances(local_days: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(days to next holiday, days since last holiday), both capped at ``HOLIDAY_CAP_DAYS``."""
    if local_days.empty:
        return np.empty(0, dtype="int8"), np.empty(0, dtype="int8")
    years = range(local_days.min().year - 1, local_days.max().year + 2)
    hol = np.array(sorted(holidays.US(years=years)), dtype="datetime64[D]")
    days = local_days.to_numpy(dtype="datetime64[D]")
    nxt = np.searchsorted(hol, days, side="left")  # first holiday on or after the day
    prv = np.searchsorted(hol, days, side="right") - 1  # last holiday on or before the day
    to_next = (hol[nxt] - days).astype(np.int64)
    since = (days - hol[prv]).astype(np.int64)
    cap = HOLIDAY_CAP_DAYS
    return np.minimum(to_next, cap).astype("int8"), np.minimum(since, cap).astype("int8")


def build_g1_schedule(targets: pd.DataFrame, *, tz: Mapping[str, str]) -> pd.DataFrame:
    """G1 schedule features for ``targets`` (cleaned-flights schema), aligned to its index.

    ``tz`` maps origin IATA code -> IANA time zone (``FeatureInputs.tz`` in the dataset build).
    Returns the ``G1_COLUMNS`` plus one ``asof__`` column per feature, all ``KNOWN_IN_ADVANCE``.
    """
    local = _local_times(targets, tz)
    to_next, since = _holiday_distances(local.dt.normalize())

    out = pd.DataFrame(index=targets.index)
    out["g1_hour_local"] = local.dt.hour.astype("int8")
    out["g1_dow"] = local.dt.day_of_week.astype("int8")
    out["g1_month"] = local.dt.month.astype("int8")
    out["g1_days_to_next_holiday"] = pd.Series(to_next, index=targets.index, dtype="int8")
    out["g1_days_since_holiday"] = pd.Series(since, index=targets.index, dtype="int8")
    for c in ("carrier", "origin", "dest"):
        out[f"g1_{c}"] = targets[c].astype("string").astype("category")
    out["g1_distance"] = targets["distance"].astype("float32")
    out["g1_sched_block_min"] = targets["crs_elapsed_min"].astype("float32")

    for c in G1_COLUMNS:
        out[ASOF_PREFIX + c] = pd.Series(KNOWN_IN_ADVANCE, index=targets.index, dtype="datetime64[ns, UTC]")
    return out
