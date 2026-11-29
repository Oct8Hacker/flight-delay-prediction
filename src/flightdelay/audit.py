"""Column audit: every input column and every feature, with when its value becomes known.

Why this exists: a leak usually enters as a column that *looks* harmless, such as a delay
already recorded in the raw file, a cancellation flag, or a rate fitted on test months. Writing
down, per column, which of the four types it is forces that question to be answered once, in
one reviewable place. ``outcome_like`` lets the dataset build refuse any feature marked
outcome-like, and ``unaudited`` refuses any feature nobody has classified.

The four types:

- **known-in-advance**: fixed by the published schedule or the calendar before any
  checkpoint (carrier, route, scheduled times, distance).
- **observed-by-T**: an event that actually happened at or before T (another flight's actual
  departure, a METAR issued before T). Features of this type carry an ``asof__`` stamp
  checked by ``flightdelay.features.leak``.
- **static**: reference data or long-run statistics fitted on development data only and
  frozen for the test period (airport time zones, fitted rates and encodings).
- **outcome-like**: this flight's own outcome, or anything with no timestamp (diversions,
  cancellations). It must never be a feature.

Each feature group adds its own rows as ``GX_AUDIT_ROWS`` in its builder module. Rows may be
``AuditRow`` objects or ``(column, source, audit_type, justification)`` tuples.
``python -m flightdelay.audit`` regenerates ``reports/tables/column_audit.{csv,md}``.
"""
from __future__ import annotations

import importlib
from collections.abc import Iterable
from dataclasses import astuple, dataclass
from pathlib import Path

import pandas as pd

from flightdelay.config import REPO_ROOT
from flightdelay.data.bts import BTS_COLUMNS

AUDIT_TYPES = ("known-in-advance", "observed-by-T", "static", "outcome-like")
KNOWN, OBSERVED, STATIC, OUTCOME = AUDIT_TYPES

DEFAULT_OUT = REPO_ROOT / "reports" / "tables" / "column_audit"


@dataclass(frozen=True)
class AuditRow:
    column: str
    source: str
    audit_type: str
    justification: str

    def __post_init__(self):
        if self.audit_type not in AUDIT_TYPES:
            raise ValueError(f"{self.column}: audit_type {self.audit_type!r} not in {AUDIT_TYPES}")
        if not self.justification.strip():
            raise ValueError(f"{self.column}: justification is empty")


def as_rows(rows: Iterable[AuditRow | tuple[str, str, str, str]]) -> list[AuditRow]:
    """Accept AuditRow objects or the ``(column, source, audit_type, justification)`` tuples."""
    return [r if isinstance(r, AuditRow) else AuditRow(*r) for r in rows]


_OWN = "This flight's own outcome. It is the label (or derived from it), known only after departure."
_OTHERS = ("Never a feature for this flight. Other flights' values enter features only "
           "through an actual time <= T.")
_UNDATED = "BTS gives no time for it, so it can never be shown to be known by T."



def _in_reader_order(rows: list[AuditRow], columns: Iterable[str]) -> list[AuditRow]:
    """``rows`` in the reader's column order. Every column read needs exactly one row."""
    by_column = {r.column: r for r in rows}
    columns = tuple(columns)
    missing = [c for c in columns if c not in by_column]
    if missing:
        raise ValueError(f"BTS columns read with no audit row: {missing}")
    extra = [c for c in by_column if c not in columns]
    if extra:
        raise ValueError(f"audit rows for BTS columns not read by the reader: {extra}")
    return [by_column[c] for c in columns]


# The 15 columns read by ``flightdelay.data.bts.read_bts_month``, in reader order
# (``BTS_COLUMNS``). Importing fails if the reader and these rows disagree.
BTS_READ: list[AuditRow] = _in_reader_order(as_rows([
    ("FlightDate", "BTS", KNOWN, "Scheduled local date of departure, published with the schedule."),
    ("Reporting_Airline", "BTS", KNOWN, "Operating carrier, fixed by the schedule."),
    ("Tail_Number", "BTS", KNOWN,
     "Aircraft assignments are planned in advance and most flights keep them. BTS records the "
     "aircraft that actually flew, so a same-day swap puts future information into the "
     "rotation links. Limitation: BTS does not record the planned aircraft, so the swap "
     "effect cannot be measured or separated from G5's real signal, and its bias has no "
     "known sign."),
    ("Flight_Number_Reporting_Airline", "BTS", KNOWN, "Flight number, fixed by the schedule."),
    ("Origin", "BTS", KNOWN, "Scheduled origin airport."),
    ("Dest", "BTS", KNOWN, "Scheduled destination airport."),
    ("CRSDepTime", "BTS", KNOWN, "Scheduled (CRS) local departure time, hhmm, including 2400."),
    ("DepTime", "BTS", OUTCOME,
     "Actual local departure clock time. Not used: actual_dep_utc is built from DepDelay instead."),
    ("DepDelay", "BTS", OUTCOME, "Minutes late at departure: the source of the LATE label. " + _OTHERS),
    ("CRSArrTime", "BTS", KNOWN, "Scheduled local arrival time."),
    ("ArrDelay", "BTS", OUTCOME, "Minutes late at arrival, known only after this flight lands. " + _OTHERS),
    ("CRSElapsedTime", "BTS", KNOWN, "Scheduled block time in minutes."),
    ("Cancelled", "BTS", OUTCOME,
     "Cancellation flag. " + _UNDATED + " Builders never read it. A cancelled leg has departed "
     "by T only if BTS recorded a departure (pushback before the cancellation) at or before T."),
    ("Diverted", "BTS", OUTCOME,
     "Diversion flag. " + _UNDATED + " Builders never read it. A diverted leg has arrived by T "
     "only if it reached its scheduled destination (DivArrDelay) at or before T."),
    ("Distance", "BTS", KNOWN, "Distance between the airports in miles, fixed by the route."),
]), BTS_COLUMNS)
BTS_READ_COLUMNS = tuple(r.column for r in BTS_READ)

# Diversion fields read only to build the raw schedule (read_bts_month(include_diversion_details=True)).
BTS_DIVERSION: list[AuditRow] = as_rows([
    ("DivReachedDest", "BTS", OUTCOME,
     "Whether a diverted flight reached its scheduled destination. Used only to decide whether the "
     "schedule's actual_arr_utc exists. " + _UNDATED),
    ("DivArrDelay", "BTS", OUTCOME,
     "Arrival delay at the scheduled destination for a diverted flight that reached it. Enters the "
     "schedule as actual_arr_utc. " + _OTHERS),
])

# Columns in the BTS file that we deliberately do not read. They are listed so the audit
# shows they were considered and why they stay out.
BTS_NOT_READ: list[AuditRow] = as_rows(
    [(c, "BTS (not read)", KNOWN, why) for c, why in [
        ("DepTimeBlk", "Scheduled departure hour block. Redundant with CRSDepTime."),
        ("ArrTimeBlk", "Scheduled arrival hour block. Redundant with CRSArrTime."),
    ]]
    + [(c, "BTS (not read)", OUTCOME, why) for c, why in [
        ("DepDelayMinutes", "DepDelay floored at 0: this flight's outcome."),
        ("DepDel15", "Equal to the LATE label itself."),
        ("DepartureDelayGroups", "Binned DepDelay: this flight's outcome."),
        ("TaxiOut", "Taxi-out minutes, measured after pushback."),
        ("WheelsOff", "Take-off time, after departure."),
        ("WheelsOn", "Landing time, after departure."),
        ("TaxiIn", "Taxi-in minutes, after landing."),
        ("ArrTime", "Actual arrival clock time."),
        ("ArrDelayMinutes", "ArrDelay floored at 0."),
        ("ArrDel15", "Arrival-late flag."),
        ("ArrivalDelayGroups", "Binned ArrDelay."),
        ("CancellationCode", "Reason for a cancellation. " + _UNDATED),
        ("ActualElapsedTime", "Actual gate-to-gate minutes, after arrival."),
        ("AirTime", "Actual airborne minutes, after arrival."),
        ("CarrierDelay", "Delay-cause minutes, assigned after the flight."),
        ("WeatherDelay", "Delay-cause minutes, assigned after the flight."),
        ("NASDelay", "Delay-cause minutes, assigned after the flight."),
        ("SecurityDelay", "Delay-cause minutes, assigned after the flight."),
        ("LateAircraftDelay", "Delay-cause minutes, assigned after the flight. This is what G5 "
                              "estimates honestly."),
        ("FirstDepTime", "First gate departure time for a flight that returned to the gate."),
        ("TotalAddGTime", "Extra gate time after a gate return."),
        ("LongestAddGTime", "Extra gate time after a gate return."),
        ("DivAirportLandings", "Diversion detail. " + _UNDATED),
    ]]
)

# The cleaned flights table (flightdelay.clean.clean_bts, data/interim/flights.parquet).
CLEANED: list[AuditRow] = as_rows([
    ("flight_id", "clean_bts", KNOWN,
     "BTS source-row position in the chronologically ordered archives, shared with the raw "
     "schedule, so cleaned IDs have gaps. Meta column. Never a feature."),
    ("fl_date", "BTS FlightDate", KNOWN,
     "BTS scheduled date. A 2400 departure keeps the previous day here, so 'today' uses the "
     "origin-local date of sched_dep_utc instead."),
    ("carrier", "BTS Reporting_Airline", KNOWN, "Operating carrier from the schedule."),
    ("tail", "BTS Tail_Number", KNOWN,
     "Tail from clean.normalize_tail_numbers: the N prefix is restored for tails like Allegiant's "
     "323NV, and only empty values become NaN. Same planned-vs-flown limitation as Tail_Number."),
    ("flight_num", "BTS Flight_Number_Reporting_Airline", KNOWN, "Scheduled flight number."),
    ("origin", "BTS Origin", KNOWN, "Scheduled origin."),
    ("dest", "BTS Dest", KNOWN, "Scheduled destination."),
    ("distance", "BTS Distance", KNOWN, "Route distance."),
    ("crs_elapsed_min", "BTS CRSElapsedTime", KNOWN, "Scheduled block minutes."),
    ("sched_dep_utc", "FlightDate + CRSDepTime, origin tz", KNOWN,
     "Scheduled departure in UTC. T is defined from it (T = sched_dep_utc - h)."),
    ("sched_arr_utc", "sched_dep_utc + CRSElapsedTime", KNOWN, "Scheduled arrival in UTC."),
    ("actual_dep_utc", "sched_dep_utc + DepDelay", OUTCOME,
     "This flight's actual departure. For other flights it is the event time that gates "
     "observed-by-T features."),
    ("actual_arr_utc", "sched_arr_utc + ArrDelay", OUTCOME,
     "This flight's actual arrival (NaT if diverted). For other flights it is an event time."),
    ("dep_delay_min", "BTS DepDelay", OUTCOME, _OWN),
    ("arr_delay_min", "BTS ArrDelay", OUTCOME, "This flight's arrival delay. " + _OTHERS),
    ("diverted", "BTS Diverted", OUTCOME, _UNDATED + " Builders must not read it for any flight."),
    ("late", "dep_delay_min >= 15", OUTCOME, "The label."),
])

# The raw schedule (flightdelay.clean.clean_bts_with_schedule, data/interim/schedule.parquet):
# every scheduled leg, cancelled and diverted ones included. G3 and G5 read it for other flights.
_SAME = {r.column: r for r in CLEANED}
SCHEDULE: list[AuditRow] = as_rows([
    *[_SAME[c] for c in ["flight_id", "fl_date", "carrier", "tail", "flight_num", "origin",
                                "dest", "sched_dep_utc", "sched_arr_utc"]],
    ("actual_dep_utc", "sched_dep_utc + DepDelay", OUTCOME,
     "Actual departure whenever BTS records one, also for a flight cancelled after pushback. "
     "An event time: other flights' values enter features only when it is <= T."),
    ("actual_arr_utc", "sched_arr_utc + ArrDelay (or DivArrDelay)", OUTCOME,
     "Actual arrival, also for a diverted leg that reached its scheduled destination. NaT "
     "otherwise. An event time: used only when it is <= T."),
    ("cancelled", "BTS Cancelled", OUTCOME,
     _UNDATED + " Kept so every scheduled leg is visible. Builders must not read it."),
    ("diverted", "BTS Diverted", OUTCOME, _UNDATED + " Builders must not read it for any flight."),
])

# The cleaned weather table (flightdelay.data.weather.clean_asos).
_METAR = "Reported in a METAR. Observed-by-T only when obs_utc <= T (and <= 3 h old)."
WEATHER: list[AuditRow] = as_rows(
    [("iata", "IEM station -> airport", STATIC, "Station-to-airport mapping, reference data."),
     ("obs_utc", "IEM ASOS valid time", OBSERVED, "Observation time: the as-of time of every weather value.")]
    + [(c, "IEM ASOS", OBSERVED, _METAR)
       for c in ["temp_f", "wind_kt", "gust_kt", "vis_mi", "ceiling_ft", "precip_in",
                 "wx_ts", "wx_snow", "wx_fog", "wx_rain"]]
)

AIRPORTS: list[AuditRow] = as_rows([
    (c, "OurAirports + timezonefinder", STATIC, why) for c, why in [
        ("iata", "Airport code, reference data."),
        ("lat", "Airport location, reference data."),
        ("lon", "Airport location, reference data."),
        ("tz", "IANA time zone used to convert local schedule times to UTC."),
    ]
])

STATIC_SECTIONS: dict[str, list[AuditRow]] = {
    "BTS raw (read)": BTS_READ,
    "BTS raw (diversion, schedule only)": BTS_DIVERSION,
    "BTS raw (not read)": BTS_NOT_READ,
    "Cleaned flights": CLEANED,
    "Raw schedule": SCHEDULE,
    "Weather (clean_asos)": WEATHER,
    "Airports reference": AIRPORTS,
}

GROUP_SECTIONS = {"G1": "G1 Schedule", "G2": "G2 History", "G3": "G3 Congestion",
                  "G4": "G4 Weather", "G5": "G5 Rotation"}
GROUP_MODULES = {"G1": "flightdelay.features.schedule", "G2": "flightdelay.features.history",
                 "G3": "flightdelay.features.congestion", "G4": "flightdelay.features.weather",
                 "G5": "flightdelay.features.rotation"}


def group_rows(group: str) -> list[AuditRow]:
    """``GX_AUDIT_ROWS`` from the group's builder module. Empty if not written yet."""
    name = GROUP_MODULES[group]
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:  # a real import error inside the module must not be hidden
            raise
        return []
    rows = as_rows(getattr(module, f"{group}_AUDIT_ROWS", []))
    prefix = group.lower() + "_"
    bad = [r.column for r in rows if not r.column.startswith(prefix)]
    if bad:
        raise ValueError(f"{group}_AUDIT_ROWS columns must start with {prefix!r}: {bad}")
    return rows


def sections() -> dict[str, list[AuditRow]]:
    """Every section in table order. Group sections are read fresh from their modules."""
    out = dict(STATIC_SECTIONS)
    for group, title in GROUP_SECTIONS.items():
        out[title] = group_rows(group)
    return out


def column_audit() -> list[AuditRow]:
    """All audit rows: every input column and every feature registered so far."""
    return [r for rows in sections().values() for r in rows]


def audit_frame() -> pd.DataFrame:
    cols = ["section", "column", "source", "audit_type", "justification"]
    records = [(title, *astuple(r)) for title, rows in sections().items() for r in rows]
    return pd.DataFrame(records, columns=cols)


def _feature_audit() -> pd.DataFrame:
    df = audit_frame()
    return df.loc[df["section"].isin(GROUP_SECTIONS.values())]


def unaudited(feature_cols: Iterable[str]) -> list[str]:
    """Features nobody has classified. The dataset build refuses these."""
    known = set(_feature_audit()["column"])
    return [c for c in feature_cols if c not in known]


def outcome_like(feature_cols: Iterable[str]) -> list[str]:
    """Features classified as outcome-like. The dataset build refuses these too."""
    df = _feature_audit()
    bad = set(df.loc[df["audit_type"] == OUTCOME, "column"])
    return [c for c in feature_cols if c in bad]


def _md_cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def to_markdown() -> str:
    lines = [
        "# Column audit",
        "",
        "Generated by `python -m flightdelay.audit`. Do not edit by hand: change "
        "`src/flightdelay/audit.py` or a group's `GX_AUDIT_ROWS`.",
        "",
        "Types: **known-in-advance** (published schedule/calendar), **observed-by-T** (an event "
        "that actually happened at or before T; carries an `asof__` stamp), **static** "
        "(reference data or statistics fitted on development data only and frozen for test), "
        "**outcome-like** (this flight's outcome or anything undated; never a feature).",
    ]
    for title, rows in sections().items():
        lines += ["", f"## {title}", ""]
        if not rows:
            group = next(g for g, t in GROUP_SECTIONS.items() if t == title)
            module = GROUP_MODULES[group].replace(".", "/")
            lines.append(f"_To be filled by the {group} owner: add `{group}_AUDIT_ROWS` to "
                         f"`src/{module}.py`._")
            continue
        lines += ["| column | type | justification | source |", "|---|---|---|---|"]
        lines += [f"| `{r.column}` | {r.audit_type} | {_md_cell(r.justification)} | {_md_cell(r.source)} |"
                  for r in rows]
    return "\n".join(lines) + "\n"


def write_audit_table(stem: str | Path = DEFAULT_OUT) -> tuple[Path, Path]:
    """Write ``<stem>.csv`` and ``<stem>.md``. Returns both paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = stem.with_suffix(".csv"), stem.with_suffix(".md")
    audit_frame().to_csv(csv_path, index=False)
    md_path.write_text(to_markdown(), encoding="utf-8")
    return csv_path, md_path


if __name__ == "__main__":
    for path in write_audit_table():
        print(f"wrote {path.relative_to(REPO_ROOT)}")
