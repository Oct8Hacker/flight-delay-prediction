"""Fetch the full BTS flight network and preserve the raw fields used in cleaning."""

from functools import partial
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd

from flightdelay.config import Config
from flightdelay.data.downloads import cache_source


_BASE_URL = "https://transtats.bts.gov/PREZIP"
_FILE_PREFIX = "On_Time_Reporting_Carrier_On_Time_Performance_1987_present"

# Keep local HHMM values, including 2400 and leading zeroes, for time-zone
# normalization in the cleaning stage. Cancelled flights may lack outcomes.
_BTS_DTYPES = {
    "FlightDate": "string",
    "Reporting_Airline": "string",
    "Tail_Number": "string",
    "Flight_Number_Reporting_Airline": "string",
    "Origin": "string",
    "Dest": "string",
    "CRSDepTime": "string",
    "DepTime": "string",
    "DepDelay": "float32",
    "CRSArrTime": "string",
    "ArrDelay": "float32",
    "CRSElapsedTime": "float32",
    "Cancelled": "Int8",
    "Diverted": "Int8",
    "Distance": "float32",
}
BTS_COLUMNS = tuple(_BTS_DTYPES)
_DIVERSION_DTYPES = {"DivReachedDest": "Int8", "DivArrDelay": "float32"}


def bts_url(year: int, month: int) -> str:
    """Return the BTS Reporting Carrier archive URL for a calendar month."""
    return f"{_BASE_URL}/{_FILE_PREFIX}_{year}_{month}.zip"


def _requested_months(cfg: Config) -> pd.PeriodIndex:
    return pd.period_range(cfg.window_start.date(), cfg.window_end.date(), freq="M")


def bts_month_urls(cfg: Config) -> list[str]:
    """List the configured BTS archives in chronological order."""
    return [bts_url(month.year, month.month) for month in _requested_months(cfg)]


def _flight_csv(archive: ZipFile) -> str:
    members = [
        name for name in archive.namelist() if name.lower().endswith(".csv")
    ]
    if len(members) != 1:
        raise BadZipFile(f"Expected one flight CSV in {archive.filename}, found {len(members)}")
    return members[0]


def read_bts_month(zip_path: str | Path, *, include_diversion_details: bool = False) -> pd.DataFrame:
    """Read required flight fields and, for the schedule, available diversion fields."""
    with ZipFile(zip_path) as archive:
        member = _flight_csv(archive)
        dtypes = _BTS_DTYPES
        if include_diversion_details:
            with archive.open(member) as csv:
                header = pd.read_csv(csv, nrows=0).columns
            dtypes = _BTS_DTYPES | {
                name: dtype for name, dtype in _DIVERSION_DTYPES.items() if name in header
            }
        with archive.open(member) as csv:
            flights = pd.read_csv(csv, usecols=list(dtypes), dtype=dtypes)
    return flights.loc[:, list(dtypes)]


def _validate_archive(path: Path, year: int, month: int) -> int:
    """Check the ZIP CRC, required fields, and year/month for every source row."""
    with ZipFile(path) as archive:
        member = _flight_csv(archive)
        with archive.open(member) as source:
            header = pd.read_csv(source, nrows=0)
        missing = set((*BTS_COLUMNS, "Year", "Month")).difference(header.columns)
        if missing:
            raise ValueError(f"Missing BTS fields: {', '.join(sorted(missing))}")
        with archive.open(member) as source:
            chunks = pd.read_csv(source, usecols=["Year", "Month"], chunksize=100_000)
            rows = 0
            for chunk in chunks:
                matches_period = chunk["Year"].eq(year) & chunk["Month"].eq(month)
                if not matches_period.fillna(False).all():
                    raise ValueError(f"BTS Year/Month does not match requested {year}-{month:02d}")
                rows += len(chunk)
            if not rows:
                raise ValueError(f"BTS archive has no rows for {year}-{month:02d}")
    return rows


def download_bts(cfg: Config) -> list[Path]:
    """Download the configured months in order and record each ZIP's provenance."""
    raw = cfg.paths["raw"]
    manifest = raw.parent / "MANIFEST.md"
    paths = []
    for month in _requested_months(cfg):
        url = bts_url(month.year, month.month)
        path = raw / url.rsplit("/", 1)[-1]
        validate = partial(_validate_archive, year=month.year, month=month.month)
        paths.append(cache_source(url, path, validate, manifest))
    return paths
