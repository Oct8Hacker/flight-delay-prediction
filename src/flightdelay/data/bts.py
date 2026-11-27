"""Fetch the full BTS flight network and preserve the raw fields used in cleaning."""

import logging
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests

from flightdelay.config import Config
from flightdelay.data.downloads import record_download, recorded_checksum


_BASE_URL = "https://transtats.bts.gov/PREZIP"
_FILE_PREFIX = "On_Time_Reporting_Carrier_On_Time_Performance_1987_present"
_CHUNK_SIZE = 1024 * 1024
_LOG = logging.getLogger(__name__)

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


def bts_month_urls(cfg: Config) -> list[str]:
    """List the configured BTS archives in chronological order."""
    months = pd.period_range(cfg.window_start.date(), cfg.window_end.date(), freq="M")
    return [bts_url(month.year, month.month) for month in months]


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


def _validate_archive(path: Path) -> None:
    with ZipFile(path) as archive:
        _flight_csv(archive)
        damaged_member = archive.testzip()
        if damaged_member is not None:
            raise BadZipFile(f"Bad CRC for {damaged_member} in {path}")


def _download_archive(url: str, path: Path) -> str:
    """Stream an archive to a temporary file and publish only a complete ZIP."""
    digest = sha256()
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                    temp.write(chunk)
                    digest.update(chunk)
            temp.close()
            _validate_archive(temp_path)
            temp_path.replace(path)
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)
    return digest.hexdigest()


def download_bts(cfg: Config) -> list[Path]:
    """Download the configured months in order and record each ZIP's provenance."""
    raw = cfg.paths["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    manifest = raw.parent / "MANIFEST.md"
    paths = []
    for url in bts_month_urls(cfg):
        path = raw / url.rsplit("/", 1)[-1]
        saved_checksum = recorded_checksum(manifest, path, url)
        checksum = None
        if path.exists():
            with path.open("rb") as saved:
                checksum = file_digest(saved, "sha256").hexdigest()
            if checksum == saved_checksum:
                _LOG.info("Using cached %s", path.name)
                paths.append(path)
                continue
            if saved_checksum is None:
                # Recover provenance when a run saved the ZIP before the manifest.
                try:
                    _validate_archive(path)
                except BadZipFile:
                    checksum = None
            else:
                _LOG.warning("Checksum mismatch in %s", path.name)
                checksum = None
        if checksum is None:
            _LOG.info("Downloading %s", path.name)
            checksum = _download_archive(url, path)
        record_download(manifest, path, url, checksum)
        paths.append(path)

    return paths
