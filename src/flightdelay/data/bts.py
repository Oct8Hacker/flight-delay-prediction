"""Fetch the full BTS flight network and preserve the raw fields used in cleaning."""

from datetime import UTC, datetime
from hashlib import file_digest, sha256
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests

from flightdelay.config import Config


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


def bts_url(year: int, month: int) -> str:
    """Return the BTS Reporting Carrier archive URL for a calendar month."""
    return f"{_BASE_URL}/{_FILE_PREFIX}_{year}_{month}.zip"


def _flight_csv(archive: ZipFile) -> str:
    members = [
        name for name in archive.namelist() if name.lower().endswith(".csv")
    ]
    if len(members) != 1:
        raise BadZipFile(f"Expected one flight CSV in {archive.filename}, found {len(members)}")
    return members[0]


def read_bts_month(zip_path: str | Path) -> pd.DataFrame:
    """Read only the required flight columns from a BTS monthly ZIP."""
    with ZipFile(zip_path) as archive, archive.open(_flight_csv(archive)) as csv:
        flights = pd.read_csv(csv, usecols=BTS_COLUMNS, dtype=_BTS_DTYPES)
    return flights.loc[:, list(BTS_COLUMNS)]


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
            with ZipFile(temp_path) as archive:
                _flight_csv(archive)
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
    if not manifest.exists():
        manifest.write_text(
            "# Data manifest\n\n"
            "| file | url | sha256 | downloaded_at_utc |\n"
            "|---|---|---|---|\n",
            encoding="utf-8",
        )
    recorded = {
        line.split("|", 2)[1].strip()
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.startswith("|")
    }

    months = pd.period_range(
        cfg.window_start.date(), cfg.window_end.date(), freq="M"
    )
    paths = []
    for month in months:
        url = bts_url(month.year, month.month)
        path = raw / url.rsplit("/", 1)[-1]
        if not path.exists():
            _LOG.info("Downloading %s", path.name)
            checksum = _download_archive(url, path)
        elif path.name not in recorded:
            # A run can stop after saving the ZIP but before logging provenance.
            with ZipFile(path) as archive:
                _flight_csv(archive)
            with path.open("rb") as saved:
                checksum = file_digest(saved, "sha256").hexdigest()
        else:
            _LOG.info("Using cached %s", path.name)
            paths.append(path)
            continue

        downloaded_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
        with manifest.open("a", encoding="utf-8") as output:
            output.write(f"| {path.name} | {url} | {checksum} | {downloaded_at} |\n")
        paths.append(path)

    return paths
