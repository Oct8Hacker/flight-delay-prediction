"""Fetch the full BTS flight network and preserve the raw fields used in cleaning."""

import logging
import re
from datetime import UTC, datetime
from hashlib import file_digest, sha256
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
_MANIFEST_HEADER = (
    "# Data manifest\n\n"
    "| file | url | sha256 | downloaded_at_utc |\n"
    "|---|---|---|---|\n"
)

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


def _recorded_checksum(rows: list[str], url: str) -> str | None:
    if len(rows) != 1:
        return None
    fields = rows[0].strip("|").split("|")
    if len(fields) != 4:
        return None
    _, saved_url, checksum, timestamp = (value.strip() for value in fields)
    if saved_url != url or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        return None
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    return checksum if parsed.utcoffset() == UTC.utcoffset(None) else None


def _record_archive(
    manifest: Path, lines: list[str], path: Path, url: str, checksum: str
) -> None:
    downloaded_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    row = f"| {path.name} | {url} | {checksum} | {downloaded_at} |"
    prefix = f"| {path.name} |"
    lines = [line for line in lines if not line.startswith(prefix)]
    with NamedTemporaryFile(
        mode="w", dir=manifest.parent, encoding="utf-8", delete=False
    ) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write("\n".join([*lines, row]) + "\n")
            temp.close()
            temp_path.replace(manifest)
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)


def download_bts(cfg: Config) -> list[Path]:
    """Download the configured months in order and record each ZIP's provenance."""
    raw = cfg.paths["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    manifest = raw.parent / "MANIFEST.md"
    months = pd.period_range(
        cfg.window_start.date(), cfg.window_end.date(), freq="M"
    )
    paths = []
    for month in months:
        url = bts_url(month.year, month.month)
        path = raw / url.rsplit("/", 1)[-1]
        text = manifest.read_text(encoding="utf-8") if manifest.exists() else _MANIFEST_HEADER
        lines = text.splitlines()
        rows = [line for line in lines if line.startswith(f"| {path.name} |")]
        recorded_checksum = _recorded_checksum(rows, url)
        checksum = None
        if path.exists():
            with path.open("rb") as saved:
                checksum = file_digest(saved, "sha256").hexdigest()
            if checksum == recorded_checksum:
                _LOG.info("Using cached %s", path.name)
                paths.append(path)
                continue
            if recorded_checksum is None:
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
        _record_archive(manifest, lines, path, url, checksum)
        paths.append(path)

    return paths
