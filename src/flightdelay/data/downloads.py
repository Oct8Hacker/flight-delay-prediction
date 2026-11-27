"""Cache validated source files and record their download provenance."""

import csv
import logging
import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

if os.name == "nt":
    import msvcrt
else:
    import fcntl


_LOG = logging.getLogger(__name__)
_TIME_NOTE = (
    "Rows marked 'file_mtime' preserve the filesystem-derived timestamps from the original "
    "download run or an unrecorded cache. Rows marked 'download' use the UTC clock when the "
    "response finished downloading. Bytes describe the saved file. Rows count source CSV "
    "records, excluding the header."
)
_TABLE_HEADER = "| file | url | sha256 | downloaded_at_utc | bytes | rows | timestamp_source |"
_TABLE_DIVIDER = "|---|---|---|---|---|---|---|"
_MANIFEST_HEADER = ["# Data manifest", "", _TIME_NOTE, "", _TABLE_HEADER, _TABLE_DIVIDER]


@dataclass(frozen=True)
class DownloadRecord:
    url: str
    checksum: str
    downloaded_at: datetime | None
    size: int | None
    rows: int | None
    timestamp_source: str


def download_session() -> requests.Session:
    """Apply retries to transient HTTP status codes on idempotent requests."""
    retry = Retry(
        total=4,
        backoff_factor=0.5,
        status_forcelist=[429, *range(500, 600)],
        allowed_methods={"GET"},
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    session = requests.Session()
    for scheme in ("https://", "http://"):
        session.mount(scheme, HTTPAdapter(max_retries=retry))
    return session


def _count_csv_rows(path: Path, required_columns: set[str]) -> int:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, [])
        missing = required_columns.difference(header)
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
        count = 0
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"CSV row {reader.line_num} does not match the header width")
            count += 1
        return count


def download_csv(
    url: str, path: Path, required_columns: set[str], *, manifest: Path | None = None
) -> Path:
    """Cache a CSV and check its required fields before publishing."""
    return cache_source(url, path, lambda staged: _count_csv_rows(staged, required_columns), manifest)


def cache_source(
    url: str, path: Path, validate: Callable[[Path], int], manifest: Path | None
) -> Path:
    """Verify a cached file or download it without replacing a recorded checksum."""
    recorded = _read_record(manifest, path) if manifest is not None else None
    if path.is_file():
        with path.open("rb") as saved:
            checksum = file_digest(saved, "sha256").hexdigest()
        if recorded and checksum != recorded.checksum:
            _LOG.warning("Cached SHA-256 mismatch for %s; retrieving recorded version", path.name)
        else:
            if (
                recorded and recorded.url == url and recorded.size == path.stat().st_size
                and recorded.rows is not None and recorded.downloaded_at is not None
            ):
                _LOG.info("Using cached %s", path.name)
                return path
            try:
                rows = validate(path)
            except (BadZipFile, ValueError, csv.Error) as error:
                if recorded:
                    raise
                _LOG.warning("Invalid cached file %s: %s", path.name, error)
            else:
                if manifest is not None:
                    timestamp = (
                        recorded.downloaded_at if recorded and recorded.downloaded_at
                        else datetime.fromtimestamp(path.stat().st_mtime, UTC)
                    )
                    time_source = (
                        recorded.timestamp_source if recorded and recorded.downloaded_at else "file_mtime"
                    )
                    metadata = DownloadRecord(
                        url, checksum, timestamp, path.stat().st_size, rows, time_source
                    )
                    _write_record(manifest, path, metadata)
                _LOG.info("Using cached %s", path.name)
                return path

    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    _LOG.info("Downloading %s", path.name)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            with download_session() as session, session.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    temp.write(chunk)
                    digest.update(chunk)
                downloaded_at = datetime.now(UTC)
            checksum = digest.hexdigest()
            if recorded and checksum != recorded.checksum:
                raise ValueError(
                    f"SHA-256 mismatch for {path.name}: expected {recorded.checksum}, received {checksum}. "
                    "The recorded source was preserved."
                )
            temp.close()
            rows = validate(temp_path)
            metadata = DownloadRecord(url, checksum, downloaded_at, temp_path.stat().st_size, rows, "download")
            if manifest is None:
                temp_path.replace(path)
            else:
                _write_record(manifest, path, metadata, staged=temp_path)
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)
    return path


@contextmanager
def _manifest_lock(manifest: Path):
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lock_path = manifest.with_name(f".{manifest.name}.lock")
    with lock_path.open("a+b") as lock:
        # The operating system releases this lock even if the process stops.
        if os.name == "nt":
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _manifest_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else _MANIFEST_HEADER.copy()


def _parse_record(line: str) -> DownloadRecord | None:
    fields = [value.strip() for value in line.strip("|").split("|")]
    if len(fields) < 4 or not re.fullmatch(r"[0-9a-f]{64}", fields[2]):
        return None
    _, url, checksum, timestamp = fields[:4]
    try:
        parsed = datetime.fromisoformat(timestamp)
        downloaded_at = parsed if parsed.utcoffset() == UTC.utcoffset(None) else None
    except ValueError:
        downloaded_at = None
    size, rows = (int(value) if value.isdecimal() else None for value in (fields + ["", ""])[4:6])
    time_source = fields[6] if len(fields) > 6 and fields[6] else "file_mtime"
    return DownloadRecord(url, checksum, downloaded_at, size, rows, time_source)


def _find_record(lines: list[str], path: Path) -> DownloadRecord | None:
    prefix = f"| {path.name} |"
    records = [
        record
        for line in lines
        if line.startswith(prefix) and (record := _parse_record(line)) is not None
    ]
    if len({record.checksum for record in records}) > 1:
        raise ValueError(f"Conflicting manifest SHA-256 values for {path.name}")
    return records[0] if records else None


def _read_record(manifest: Path, path: Path) -> DownloadRecord | None:
    with _manifest_lock(manifest):
        return _find_record(_manifest_lines(manifest), path)


def _table_row(name: str, metadata: DownloadRecord) -> str:
    timestamp = metadata.downloaded_at.isoformat() if metadata.downloaded_at else ""
    size = "" if metadata.size is None else str(metadata.size)
    rows = "" if metadata.rows is None else str(metadata.rows)
    return (
        f"| {name} | {metadata.url} | {metadata.checksum} | "
        f"{timestamp} | {size} | {rows} | {metadata.timestamp_source} |"
    )


def _migrate_table(lines: list[str]) -> list[str]:
    migrated = []
    for line in lines:
        if line == "| file | url | sha256 | downloaded_at_utc |":
            if _TIME_NOTE not in lines:
                migrated.extend([_TIME_NOTE, ""])
            migrated.append(_TABLE_HEADER)
        elif line == "|---|---|---|---|":
            migrated.append(_TABLE_DIVIDER)
        elif line.startswith("|") and len(line.strip("|").split("|")) == 4 and (record := _parse_record(line)):
            migrated.append(_table_row(line.split("|")[1].strip(), record))
        else:
            migrated.append(line)
    if _TABLE_HEADER not in migrated:
        return [*_MANIFEST_HEADER, *migrated]
    return migrated


def _write_record(
    manifest: Path, path: Path, metadata: DownloadRecord, *, staged: Path | None = None
) -> None:
    """Update only this row and serialize publication with competing downloaders."""
    prefix = f"| {path.name} |"
    with _manifest_lock(manifest):
        lines = _manifest_lines(manifest)
        current = _find_record(lines, path)
        if current and current.checksum != metadata.checksum:
            raise ValueError(f"SHA-256 mismatch for {path.name} against the current manifest")
        row = _table_row(path.name, metadata)
        for index, line in enumerate(lines):
            if line.startswith(prefix):
                lines[index] = row
                lines = [line for offset, line in enumerate(lines) if offset == index or not line.startswith(prefix)]
                break
        else:
            lines.append(row)
        with NamedTemporaryFile(mode="w", dir=manifest.parent, encoding="utf-8", delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                temp.write("\n".join(_migrate_table(lines)) + "\n")
                temp.close()
                if staged is not None:
                    staged.replace(path)
                temp_path.replace(manifest)
            finally:
                temp.close()
                temp_path.unlink(missing_ok=True)
