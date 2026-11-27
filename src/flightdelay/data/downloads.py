"""Cache source CSVs and maintain the download provenance table."""

import csv
import os
import re
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

if os.name == "nt":
    import msvcrt
else:
    import fcntl


_MANIFEST_HEADER = (
    "# Data manifest\n\n"
    "| file | url | sha256 | downloaded_at_utc |\n"
    "|---|---|---|---|\n"
)


def _check_header(path: Path, required_columns: set[str]) -> None:
    with path.open(encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source), [])
    if not required_columns.issubset(header):
        raise ValueError(f"Unexpected CSV columns in {path.name}")


def download_csv(
    url: str, path: Path, required_columns: set[str], *, manifest: Path | None = None
) -> Path:
    """Save a CSV only after checking the provider returned the requested columns."""
    saved_checksum = recorded_checksum(manifest, path, url) if manifest is not None else None
    if path.exists():
        try:
            _check_header(path, required_columns)
        except (ValueError, csv.Error):
            pass
        else:
            if manifest is None:
                return path
            with path.open("rb") as source:
                checksum = file_digest(source, "sha256").hexdigest()
            if saved_checksum is None:
                record_download(manifest, path, url, checksum)
                return path
            if checksum == saved_checksum:
                return path
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    temp.write(chunk)
                    digest.update(chunk)
            temp.close()
            _check_header(temp_path, required_columns)
            temp_path.replace(path)
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)
    if manifest is not None:
        record_download(manifest, path, url, digest.hexdigest())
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
    return (path.read_text(encoding="utf-8") if path.exists() else _MANIFEST_HEADER).splitlines()


def recorded_checksum(manifest: Path, path: Path, url: str) -> str | None:
    with _manifest_lock(manifest):
        lines = _manifest_lines(manifest)
    rows = [line for line in lines if line.startswith(f"| {path.name} |")]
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


def record_download(manifest: Path, path: Path, url: str, checksum: str) -> None:
    """Replace a file's row while retaining provenance for other sources."""
    downloaded_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    row = f"| {path.name} | {url} | {checksum} | {downloaded_at} |"
    prefix = f"| {path.name} |"
    with _manifest_lock(manifest):
        lines = [line for line in _manifest_lines(manifest) if not line.startswith(prefix)]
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
