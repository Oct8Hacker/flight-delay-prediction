"""Cache source CSVs and maintain the download provenance table."""

import csv
import re
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests


_MANIFEST_HEADER = (
    "# Data manifest\n\n"
    "| file | url | sha256 | downloaded_at_utc |\n"
    "|---|---|---|---|\n"
)


def download_csv(url: str, path: Path, required_columns: set[str]) -> Path:
    """Save a CSV only after checking the provider returned the requested columns."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    temp.write(chunk)
            temp.close()
            with temp_path.open(encoding="utf-8-sig", newline="") as source:
                header = next(csv.reader(source), [])
            if not required_columns.issubset(header):
                raise ValueError(f"Unexpected CSV columns returned by {url}")
            temp_path.replace(path)
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)
    return path


def manifest_lines(path: Path) -> list[str]:
    return (path.read_text(encoding="utf-8") if path.exists() else _MANIFEST_HEADER).splitlines()


def recorded_checksum(lines: list[str], path: Path, url: str) -> str | None:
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


def record_download(
    manifest: Path, lines: list[str], path: Path, url: str, checksum: str
) -> None:
    """Replace a file's row while retaining provenance for other sources."""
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


def record_csv(manifest: Path, path: Path, url: str) -> None:
    """Record a source CSV and preserve the existing row on cached reruns."""
    lines = manifest_lines(manifest)
    with path.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
    if checksum != recorded_checksum(lines, path, url):
        record_download(manifest, lines, path, url, checksum)
