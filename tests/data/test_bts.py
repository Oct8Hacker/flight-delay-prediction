from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import pandas as pd
import pytest
import requests

from flightdelay.config import load_config


EXPECTED_URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_1.zip"
)


@pytest.fixture
def bts_zip(tmp_path):
    path = tmp_path / "monthly.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("readme.html", "BTS documentation")
        archive.writestr(
            "flights.csv",
            "Origin,FlightDate,Reporting_Airline,Tail_Number,"
            "Flight_Number_Reporting_Airline,Dest,CRSDepTime,DepTime,DepDelay,"
            "CRSArrTime,ArrDelay,CRSElapsedTime,Cancelled,Diverted,Distance,Unused,Year,Month,DivReachedDest,DivArrDelay\n"
            "JFK,2024-01-01,AA,N123AA,42,LAX,0030,0045,15.00,0350,12.00,"
            "380.00,0.00,0.00,2475.00,ignore,2024,1,,\n"
            "LAX,2024-01-01,AA,,43,JFK,2400,,,0800,,300.00,1.00,0.00,2475.00,ignore,2024,1,,\n",
        )
    return path


def test_bts_url_format():
    from flightdelay.data.bts import bts_url

    assert bts_url(2024, 1) == EXPECTED_URL


def test_read_bts_month(bts_zip):
    from flightdelay.data.bts import BTS_COLUMNS, read_bts_month

    flights = read_bts_month(bts_zip)

    assert list(flights.columns) == list(BTS_COLUMNS)
    assert "Unused" not in flights.columns
    assert flights["CRSDepTime"].tolist() == ["0030", "2400"]
    assert flights.loc[0, "DepDelay"] == 15
    assert pd.isna(flights.loc[1, "DepDelay"])
    assert flights["Cancelled"].tolist() == [0, 1]


def test_schedule_reader_rejects_cache_without_diversion_details(tmp_path, bts_zip):
    from flightdelay.data.bts import read_bts_month

    prior = tmp_path / "old.zip"
    with ZipFile(bts_zip) as archive:
        missing = archive.read("flights.csv").replace(b"DivArrDelay", b"WrongDivArrDelay", 1)
    with ZipFile(prior, "w") as archive:
        archive.writestr("flights.csv", missing)

    with pytest.raises(ValueError, match="DivArrDelay"):
        read_bts_month(prior, include_diversion_details=True)


@pytest.fixture
def single_month(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "MANIFEST.md").write_text(
        "| file | url | sha256 | downloaded_at_utc |\n|---|---|---|---|\n",
        encoding="utf-8",
    )
    return replace(
        load_config(),
        window_start=pd.Timestamp("2024-01-01", tz="UTC"),
        window_end=pd.Timestamp("2024-01-31", tz="UTC"),
        paths={"raw": data / "raw"},
    )


def test_download_records_archive_and_skips_on_rerun(single_month, bts_zip, monkeypatch):
    from flightdelay.data import downloads
    from flightdelay.data.bts import download_bts

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2025, 2, 3, 4, 5, 6, tzinfo=tz)

    monkeypatch.setattr(downloads, "datetime", FrozenClock)
    payload = bts_zip.read_bytes()

    def get(self, url, *, stream, timeout):
        assert url == EXPECTED_URL
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(payload)
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    path, = download_bts(single_month)

    assert path.name == EXPECTED_URL.rsplit("/", 1)[-1]
    assert path.read_bytes() == payload
    manifest = path.parent.parent / "MANIFEST.md"
    record = manifest.read_text(encoding="utf-8")
    checksum = sha256(payload).hexdigest()
    captured_at, = [
        pd.Timestamp(row.split("|")[4].strip())
        for row in record.splitlines()
        if f"| {path.name} | {EXPECTED_URL} | {checksum} |" in row
    ]
    assert captured_at == datetime(2025, 2, 3, 4, 5, 6, tzinfo=UTC)
    assert f"| {len(payload)} | 2 | download |" in record

    def unexpected_download(*args, **kwargs):
        pytest.fail("Cached archive should not be downloaded again")

    monkeypatch.setattr(requests.Session, "get", unexpected_download)
    assert download_bts(single_month) == [path]
    assert manifest.read_text(encoding="utf-8") == record


def test_download_rejects_non_zip_response(single_month, monkeypatch):
    from flightdelay.data.bts import download_bts

    def get(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(b"<html>Temporary source error</html>")
        return response

    monkeypatch.setattr(requests.Session, "get", get)

    with pytest.raises(BadZipFile):
        download_bts(single_month)

    assert list(single_month.paths["raw"].iterdir()) == []


def test_download_rejects_zip_with_corrupt_csv(single_month, bts_zip, monkeypatch):
    from flightdelay.data.bts import download_bts

    payload = bts_zip.read_bytes().replace(b"JFK,2024", b"ORD,2024", 1)

    def get(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(payload)
        return response

    monkeypatch.setattr(requests.Session, "get", get)

    with pytest.raises(BadZipFile, match="flights.csv"):
        download_bts(single_month)

    assert list(single_month.paths["raw"].iterdir()) == []


def test_download_repairs_corrupt_cached_archive(single_month, bts_zip, monkeypatch):
    from flightdelay.data.bts import download_bts

    payload = bts_zip.read_bytes()

    def get(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(payload)
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    path, = download_bts(single_month)
    path.write_bytes(b"truncated archive")

    assert download_bts(single_month) == [path]
    assert path.read_bytes() == payload
    manifest = path.parent.parent / "MANIFEST.md"
    assert manifest.read_text(encoding="utf-8").count(EXPECTED_URL) == 1


def test_download_repairs_incomplete_manifest_record(single_month, bts_zip, monkeypatch):
    from flightdelay.data.bts import download_bts

    raw = single_month.paths["raw"]
    raw.mkdir()
    path = raw / EXPECTED_URL.rsplit("/", 1)[-1]
    path.write_bytes(bts_zip.read_bytes())
    manifest = raw.parent / "MANIFEST.md"
    with manifest.open("a", encoding="utf-8") as output:
        output.write(f"| {path.name} | {EXPECTED_URL} |")

    def unexpected_download(*args, **kwargs):
        pytest.fail("A valid cached ZIP can repair the manifest")

    monkeypatch.setattr(requests.Session, "get", unexpected_download)

    assert download_bts(single_month) == [path]
    record = manifest.read_text(encoding="utf-8")
    assert record.count(EXPECTED_URL) == 1
    assert f"| {sha256(path.read_bytes()).hexdigest()} |" in record


def test_bts_preserves_manifest_row_added_during_transfer(single_month, bts_zip, monkeypatch):
    from flightdelay.data.bts import download_bts

    manifest = single_month.paths["raw"].parent / "MANIFEST.md"
    airport_row = (
        "| airports.csv | https://example.test/airports.csv | "
        f"{'a' * 64} | 2024-01-01T00:00:00+00:00 |"
    )

    def get(*args, **kwargs):
        with manifest.open("a", encoding="utf-8") as output:
            output.write(airport_row + "\n")
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(bts_zip.read_bytes())
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    download_bts(single_month)

    text = manifest.read_text(encoding="utf-8")
    assert airport_row in text
    assert EXPECTED_URL in text


def test_download_rejects_wrong_bts_month(single_month, bts_zip, monkeypatch):
    from flightdelay.data.bts import download_bts

    with ZipFile(bts_zip) as archive:
        first_rows, last_row, trailing = archive.read("flights.csv").rsplit(b"\n", 2)
        table = b"\n".join((first_rows, last_row.replace(b"ignore,2024,1", b"ignore,2024,2"), trailing))
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("flights.csv", table)

    def get(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(payload.getvalue())
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    with pytest.raises(ValueError, match="Year/Month"):
        download_bts(single_month)

    assert not list(single_month.paths["raw"].iterdir())


@pytest.mark.parametrize("column", ["Origin", "DivReachedDest", "DivArrDelay"])
def test_download_rejects_missing_bts_required_column(single_month, bts_zip, monkeypatch, column):
    from flightdelay.data.bts import download_bts

    with ZipFile(bts_zip) as archive:
        table = archive.read("flights.csv").replace(column.encode(), f"Wrong{column}".encode(), 1)
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("flights.csv", table)

    def get(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(payload.getvalue())
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    with pytest.raises(ValueError, match=column):
        download_bts(single_month)

    assert not list(single_month.paths["raw"].iterdir())


def test_download_preserves_committed_hash_when_source_changes(single_month, bts_zip, monkeypatch):
    from flightdelay.data.bts import download_bts

    raw = single_month.paths["raw"]
    manifest = raw.parent / "MANIFEST.md"
    filename = EXPECTED_URL.rsplit("/", 1)[-1]
    with manifest.open("a", encoding="utf-8") as out:
        out.write(f"| {filename} | {EXPECTED_URL} | {'a' * 64} | 2024-02-01T00:00:00+00:00 |\n")
    original = manifest.read_bytes()

    def get(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(bts_zip.read_bytes())
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_bts(single_month)

    assert manifest.read_bytes() == original
    assert not list(raw.iterdir())
