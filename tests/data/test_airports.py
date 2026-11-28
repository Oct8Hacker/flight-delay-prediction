from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import pytest
import requests

from flightdelay.config import load_config


def test_tz_lookup(tmp_path, monkeypatch):
    from flightdelay.data.airports import load_airports

    def fetch(*args, **kwargs):
        raise AssertionError("The cached airport CSV should be used")

    monkeypatch.setattr(requests.Session, "get", fetch)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "airports.csv").write_text(
        "ident,iso_country,iata_code,latitude_deg,longitude_deg\n"
        "KATL,US,ATL,33.6367,-84.4281\n"
        "KPHX,US,PHX,33.4343,-112.0116\n"
        "PHNL,US,HNL,21.3187,-157.9225\n"
        "KPBI,US,DJT,26.6832,-80.0956\n"
        "TJSJ,PR,SJU,18.4394,-66.0021\n"
        "US-X,US,,33.0,-84.0\n"
        "CYYZ,CA,YYZ,43.6772,-79.6306\n",
        encoding="utf-8",
    )
    airports = load_airports(replace(load_config(), paths={"raw": raw}))

    assert list(airports.columns) == ["iata", "lat", "lon", "tz"]
    assert dict(zip(airports["iata"], airports["tz"], strict=True)) == {
        "ATL": "America/New_York",
        "PHX": "America/Phoenix",
        "HNL": "Pacific/Honolulu",
        "DJT": "America/New_York",
        "PBI": "America/New_York",
        "SJU": "America/Puerto_Rico",
    }


def test_airports_repairs_csv_changed_after_manifest_record(tmp_path, monkeypatch):
    from flightdelay.data.airports import load_airports

    raw = tmp_path / "raw"
    cfg = replace(load_config(), paths={"raw": raw})
    payload = (
        b"ident,iso_country,iata_code,latitude_deg,longitude_deg\n"
        b"KATL,US,ATL,33.6367,-84.4281\n"
        b"KPHX,US,PHX,33.4343,-112.0116\n"
    )

    def fetch(self, url, *, stream, timeout):
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(payload)
        return response

    monkeypatch.setattr(requests.Session, "get", fetch)
    load_airports(cfg)
    path = raw / "airports.csv"
    path.write_bytes(payload.rsplit(b"\n", 2)[0] + b"\n")

    airports = load_airports(cfg)

    assert airports["iata"].tolist() == ["ATL", "PHX"]
    assert path.read_bytes() == payload


def test_pinned_airport_url_uses_recorded_hash_after_url_migration(tmp_path, monkeypatch):
    from flightdelay.data.airports import load_airports

    raw = tmp_path / "raw"
    raw.mkdir()
    manifest = tmp_path / "MANIFEST.md"
    prior = b"ident,iso_country,iata_code,latitude_deg,longitude_deg\nKATL,US,ATL,33.6,-84.4\n"
    actual = prior.replace(b"33.6", b"33.7")
    timestamp = "2026-11-27T01:30:00+00:00"
    legacy_row = (
        f"| airports.csv | https://example.test/legacy | {sha256(prior).hexdigest()} | {timestamp} |\n"
    )
    manifest.write_text(legacy_row, encoding="utf-8")

    def fetch(self, url, *, stream, timeout):
        assert url == (
            "https://raw.githubusercontent.com/davidmegginson/ourairports-data/"
            "a9426f7711df70678dfb745ceaa3d8891bf98328/airports.csv"
        )
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(actual)
        return response

    monkeypatch.setattr(requests.Session, "get", fetch)
    cfg = replace(load_config(), paths={"raw": raw})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_airports(cfg)
    assert manifest.read_text(encoding="utf-8") == legacy_row
    assert not (raw / "airports.csv").exists()

    (raw / "airports.csv").write_bytes(prior)
    assert load_airports(cfg)["iata"].tolist() == ["ATL"]
    assert f"| {timestamp} | {len(prior)} | 1 | file_mtime |" in manifest.read_text(encoding="utf-8")
