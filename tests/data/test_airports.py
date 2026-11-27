from dataclasses import replace

import requests

from flightdelay.config import load_config


def test_tz_lookup(tmp_path, monkeypatch):
    from flightdelay.data.airports import load_airports

    def fetch(*args, **kwargs):
        raise AssertionError("The cached airport CSV should be used")

    monkeypatch.setattr(requests, "get", fetch)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "airports.csv").write_text(
        "iso_country,iata_code,latitude_deg,longitude_deg\n"
        "US,ATL,33.6367,-84.4281\n"
        "US,PHX,33.4343,-112.0116\n"
        "US,HNL,21.3187,-157.9225\n"
        "US,,33.0,-84.0\n"
        "CA,YYZ,43.6772,-79.6306\n",
        encoding="utf-8",
    )
    airports = load_airports(replace(load_config(), paths={"raw": raw}))

    assert list(airports.columns) == ["iata", "lat", "lon", "tz"]
    assert dict(zip(airports["iata"], airports["tz"], strict=True)) == {
        "ATL": "America/New_York",
        "PHX": "America/Phoenix",
        "HNL": "Pacific/Honolulu",
    }
