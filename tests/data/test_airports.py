from dataclasses import replace
from io import BytesIO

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

    def fetch(url, *, stream, timeout):
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(payload)
        return response

    monkeypatch.setattr(requests, "get", fetch)
    load_airports(cfg)
    path = raw / "airports.csv"
    path.write_bytes(payload.rsplit(b"\n", 2)[0] + b"\n")

    airports = load_airports(cfg)

    assert airports["iata"].tolist() == ["ATL", "PHX"]
    assert path.read_bytes() == payload
