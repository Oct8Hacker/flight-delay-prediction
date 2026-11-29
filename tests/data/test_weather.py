from dataclasses import replace
from datetime import date
from io import BytesIO
import sys
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest
import requests

from flightdelay.config import load_config
from tests.fixtures.synthetic import WEATHER_SCHEMA


@pytest.fixture
def asos_csv(tmp_path):
    path = tmp_path / "example.csv"
    path.write_text(
        "station,valid,tmpf,sknt,gust,vsby,skyc1,skyc2,skyc3,skyc4,"
        "skyl1,skyl2,skyl3,skyl4,p01i,wxcodes\n"
        "ATL,2024-06-30 23:53,80,7,M,6,FEW,BKN,OVC,M,2000,5000,9000,M,T,-TSRA BR\n"
        "ATL,2024-06-30 23:58,M,0,M,10,CLR,CLR,CLR,CLR,M,M,M,M,M,M\n"
        "ATL,2024-07-01 00:00,34,10,16,2,OVC,VV,M,M,3000,100,M,M,0.20,+SN FZFG\n",
        encoding="utf-8",
    )
    return path


def test_ceiling_parsing(asos_csv):
    from flightdelay.data.weather import clean_asos

    weather = clean_asos(pd.read_csv(asos_csv))

    assert weather["ceiling_ft"].tolist() == [5000, 99999, 100]


def test_wx_flags(asos_csv):
    from flightdelay.data.weather import clean_asos

    weather = clean_asos(pd.read_csv(asos_csv))

    assert weather[["wx_ts", "wx_snow", "wx_fog", "wx_rain"]].values.tolist() == [
        [1, 0, 1, 1],
        [0, 0, 0, 0],
        [0, 1, 1, 0],
    ]


def test_clean_asos_matches_weather_schema(asos_csv):
    from flightdelay.data.weather import clean_asos

    weather = clean_asos(pd.read_csv(asos_csv))

    assert {name: str(dtype) for name, dtype in weather.dtypes.items()} == WEATHER_SCHEMA
    assert list(weather.columns) == list(WEATHER_SCHEMA)
    assert weather.loc[0, "obs_utc"] == pd.Timestamp("2024-06-30 23:53", tz="UTC")
    assert weather.loc[0, "precip_in"] == 0
    assert pd.isna(weather.loc[1, "precip_in"])


def test_download_asos_requests_utc_and_caches_csv(tmp_path, asos_csv, monkeypatch):
    from flightdelay.data.weather import download_asos

    data = tmp_path / "asos"
    requested = []

    def fetch(self, url, *, stream, timeout):
        requested.append(url)
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(asos_csv.read_bytes())
        return response

    monkeypatch.setattr(requests.Session, "get", fetch)
    start, end = date(2024, 6, 30), date(2024, 7, 1)
    path = download_asos("ATL", start, end, data)

    assert download_asos("ATL", start, end, data) == path
    assert path.parent == data
    assert path.read_bytes() == asos_csv.read_bytes()
    url, = requested
    endpoint = urlsplit(url)
    query = parse_qs(endpoint.query)
    assert endpoint.netloc == "mesonet.agron.iastate.edu"
    assert endpoint.path == "/cgi-bin/request/asos.py"
    assert query["station"] == ["ATL"]
    assert query["tz"] == ["Etc/UTC"]
    assert query["format"] == ["onlycomma"]
    assert query["year1"] + query["month1"] + query["day1"] == ["2024", "6", "30"]
    assert query["year2"] + query["month2"] + query["day2"] == ["2024", "7", "1"]
    assert set(query["data"]) == {
        "tmpf", "sknt", "gust", "vsby", "p01i", "wxcodes",
        "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4",
    }


def test_weather_cli_builds_parquet_and_records_source(tmp_path, asos_csv, monkeypatch):
    from scripts import download_data

    raw, interim = tmp_path / "raw", tmp_path / "interim"
    cfg = replace(
        load_config(),
        window_start=pd.Timestamp("2024-06-30", tz="UTC"),
        window_end=pd.Timestamp("2024-06-30 23:59:59", tz="UTC"),
        paths={"raw": raw, "interim": interim},
    )
    stations = tmp_path / "airports_top30.txt"
    stations.write_text("ATL\n", encoding="utf-8")

    def fetch(self, url, *, stream, timeout):
        query = parse_qs(urlsplit(url).query)
        assert query["month2"] == ["7"]
        assert query["day2"] == ["1"]
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(asos_csv.read_bytes())
        return response

    monkeypatch.setattr(requests.Session, "get", fetch)
    monkeypatch.setattr(download_data, "load_config", lambda _: cfg)
    monkeypatch.setattr(
        sys, "argv", ["download_data.py", "--source", "weather", "--airports-file", str(stations)]
    )

    download_data.main()

    weather = pd.read_parquet(interim / "weather.parquet")
    assert len(weather) == 2
    assert weather["obs_utc"].dt.date.tolist() == [date(2024, 6, 30)] * 2
    manifest = (tmp_path / "MANIFEST.md").read_text(encoding="utf-8")
    assert "| asos_ATL_2024-06-30_2024-07-01.csv | https://" in manifest


def test_missing_height_for_reported_ceiling_stays_missing(asos_csv):
    from flightdelay.data.weather import clean_asos

    raw = pd.read_csv(asos_csv)
    raw.loc[0, ["skyl2", "skyl3"]] = "M"
    cleaned = clean_asos(raw)

    assert pd.isna(cleaned.loc[0, "ceiling_ft"])
    assert cleaned.loc[1, "ceiling_ft"] == 99999

@pytest.mark.parametrize(
    "coverage,heights,expected",
    [
        (["VV ", "M", "M", "M"], ["200", "M", "M", "M"], 200),
        (["M"] * 4, ["M"] * 4, None),
        (["M", " M ", "", None], ["M", "M", "M", "M"], None),
        (["M", " SCT ", None, None], ["M", "3000", "M", "M"], 99999),
        ([" ovC ", "FEW", "M", "M"], ["M", "1000", "M", "M"], None),
    ],
)
def test_ceiling_uses_reported_sky_conditions(asos_csv, coverage, heights, expected):
    from flightdelay.data.weather import clean_asos

    raw = pd.read_csv(asos_csv).iloc[[0]].copy()
    raw.loc[0, ["skyc1", "skyc2", "skyc3", "skyc4"]] = coverage
    raw.loc[0, ["skyl1", "skyl2", "skyl3", "skyl4"]] = heights

    ceiling = clean_asos(raw)["ceiling_ft"]
    if expected is None:
        assert pd.isna(ceiling.iloc[0])
    else:
        assert ceiling.iloc[0] == expected
    assert str(ceiling.dtype) == "float32"
