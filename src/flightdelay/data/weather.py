"""Download archived METARs and preserve UTC observation times for as-of joins."""

import re
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from flightdelay.data.downloads import download_csv


_ASOS_ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
_NUMERIC_FIELDS = {
    "tmpf": "temp_f",
    "sknt": "wind_kt",
    "gust": "gust_kt",
    "vsby": "vis_mi",
}
_COVERAGE_FIELDS = [f"skyc{i}" for i in range(1, 5)]
_HEIGHT_FIELDS = [f"skyl{i}" for i in range(1, 5)]
_DATA_FIELDS = [*_NUMERIC_FIELDS, *_COVERAGE_FIELDS, *_HEIGHT_FIELDS, "p01i", "wxcodes"]


def _asos_url(station_iata: str, start: date, end: date) -> str:
    """Return the IEM URL for the UTC interval [start date, end date)."""
    station = station_iata.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{3}", station):
        raise ValueError(f"Invalid IATA station code: {station_iata!r}")
    if start >= end:
        raise ValueError("ASOS start date must be before the exclusive end date")
    params = {
        "station": station,
        "data": _DATA_FIELDS,
        "year1": start.year,
        "month1": start.month,
        "day1": start.day,
        "year2": end.year,
        "month2": end.month,
        "day2": end.day,
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "missing": "M",
        "trace": "T",
        "report_type": [3, 4],
    }
    return f"{_ASOS_ENDPOINT}?{urlencode(params, doseq=True)}"


def download_asos(
    station_iata: str, start: date, end: date, out_dir: str | Path,
    *, manifest: Path | None = None,
) -> Path:
    """Cache one station's CSV for an inclusive start and exclusive end date."""
    url = _asos_url(station_iata, start, end)
    station = station_iata.strip().upper()
    path = Path(out_dir) / f"asos_{station}_{start:%Y-%m-%d}_{end:%Y-%m-%d}.csv"
    return download_csv(url, path, {"station", "valid", *_DATA_FIELDS}, manifest=manifest)


def clean_asos(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize IEM columns to the contract used by the weather feature builder."""
    weather = pd.DataFrame(
        {
            "iata": raw["station"].astype("string").str.strip().str.upper(),
            "obs_utc": pd.to_datetime(
                raw["valid"], format="mixed", utc=True, errors="coerce"
            ).astype("datetime64[ns, UTC]"),
        }
    )
    for original, column in _NUMERIC_FIELDS.items():
        weather[column] = pd.to_numeric(raw[original], errors="coerce").astype("float32")

    coverage = raw[_COVERAGE_FIELDS].apply(
        lambda layer: layer.astype("string").str.strip().str.upper()
    )
    heights = raw[_HEIGHT_FIELDS].apply(pd.to_numeric, errors="coerce")
    ceiling_layers = coverage.isin(["BKN", "OVC", "VV"])
    ceiling_layers.columns = _HEIGHT_FIELDS
    # Use the no-ceiling sentinel only if the observation actually reports sky conditions.
    no_ceiling = coverage.isin(["CLR", "SKC", "NSC", "NCD", "FEW", "SCT"]).any(axis=1)
    no_ceiling &= ~ceiling_layers.any(axis=1)
    weather["ceiling_ft"] = (
        heights.where(ceiling_layers).min(axis=1).mask(no_ceiling, 99999).astype("float32")
    )
    # Trace is a measured amount below the reporting precision. Keep it distinct
    # from missing data by storing zero inches.
    precip = pd.to_numeric(raw["p01i"], errors="coerce")
    weather["precip_in"] = precip.mask(raw["p01i"].eq("T"), 0).astype("float32")
    codes = raw["wxcodes"].astype("string")
    for flag, pattern in {"ts": "TS", "snow": "SN|SG", "fog": "FG|BR", "rain": "RA|DZ"}.items():
        weather[f"wx_{flag}"] = codes.str.contains(pattern, na=False).astype("int8")

    return weather.dropna(subset=["iata", "obs_utc"]).reset_index(drop=True)
