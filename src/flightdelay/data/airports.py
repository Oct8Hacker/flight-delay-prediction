"""Map BTS airport codes to the time zones used by local flight schedules."""

import pandas as pd
from timezonefinder import TimezoneFinder

from flightdelay.config import Config
from flightdelay.data.downloads import download_csv, record_csv


_AIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
_AIRPORT_COLUMNS = {
    "iata_code": "iata",
    "latitude_deg": "lat",
    "longitude_deg": "lon",
}


def load_airports(cfg: Config) -> pd.DataFrame:
    """Load the cached OurAirports reference, fetching it on the first run."""
    path = cfg.paths["raw"] / "airports.csv"
    columns = {"iso_country", *_AIRPORT_COLUMNS}
    download_csv(_AIRPORTS_URL, path, columns)
    raw = pd.read_csv(path, usecols=columns)
    airports = raw.loc[raw["iso_country"].eq("US"), list(_AIRPORT_COLUMNS)].rename(
        columns=_AIRPORT_COLUMNS
    )
    airports = airports.dropna(subset=["iata", "lat", "lon"]).reset_index(drop=True)
    finder = TimezoneFinder()
    airports["tz"] = [
        finder.timezone_at(lng=lon, lat=lat)
        for lat, lon in zip(airports["lat"], airports["lon"], strict=True)
    ]
    record_csv(cfg.paths["raw"].parent / "MANIFEST.md", path, _AIRPORTS_URL)
    return airports
