"""Map BTS airport codes to the time zones used by local flight schedules."""

import pandas as pd
from timezonefinder import TimezoneFinder

from flightdelay.config import Config
from flightdelay.data.downloads import download_csv


_AIRPORTS_URL = (
    "https://raw.githubusercontent.com/davidmegginson/ourairports-data/"
    "a9426f7711df70678dfb745ceaa3d8891bf98328/airports.csv"
)
_US_COUNTRIES = {"US", "AS", "GU", "MP", "PR", "UM", "VI"}
_AIRPORT_COLUMNS = {
    "iata_code": "iata",
    "latitude_deg": "lat",
    "longitude_deg": "lon",
}


def load_airports(cfg: Config) -> pd.DataFrame:
    """Load the cached OurAirports reference, fetching it on the first run."""
    path = cfg.paths["raw"] / "airports.csv"
    columns = {"ident", "iso_country", *_AIRPORT_COLUMNS}
    download_csv(_AIRPORTS_URL, path, columns, manifest=path.parent.parent / "MANIFEST.md")
    raw = pd.read_csv(path, usecols=columns)
    domestic = raw.loc[raw["iso_country"].isin(_US_COUNTRIES)]
    # OurAirports retains the stable ident KPBI after the IATA change, while
    # BTS uses PBI throughout the 2023Ã¢â‚¬â€œ24 study window.
    if not domestic["iata_code"].eq("PBI").any():
        historical = domestic.loc[domestic["ident"].eq("KPBI")].assign(iata_code="PBI")
        domestic = pd.concat([domestic, historical], ignore_index=True)
    airports = domestic[list(_AIRPORT_COLUMNS)].rename(columns=_AIRPORT_COLUMNS)
    airports = airports.dropna(subset=["iata", "lat", "lon"]).reset_index(drop=True)
    finder = TimezoneFinder()
    airports["tz"] = [
        finder.timezone_at(lng=lon, lat=lat)
        for lat, lon in zip(airports["lat"], airports["lon"], strict=True)
    ]
    return airports
