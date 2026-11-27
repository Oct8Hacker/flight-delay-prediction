"""Download and record the source data for the flight-delay project."""

import argparse
import logging
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from flightdelay.config import DEFAULT_CONFIG, Config, load_config
from flightdelay.data.airports import load_airports
from flightdelay.data.bts import download_bts
from flightdelay.data.downloads import record_csv
from flightdelay.data.weather import asos_url, clean_asos, download_asos


def _download_weather(cfg: Config, stations: list[str]) -> None:
    raw = cfg.paths["raw"]
    manifest = raw.parent / "MANIFEST.md"
    start = cfg.window_start.date()
    end = cfg.window_end.date() + timedelta(days=1)
    observations = []
    for station in stations:
        logging.info("Preparing IEM weather for %s", station)
        path = download_asos(station, start, end, raw / "weather")
        record_csv(manifest, path, asos_url(station, start, end))
        weather = clean_asos(pd.read_csv(path))
        observations.append(
            weather.loc[
                weather["iata"].eq(station)
                & weather["obs_utc"].between(cfg.window_start, cfg.window_end)
            ]
        )
    combined = pd.concat(observations, ignore_index=True)
    output = cfg.paths["interim"] / "weather.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging) / output.name
        combined.to_parquet(temp, index=False)
        temp.replace(output)
    logging.info("Saved %d weather observations to %s", len(combined), output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Config YAML path")
    parser.add_argument("--source", choices=["bts", "airports", "weather"], default="bts")
    parser.add_argument(
        "--airports-file",
        type=Path,
        default=DEFAULT_CONFIG.with_name("airports_top30.txt"),
        help="One IATA code per line for --source weather",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.source == "airports":
        airports = load_airports(cfg)
        logging.info("US airport records available: %d", len(airports))
    elif args.source == "weather":
        if not args.airports_file.is_file():
            parser.error(f"Airport list missing: {args.airports_file}. Run Task 3 first.")
        stations = list(dict.fromkeys(args.airports_file.read_text(encoding="utf-8-sig").upper().split()))
        if not stations:
            parser.error(f"Airport list is empty: {args.airports_file}")
        _download_weather(cfg, stations)
    else:
        archives = download_bts(cfg)
        logging.info("BTS archives available: %d", len(archives))


if __name__ == "__main__":
    main()
