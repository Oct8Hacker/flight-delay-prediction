"""Build the cleaned BTS flights dataset and the development airport list."""

import argparse
import logging
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from flightdelay.clean import clean_bts, top_airports
from flightdelay.config import DEFAULT_CONFIG, Config, load_config
from flightdelay.data.airports import load_airports
from flightdelay.data.bts import bts_month_urls, read_bts_month


def _build_clean_dataset(cfg: Config, archives: list[Path], airports_file: Path) -> None:
    airports = load_airports(cfg)
    output = cfg.paths["interim"] / "flights.parquet"
    report_path = cfg.paths["reports"] / "tables" / "cleaning_report.csv"
    for path in (output, report_path, airports_file):
        path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    with TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging) / output.name
        with ExitStack() as stack:
            writer = None
            for archive in archives:
                logging.info("Cleaning %s", archive.name)
                flights, report = clean_bts(read_bts_month(archive), airports, cfg)
                flights["flight_id"] += counts["output_rows"]
                counts.update(report)
                table = pa.Table.from_pandas(flights, preserve_index=False)
                if writer is None:
                    writer = stack.enter_context(pq.ParquetWriter(temp, table.schema))
                writer.write_table(table)

        dev_departures = pd.read_parquet(
            temp,
            columns=["origin", "sched_dep_utc"],
            filters=[
                ("sched_dep_utc", ">=", cfg.window_start),
                ("sched_dep_utc", "<=", cfg.dev_end),
            ],
        )
        stations = top_airports(dev_departures, cfg)
        temp.replace(output)

    airports_file.write_text("".join(f"{iata}\n" for iata in stations), encoding="utf-8")
    pd.DataFrame(counts.items(), columns=["rule", "count"]).to_csv(report_path, index=False)
    logging.info("Saved %d cleaned flights to %s", counts["output_rows"], output)
    logging.info("Saved %d development airports to %s", len(stations), airports_file)
    logging.info("Saved cleaning report to %s", report_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["clean"], default="clean")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Config YAML path")
    parser.add_argument(
        "--airports-file", type=Path, default=DEFAULT_CONFIG.with_name("airports_top30.txt"),
        help="Where to write the development airport list",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    archives = [cfg.paths["raw"] / url.rsplit("/", 1)[-1] for url in bts_month_urls(cfg)]
    if not archives:
        parser.error("The configured data window contains no BTS archive months.")
    missing = [path.name for path in archives if not path.is_file()]
    if missing:
        parser.error(f"Missing BTS archives: {', '.join(missing)}. Run scripts/download_data.py first.")
    _build_clean_dataset(cfg, archives, args.airports_file)


if __name__ == "__main__":
    main()
