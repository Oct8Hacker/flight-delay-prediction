"""Build the cleaned BTS flights dataset, raw schedule, and development airport list."""

import argparse
import logging
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from flightdelay.clean import clean_bts_with_schedule, development_airport_counts, rank_airports
from flightdelay.config import DEFAULT_CONFIG, Config, load_config
from flightdelay.data.airports import load_airports
from flightdelay.data.bts import bts_month_urls, read_bts_month


def _build_clean_dataset(cfg: Config, archives: list[Path], airports_file: Path) -> None:
    airports = load_airports(cfg)
    output = cfg.paths["interim"] / "flights.parquet"
    schedule_output = output.with_name("schedule.parquet")
    report_path = cfg.paths["reports"] / "tables" / "cleaning_report.csv"
    for path in (output, report_path, airports_file):
        path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    dev_counts = Counter()
    with (
        TemporaryDirectory(dir=output.parent) as staging,
        TemporaryDirectory(dir=airports_file.parent) as airport_staging,
        TemporaryDirectory(dir=report_path.parent) as report_staging,
    ):
        temp = Path(staging) / output.name
        schedule_temp = Path(staging) / schedule_output.name
        with ExitStack() as stack:
            writers = {}
            for archive in archives:
                logging.info("Cleaning %s", archive.name)
                raw = read_bts_month(archive, include_diversion_details=True)
                flights, schedule, report = clean_bts_with_schedule(raw, airports, cfg)
                for frame, destination in ((flights, temp), (schedule, schedule_temp)):
                    frame["flight_id"] += counts["input_rows"]
                    table = pa.Table.from_pandas(frame, preserve_index=False)
                    if destination not in writers:
                        writers[destination] = stack.enter_context(
                            pq.ParquetWriter(destination, table.schema)
                        )
                    writers[destination].write_table(table)
                counts.update(report)
                dev_counts.update(development_airport_counts(flights, cfg))

        stations = rank_airports(dev_counts, cfg.n_top_airports)
        staged_airports = Path(airport_staging) / airports_file.name
        staged_airports.write_text("".join(f"{iata}\n" for iata in stations), encoding="utf-8")
        staged_report = Path(report_staging) / report_path.name
        pd.DataFrame(counts.items(), columns=["rule", "count"]).to_csv(staged_report, index=False)
        temp.replace(output)
        schedule_temp.replace(schedule_output)
        staged_airports.replace(airports_file)
        staged_report.replace(report_path)

    logging.info("Saved %d cleaned flights to %s", counts["output_rows"], output)
    logging.info("Saved %d scheduled flights to %s", counts["schedule_output_rows"], schedule_output)
    logging.info("Saved %d development airports to %s", len(stations), airports_file)
    logging.info("Saved cleaning report to %s", report_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["clean"], default="clean")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Config YAML path")
    parser.add_argument(
        "--airports-file", type=Path,
        help="Where to write the development airport list (default: configs/airports_top<N>.txt)",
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
    airports_file = args.airports_file or DEFAULT_CONFIG.with_name(
        f"airports_top{cfg.n_top_airports}.txt"
    )
    _build_clean_dataset(cfg, archives, airports_file)


if __name__ == "__main__":
    main()
