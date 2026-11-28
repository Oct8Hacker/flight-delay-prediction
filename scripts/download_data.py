"""Download and record the source data for the flight-delay project."""

import argparse
import logging

from flightdelay.config import DEFAULT_CONFIG, load_config
from flightdelay.data.bts import download_bts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Config YAML path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    archives = download_bts(load_config(args.config))
    logging.info("BTS archives available: %d", len(archives))


if __name__ == "__main__":
    main()
