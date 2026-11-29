"""Read saved model outputs for the dashboard."""
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from flightdelay.predictions import FLIGHT_CONTEXT_COLUMNS, model_probability_columns

CATALOG_COLUMNS = ["flight_id", "sched_dep_utc", "origin"]


def prediction_files(directory: Path, checkpoints: Sequence[float], *,
                     holdout: bool) -> dict[float, Path]:
    if holdout:
        try:
            lock = json.loads((directory / "LOCK").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        if not isinstance(lock, dict) or lock.get("status") != "complete":
            return {}
    prefix = "test_predictions" if holdout else "predictions"
    files = {h: directory / f"{prefix}_T{h:g}h.parquet" for h in checkpoints}
    return {h: path for h, path in files.items() if path.is_file()}


def flight_catalog(path: Path) -> pd.DataFrame:
    """Read the narrow flight picker catalog without inspecting prediction columns."""
    columns = pq.ParquetFile(path).schema_arrow.names
    display = [c for c in ("g1_dest", "g1_carrier") if c in columns]
    return pd.read_parquet(path, columns=CATALOG_COLUMNS + display).sort_values("sched_dep_utc")


def flight_context(path: Path, flight_ids: Sequence[int]) -> pd.DataFrame:
    """Read display fields from one checkpoint's feature table for the requested flights."""
    available = pq.ParquetFile(path).schema_arrow.names
    columns = [column for column in FLIGHT_CONTEXT_COLUMNS if column in available]
    context = pd.read_parquet(path, columns=["flight_id", *columns],
                              filters=[("flight_id", "in", list(flight_ids))]).set_index("flight_id")
    if not context.index.is_unique:
        raise ValueError(f"Duplicate flight IDs in {path.name}.")
    return context


def flight_predictions(path: Path, flight_id) -> tuple[pd.Series, dict[str, float]]:
    """Retrieve a single flight and average its model probabilities across seeds."""
    match = pd.read_parquet(path, filters=[("flight_id", "==", flight_id)])
    if len(match) != 1:
        raise ValueError(f"Expected one saved prediction row for flight {flight_id}.")
    row = match.iloc[0]
    probabilities = {}
    for model, columns in model_probability_columns(row.index).items():
        values = row[columns].to_numpy(dtype=float)
        if np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all():
            probabilities[model] = float(values.mean())
    return row, probabilities
