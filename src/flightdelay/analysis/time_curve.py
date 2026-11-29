"""Compare lead times with the same development flights, folds, seeds, and settings."""
from __future__ import annotations

import pandas as pd

from flightdelay.analysis.validation import (
    analysis_columns,
    evaluate_models,
    load_development,
    validation_splits,
)
from flightdelay.config import Config

OUTCOMES = ["sched_dep_utc", "late", "dep_delay_min"]


def time_curve(cfg: Config, settings: dict[str, dict], *, reference_checkpoint: float) -> pd.DataFrame:
    """Refit on the as-of features at each horizon with one set of model settings."""
    reference = None
    runs = []
    for checkpoint in cfg.time_curve_hours:
        frame = load_development(cfg, checkpoint)
        columns = [c for group in analysis_columns(frame, checkpoint).values() for c in group]
        if reference is None:
            reference = frame[OUTCOMES].copy()
            reference_columns = columns
            expected_columns = set(reference_columns)
            splits = validation_splits(frame, cfg)
        else:
            positions = frame.index.get_indexer(reference.index)
            if len(frame) != len(reference) or (positions < 0).any():
                raise ValueError(f"Expected the same development flights at T-{checkpoint:g}h")
            frame = frame.iloc[positions]
            if not frame[OUTCOMES].equals(reference):
                raise ValueError(f"Development labels or schedule differ at T-{checkpoint:g}h")
            if set(columns) != expected_columns:
                raise ValueError(f"Expected the same predictor columns at T-{checkpoint:g}h")
        scores = evaluate_models(frame, splits, cfg, settings, reference_columns, checkpoint=checkpoint)
        runs.append(scores.assign(settings_checkpoint=reference_checkpoint))
        del frame  # Keep at most one full checkpoint table in memory.
    return pd.concat(runs, ignore_index=True)
