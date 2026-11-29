"""Inputs and cross-validation shared by the development analyses."""
from __future__ import annotations

from dataclasses import replace

import pandas as pd

from flightdelay.config import Config
from flightdelay.evaluate import run_cv
from flightdelay.features.build import feature_groups, features_path
from flightdelay.split import Splits, make_splits, time_stratified_sample


def load_development(cfg: Config, checkpoint: float) -> pd.DataFrame:
    """Read only development rows from the checkpoint's processed feature table."""
    frame = pd.read_parquet(
        features_path(cfg, checkpoint),
        filters=[("sched_dep_utc", ">=", cfg.window_start), ("sched_dep_utc", "<=", cfg.dev_end)],
    )
    if frame.empty or frame["flight_id"].isna().any():
        raise ValueError(f"Expected development rows with flight IDs at T-{checkpoint:g}h")
    if not frame["flight_id"].is_unique:
        raise ValueError(f"Expected unique development flight IDs at T-{checkpoint:g}h")
    return frame.set_index("flight_id")


def analysis_columns(frame: pd.DataFrame, checkpoint: float) -> dict[str, list[str]]:
    groups = feature_groups(frame)
    missing = [group for group, columns in groups.items() if not columns]
    if missing:
        raise ValueError(f"Missing feature groups at T-{checkpoint:g}h: {', '.join(missing)}")
    return groups


def validation_splits(frame: pd.DataFrame, cfg: Config) -> Splits:
    splits = make_splits(frame, cfg)
    if not splits.folds or any(not len(train) or not len(valid) for train, valid in splits.folds):
        raise ValueError("Every configured validation month needs training and validation flights")
    return splits


def evaluate_models(
    frame: pd.DataFrame, splits: Splits, cfg: Config, settings: dict[str, dict],
    columns: list[str], *, checkpoint: float,
) -> pd.DataFrame:
    """Refit through the shared CV runner, using the benchmark's training cap."""
    runs = []
    for model, params in settings.items():
        if model not in cfg.sample_only_models or all(
            len(train) <= cfg.sample_only_rows for train, _ in splits.folds
        ):
            runs.append(run_cv(model, frame, splits, params, cfg.seeds, columns, checkpoint=checkpoint))
            continue

        for seed in cfg.seeds:
            folds = [
                (time_stratified_sample(train, frame, n=cfg.sample_only_rows, seed=seed), valid)
                for train, valid in splits.folds
            ]
            runs.append(run_cv(model, frame, replace(splits, folds=folds), params, [seed], columns,
                               checkpoint=checkpoint))
    return pd.concat(runs, ignore_index=True)
