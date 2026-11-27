"""Project configuration.

Every protocol constant (label threshold, split dates, checkpoints, seeds) lives in
``configs/default.yaml`` and is loaded once into a frozen :class:`Config`.

Why this matters for leak safety: if split dates were hard-coded in several modules, one
copy could drift and quietly let test-period rows into training. One frozen object, shared
by every stage, makes the hold-out protocol a single, auditable fact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _utc(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


@dataclass(frozen=True)
class Config:
    late_threshold_min: int
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    dev_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    val_months: tuple[str, ...]
    fold_gap_days: int
    seeds: tuple[int, ...]
    checkpoint_hours: tuple[float, ...]
    time_curve_hours: tuple[float, ...]
    n_top_airports: int
    n_trials: int
    tune_sample_frac: float
    sample_only_models: tuple[str, ...]
    sample_only_rows: int
    congestion_window_h: float
    weather_max_age_h: float
    history_window_days: int
    history_prior_m: float
    rotation_max_gap_h: float
    paths: dict[str, Path] = field(default_factory=dict)


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """Load the YAML config into a frozen :class:`Config` (dates as tz-aware UTC timestamps)."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Config(
        late_threshold_min=int(raw["late_threshold_min"]),
        window_start=_utc(raw["window_start"]),
        window_end=_utc(raw["window_end"]),
        dev_end=_utc(raw["dev_end"]),
        test_start=_utc(raw["test_start"]),
        test_end=_utc(raw["test_end"]),
        val_months=tuple(raw["val_months"]),
        fold_gap_days=int(raw["fold_gap_days"]),
        seeds=tuple(int(s) for s in raw["seeds"]),
        checkpoint_hours=tuple(raw["checkpoint_hours"]),
        time_curve_hours=tuple(raw["time_curve_hours"]),
        n_top_airports=int(raw["n_top_airports"]),
        n_trials=int(raw["n_trials"]),
        tune_sample_frac=float(raw["tune_sample_frac"]),
        sample_only_models=tuple(raw["sample_only_models"]),
        sample_only_rows=int(raw["sample_only_rows"]),
        congestion_window_h=float(raw["congestion_window_h"]),
        weather_max_age_h=float(raw["weather_max_age_h"]),
        history_window_days=int(raw["history_window_days"]),
        history_prior_m=float(raw["history_prior_m"]),
        rotation_max_gap_h=float(raw["rotation_max_gap_h"]),
        paths={k: REPO_ROOT / v for k, v in raw["paths"].items()},
    )
