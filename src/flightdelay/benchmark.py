"""Shared benchmark inputs. Parquet filters keep held-out outcomes outside development runs."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import pandas as pd

from flightdelay.config import REPO_ROOT, load_config
from flightdelay.models.registry import MODEL_NAMES

TUNED_DIR = REPO_ROOT / "configs" / "tuned"


def arguments(argv, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", type=int, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Run all registered models (default)")
    group.add_argument("--model", choices=MODEL_NAMES, action="append", help="Select a model; repeatable")
    args = parser.parse_args(argv)
    cfg = load_config()
    if args.checkpoint not in cfg.checkpoint_hours:
        parser.error(f"Configured checkpoint hours: {cfg.checkpoint_hours}")
    return cfg, args.checkpoint, list(dict.fromkeys(args.model or MODEL_NAMES))


def load_development(cfg, checkpoint, *, tune=False):
    from flightdelay.split import make_splits, time_stratified_sample

    path = cfg.paths["processed"] / f"features_T{checkpoint}h.parquet"
    frame = pd.read_parquet(path, filters=[("sched_dep_utc", ">=", cfg.window_start),
                                           ("sched_dep_utc", "<=", cfg.dev_end)]).reset_index(drop=True)
    if tune:
        idx = time_stratified_sample(np.arange(len(frame)), frame, frac=cfg.tune_sample_frac, seed=0)
        frame = frame.iloc[np.sort(idx)].reset_index(drop=True)
    splits = make_splits(frame, cfg)
    if len(splits.folds) != len(cfg.val_months) or any(
        len(train) == 0 or len(valid) == 0 for train, valid in splits.folds
    ):
        raise ValueError("Every configured validation month needs training and validation rows")
    cols = frame.filter(regex=r"^g[1-5]_").columns.tolist()
    if not cols:
        raise ValueError(f"No G1–G5 predictors in {path}")
    return frame, splits, cols


def training_folds(model, frame, splits, cfg, seed):
    from flightdelay.split import time_stratified_sample

    if model not in cfg.sample_only_models:
        return splits
    folds = []
    for train, valid in splits.folds:
        if len(train) > cfg.sample_only_rows:
            train = time_stratified_sample(train, frame, n=cfg.sample_only_rows, seed=seed)
        folds.append((train, valid))
    return SimpleNamespace(folds=folds)


def settings_path(model, checkpoint):
    return TUNED_DIR / f"{model}_T{checkpoint}h.json"


@contextmanager
def atomic_output(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
