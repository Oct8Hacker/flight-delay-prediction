"""Time-only splits: development / gap day / test, and rolling-origin validation folds.

Why split by time (brief §4): in real use the model is trained on the past and applied to the
future. A random split would put flights from the same day (same storm, same congested
evening, same delayed aircraft) on both sides, so the model would be graded on days it has
effectively already seen and the scores would be inflated.

Layout (all boundaries from ``configs/default.yaml``, keyed on ``sched_dep_utc``):

    window_start ........ dev_end | gap day | test_start ........ test_end
    |<----------- development ------->|  2024-05-01  |<------- test (used once) ------->|

* **Gap day.** Rows scheduled on the gap day belong to neither side. Features of early test
  flights look back a few hours (congestion, previous leg); the gap keeps any training label
  from sitting right next to a test flight.
* **Rolling-origin folds.** Fold k validates on one calendar month (Jan-Apr 2024) and trains on
  every development row scheduled more than ``fold_gap_days`` before that month starts.
  Training never sees the future, exactly like the final refit on all development data.
* All indices are **positional** (for ``df.iloc`` / numpy), sorted and unique, so the frame's
  row order does not matter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from flightdelay.config import Config

TIME_COL = "sched_dep_utc"


@dataclass(frozen=True)
class Splits:
    """Positional row indices into the frame given to :func:`make_splits`."""

    dev_idx: np.ndarray
    test_idx: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]]  # (train_idx, val_idx) per validation month


def _utc_times(df: pd.DataFrame) -> pd.Series:
    t = df[TIME_COL]
    if not isinstance(t.dtype, pd.DatetimeTZDtype) or str(t.dtype.tz) != "UTC":
        raise ValueError(f"{TIME_COL} must be tz-aware UTC timestamps, got {t.dtype}")
    return t


def _idx(mask: pd.Series | np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(mask)).astype(np.int64)


def _check_config(cfg: Config) -> None:
    """Reject configs that would break the protocol (overlap, no gap day, rows outside the study).

    The defaults are safe; these guards stop a custom config from silently leaking.
    """
    if cfg.fold_gap_days < 1:
        raise ValueError(f"fold_gap_days must be >= 1 (got {cfg.fold_gap_days}): train and validation would touch")
    if not (cfg.window_start <= cfg.dev_end < cfg.test_start <= cfg.test_end):
        raise ValueError("config dates must satisfy window_start <= dev_end < test_start <= test_end")
    if cfg.test_start - cfg.dev_end <= pd.Timedelta(days=1):
        raise ValueError(
            f"need a full gap day between dev_end {cfg.dev_end} and test_start {cfg.test_start}"
        )
    if cfg.test_end > cfg.window_end:
        raise ValueError(f"test_end {cfg.test_end} is after window_end {cfg.window_end}")


def make_splits(df: pd.DataFrame, cfg: Config) -> Splits:
    """Development / test indices and the rolling-origin validation folds for ``df``."""
    t = _utc_times(df)
    _check_config(cfg)
    gap = pd.Timedelta(days=cfg.fold_gap_days)

    is_dev = (t >= cfg.window_start) & (t <= cfg.dev_end)
    is_test = (t >= cfg.test_start) & (t <= cfg.test_end)

    folds = []
    for month in cfg.val_months:
        start = pd.Timestamp(month, tz="UTC")
        end = start + pd.offsets.MonthBegin()
        if end - pd.Timedelta(seconds=1) > cfg.dev_end:
            raise ValueError(f"validation month {month} runs past dev_end {cfg.dev_end}")
        val = is_dev & (t >= start) & (t < end)
        train = is_dev & (t < start - gap)
        folds.append((_idx(train), _idx(val)))

    return Splits(dev_idx=_idx(is_dev), test_idx=_idx(is_test), folds=folds)


def time_stratified_sample(
    idx: np.ndarray,
    df: pd.DataFrame,
    *,
    frac: float | None = None,
    n: int | None = None,
    seed: int,
) -> np.ndarray:
    """Sample rows of ``idx`` (positional) at the same rate in every calendar week.

    Used to make tuning and the slow sklearn boosters affordable. Sampling each week at the
    same rate keeps the seasonal mix (summer storms, holiday peaks) of the full data, which a
    plain random sample only does on average. Give exactly one of ``frac`` or ``n``; the result
    is sorted, unique, and exactly ``round(frac * len(idx))`` or ``min(n, len(idx))`` long.
    """
    if (frac is None) == (n is None):
        raise ValueError("give exactly one of frac or n")
    idx = np.asarray(idx, dtype=np.int64)
    total = len(idx)
    size = min(int(n), total) if n is not None else int(round(float(frac) * total))
    if size >= total:
        return np.sort(idx)
    if size <= 0:
        return np.empty(0, dtype=np.int64)

    rng = np.random.default_rng(seed)
    weeks = _utc_times(df).iloc[idx].dt.tz_localize(None).dt.to_period("W").to_numpy()
    labels, inverse = np.unique(weeks, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(labels))

    # largest-remainder allocation: every week gets its proportional share, total is exact
    quota = counts * (size / total)
    take = np.floor(quota).astype(np.int64)
    remainder = size - take.sum()
    if remainder:
        order = np.lexsort((rng.random(len(labels)), -(quota - take)))
        take[order[:remainder]] += 1

    chosen = []
    for w, k in enumerate(take):
        if k:
            members = idx[inverse == w]
            chosen.append(rng.choice(members, size=k, replace=False))
    return np.sort(np.concatenate(chosen))
