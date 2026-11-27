"""Reusable leak checks that every feature group (G1-G5) runs on its own builder.

The checkpoint rule: a flight's features may only use information available at its checkpoint
T (UTC). Another flight's outcome counts only if it *actually happened* by T (actual time <= T),
not if it was merely *scheduled* by T. A model trained with a leaked feature looks excellent on
paper and fails in real use, and the leak cannot be seen in the scores. So it must be ruled out
mechanically, and two independent checks do that:

1. **As-of check** (``assert_asof_before_T``). Next to every feature ``gX_name`` a builder writes
   ``asof__gX_name``: the latest source-event time the value depends on (e.g. the previous
   leg's actual departure time). The check asserts ``as-of <= T`` on every row. It is cheap
   and runs on the full table, but it trusts the builder to report its sources honestly.
2. **Corruption check** (``assert_no_future_dependence``). It does not trust the builder. For
   a sample of targets it scrambles every outcome that happens after that target's T, rebuilds,
   and asserts that target's features (and as-of stamps) did not change. If a builder reads
   anything from the future, the scrambled values reach the output and the check fails.

Builders follow the shared contract ``build(targets, events, T) -> DataFrame`` aligned to
``targets.index``. ``events`` is the flights table or the weather table, and ``outcomes`` says
which columns become known at which event timestamp (``FLIGHT_OUTCOMES``, ``WEATHER_OUTCOMES``).

``asof__`` columns deliberately do not match the ``^g[1-5]_`` feature pattern, so they can
never be fed to a model by mistake. ``build_features`` checks them, then drops them.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence

import numpy as np
import pandas as pd

ASOF_PREFIX = "asof__"

# Stamp for values that need no event at all (the published schedule, the calendar). The
# schedule is fixed long before any checkpoint, so these pass for every T.
KNOWN_IN_ADVANCE = pd.Timestamp("1970-01-01", tz="UTC")

# Which outcome columns become known at which event time, in the cleaned flights table.
# ``diverted`` has no timestamp in BTS, so it cannot be dated to T. Builders must not read it
# (the column audit marks it outcome-like).
FLIGHT_OUTCOMES: dict[str, list[str]] = {
    "actual_dep_utc": ["actual_dep_utc", "dep_delay_min", "late"],
    "actual_arr_utc": ["actual_arr_utc", "arr_delay_min"],
}
# A METAR is known at its observation time, with everything it reports.
WEATHER_OUTCOMES: dict[str, list[str]] = {
    "obs_utc": ["obs_utc", "temp_f", "wind_kt", "gust_kt", "vis_mi", "ceiling_ft", "precip_in",
                "wx_ts", "wx_snow", "wx_fog", "wx_rain"],
}

Builder = Callable[[pd.DataFrame, pd.DataFrame, pd.Series], pd.DataFrame]


class LeakError(AssertionError):
    """A feature uses information from after its checkpoint T."""


def asof_col(feature: str) -> str:
    """Name of the as-of column that stamps ``feature``."""
    return ASOF_PREFIX + feature


def known_in_advance(index: pd.Index) -> pd.Series:
    """As-of column for features that use only the schedule or the calendar."""
    return pd.Series(KNOWN_IN_ADVANCE, index=index, dtype="datetime64[ns, UTC]")


def strip_asof(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the as-of columns once they have been checked."""
    return df.drop(columns=[c for c in df.columns if c.startswith(ASOF_PREFIX)])


def _is_utc(s: pd.Series) -> bool:
    return isinstance(s.dtype, pd.DatetimeTZDtype) and str(s.dtype.tz) == "UTC"


def _aligned_T(T: pd.Series, index: pd.Index) -> pd.Series:
    if not _is_utc(T):
        raise ValueError(f"T must be tz-aware UTC timestamps, got {T.dtype}")
    if not index.isin(T.index).all():
        raise ValueError("T has no checkpoint for some feature rows")
    T = T.reindex(index)
    if T.isna().any():
        raise ValueError("T is missing for some feature rows")
    return T


# ---------------------------------------------------------------- 1. as-of check


def find_asof_violations(features: pd.DataFrame, T: pd.Series) -> pd.DataFrame:
    """One row per (column, problem) with the number of affected rows and an example index.

    A NaT as-of is allowed only where the value is missing too: "no source event, no value"
    (e.g. no previous leg). A present value with no as-of could hide a leak, so it fails.
    """
    T = _aligned_T(T, features.index)
    asofs = {c[len(ASOF_PREFIX):] for c in features.columns if c.startswith(ASOF_PREFIX)}
    feats = [c for c in features.columns if not c.startswith(ASOF_PREFIX)]
    rows = []

    def report(col, problem, mask=None):
        if mask is None:
            rows.append((col, problem, len(features), features.index[0] if len(features) else None))
        elif mask.any():
            rows.append((col, problem, int(mask.sum()), mask[mask].index[0]))

    for col in feats:
        if col not in asofs:
            report(col, "missing as-of column")
            continue
        stamp = features[asof_col(col)]
        if not _is_utc(stamp):
            report(col, "as-of is not a UTC timestamp")
            continue
        report(col, "as-of after T", stamp > T)
        report(col, "value without as-of", stamp.isna() & features[col].notna())
    for col in sorted(asofs - set(feats)):
        report(col, "as-of column without feature")
    return pd.DataFrame(rows, columns=["column", "problem", "n_rows", "example_index"])


def assert_asof_before_T(features: pd.DataFrame, T: pd.Series) -> None:
    """Raise :class:`LeakError` unless every feature value is stamped at or before its T."""
    v = find_asof_violations(features, T)
    if not v.empty:
        raise LeakError("as-of check failed:\n" + v.to_string(index=False))


# ---------------------------------------------------------------- 2. corruption check


def _scramble(values: pd.Series, cutoff: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Replace ``values`` with different values of the same dtype. Timestamps stay after cutoff."""
    n = len(values)
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        # keep them in the future: moving an event to before T would make it legitimately visible
        offset = pd.to_timedelta(rng.integers(1, 48 * 60, n), unit="min")
        new = np.maximum(values, cutoff) + offset
    elif pd.api.types.is_bool_dtype(values.dtype):
        new = ~values
    elif pd.api.types.is_integer_dtype(values.dtype):
        binary = values.isin([0, 1]).all()
        new = 1 - values if binary else values + rng.integers(1, 100, n)
    elif pd.api.types.is_float_dtype(values.dtype):
        new = values.fillna(0) + rng.uniform(100, 1000, n) * rng.choice([-1, 1], n)
    else:
        new = pd.Series(rng.permutation(values.to_numpy()), index=values.index)
    return pd.Series(new, index=values.index).astype(values.dtype)


def corrupt_after(
    events: pd.DataFrame,
    cutoff: pd.Timestamp | pd.Series,
    outcomes: Mapping[str, Sequence[str]],
    seed: int = 0,
) -> pd.DataFrame:
    """Copy of ``events`` with every outcome that happens strictly after ``cutoff`` scrambled.

    ``cutoff`` is one timestamp, or a Series aligned to ``events`` (each row's own T). Events at
    exactly the cutoff are kept, because the rule is "happened at or before T". A NaT event time
    means the event never happened (e.g. no arrival for a diverted flight), so there is nothing
    to scramble.
    """
    rng = np.random.default_rng(seed)
    out = events.copy()
    if not isinstance(cutoff, pd.Series):
        cutoff = pd.Series(cutoff, index=events.index, dtype="datetime64[ns, UTC]")
    for ts_col, cols in outcomes.items():
        if ts_col not in events:
            continue
        future = (events[ts_col] > cutoff).fillna(False).to_numpy(dtype=bool)
        if not future.any():
            continue
        for col in cols:
            if col in events:
                out.loc[future, col] = _scramble(events.loc[future, col], cutoff[future], rng)
    return out


def _same(a, b, rtol: float) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return bool(np.isclose(a, b, rtol=rtol, atol=0.0))
    return a == b


def find_future_dependence(
    build: Builder,
    targets: pd.DataFrame,
    events: pd.DataFrame,
    T: pd.Series,
    outcomes: Mapping[str, Sequence[str]] = FLIGHT_OUTCOMES,
    sample: int | Sequence[Hashable] | None = 50,
    seed: int = 0,
    rtol: float = 1e-9,
) -> list[tuple[Hashable, str]]:
    """``(target index, column)`` pairs whose value changes when the future is scrambled.

    For each checked target i: scramble every event outcome after T_i, and every target's own
    outcomes after that target's own T (a builder must never read the flight it predicts).
    Then rebuild the whole table and compare row i with the clean build. ``sample`` is a number
    of targets drawn with ``seed``, an explicit list of target indices, or ``None`` for all
    targets (one rebuild per target, so slow on big tables).
    """
    T = _aligned_T(T, targets.index)
    clean = build(targets, events, T)
    if isinstance(sample, int):
        rng = np.random.default_rng(seed)
        chosen = list(rng.choice(targets.index.to_numpy(), size=min(sample, len(targets)), replace=False))
    else:
        chosen = list(targets.index if sample is None else sample)
    bad_targets = corrupt_after(targets, T, outcomes, seed=seed)

    problems = []
    for k, i in enumerate(chosen):
        bad_events = corrupt_after(events, T.loc[i], outcomes, seed=seed + k + 1)
        rebuilt = build(bad_targets, bad_events, T)
        for col in clean.columns:
            if not _same(clean.at[i, col], rebuilt.at[i, col], rtol):
                problems.append((i, col))
    return problems


def assert_no_future_dependence(
    build: Builder,
    targets: pd.DataFrame,
    events: pd.DataFrame,
    T: pd.Series,
    outcomes: Mapping[str, Sequence[str]] = FLIGHT_OUTCOMES,
    sample: int | Sequence[Hashable] | None = 50,
    seed: int = 0,
) -> None:
    """Raise :class:`LeakError` if any checked feature depends on an event after its T."""
    problems = find_future_dependence(build, targets, events, T, outcomes, sample, seed)
    if problems:
        by_col = pd.DataFrame(problems, columns=["index", "column"]).groupby("column")["index"]
        summary = by_col.agg(n_rows="count", example_index="first").reset_index()
        raise LeakError("corruption check failed (feature changed when the future was scrambled):\n"
                        + summary.to_string(index=False))
