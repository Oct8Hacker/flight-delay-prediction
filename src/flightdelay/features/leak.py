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
   Each sample always includes the awkward cases (NaN tail, first leg of the day, after-
   midnight local departures, DST-day legs) on top of the random targets.

**Undated outcomes** (``UNDATED_OUTCOMES``: ``diverted``, ``cancelled``). BTS gives no time for
a diversion or a cancellation, so we can never say it was known by T. Builders must not read
these columns for any flight. A cancelled leg is simply one that has not departed by T, which
``actual_dep_utc`` (NaT) already says. The corruption check scrambles these flags on *every*
row, whatever the time, so a builder that reads them is flagged. The column audit lists them
as outcome-like as a second line of defence.

Builders follow the shared contract ``build(targets, events, T) -> DataFrame`` aligned to
``targets.index``. ``events`` is the flights table or the weather table, and ``outcomes`` says
which columns become known at which event timestamp (``FLIGHT_OUTCOMES``, ``WEATHER_OUTCOMES``).

``asof__`` columns deliberately do not match the ``^g[1-5]_`` feature pattern, so they can
never be fed to a model by mistake. ``build_features`` checks them, then drops them.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence

import numpy as np
import pandas as pd

ASOF_PREFIX = "asof__"

# Stamp for values that need no event at all (the published schedule, the calendar). The
# schedule is fixed long before any checkpoint, so these pass for every T.
KNOWN_IN_ADVANCE = pd.Timestamp("1970-01-01", tz="UTC")

# Which outcome columns become known at which event time, in the cleaned flights table.
FLIGHT_OUTCOMES: dict[str, list[str]] = {
    "actual_dep_utc": ["actual_dep_utc", "dep_delay_min", "late"],
    "actual_arr_utc": ["actual_arr_utc", "arr_delay_min"],
}
# Outcomes with no timestamp in BTS: never known by T, so builders must not read them at all.
UNDATED_OUTCOMES: tuple[str, ...] = ("diverted", "cancelled")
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
    undated: Sequence[str] = UNDATED_OUTCOMES,
) -> pd.DataFrame:
    """Copy of ``events`` with every outcome that happens strictly after ``cutoff`` scrambled.

    The ``undated`` columns (no event time exists) are scrambled on every row.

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
    for col in undated:
        if col in events:
            out[col] = _scramble(events[col], cutoff, rng)
    return out


def _local_departures(targets: pd.DataFrame, tz: Mapping[str, str]) -> pd.DataFrame:
    """Origin-local date, hour and DST-day flag of each target's scheduled departure."""
    out = pd.DataFrame(index=targets.index, columns=["date", "hour", "dst_day"], dtype=object)
    zones = targets["origin"].map(tz)
    for zone, idx in targets.groupby(zones, sort=False).groups.items():
        local = targets.loc[idx, "sched_dep_utc"].dt.tz_convert(zone)
        date = local.dt.tz_localize(None).dt.normalize()
        days = pd.DatetimeIndex(date.unique())

        def offset(d):  # local wall clock minus UTC at local midnight
            return d - d.tz_localize(zone).tz_convert("UTC").tz_localize(None)

        changes = pd.Series(offset(days) != offset(days + pd.Timedelta(days=1)), index=days)
        out.loc[idx, "date"] = date
        out.loc[idx, "hour"] = local.dt.hour
        out.loc[idx, "dst_day"] = date.map(changes)
    return out


def edge_case_sample(
    targets: pd.DataFrame,
    tz: Mapping[str, str] | None,
    per_stratum: int = 3,
    seed: int = 0,
) -> dict[str, list[Hashable]]:
    """Up to ``per_stratum`` target indices from each awkward case a random sample can miss.

    Strata: ``nan_tail``; ``first_leg_of_day`` (the tail's first scheduled departure of the
    origin-local day, among ``targets``); ``after_midnight_local`` (00:00-03:59 local);
    ``dst_day`` (local date on which the origin's UTC offset changes). The local strata need
    ``tz`` (origin IATA -> IANA zone). Without it they are skipped with a warning.
    """
    rng = np.random.default_rng(seed)
    strata: dict[str, pd.Index] = {}
    if "tail" in targets:
        strata["nan_tail"] = targets.index[targets["tail"].isna().to_numpy()]
    local_strata = ["first_leg_of_day", "after_midnight_local", "dst_day"]
    if tz is None or "origin" not in targets:
        warnings.warn(f"no time zones given, so edge strata {local_strata} are not sampled",
                      UserWarning, stacklevel=2)
    else:
        local = _local_departures(targets, tz).dropna()
        strata["after_midnight_local"] = local.index[(local["hour"] < 4).to_numpy(dtype=bool)]
        strata["dst_day"] = local.index[local["dst_day"].to_numpy(dtype=bool)]
        with_tail = targets.loc[local.index].dropna(subset=["tail"])
        keys = [with_tail["tail"], local.loc[with_tail.index, "date"]]
        firsts = with_tail.groupby(keys, sort=False)["sched_dep_utc"].idxmin()
        strata["first_leg_of_day"] = pd.Index(firsts.to_numpy())
    return {
        name: sorted(rng.choice(idx.to_numpy(), size=min(per_stratum, len(idx)), replace=False).tolist())
        for name, idx in strata.items()
    }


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
    tz: Mapping[str, str] | None = None,
    per_stratum: int = 3,
) -> list[tuple[Hashable, str]]:
    """``(target index, column)`` pairs whose value changes when the future is scrambled.

    For each checked target i: scramble every event outcome after T_i, and every target's own
    outcomes after that target's own T (a builder must never read the flight it predicts).
    Then rebuild the whole table and compare row i with the clean build.

    ``sample`` is a number of random targets drawn with ``seed``, an explicit list of target
    indices, or ``None`` for all targets. Unless it is ``None``, ``edge_case_sample`` (with
    ``tz`` and ``per_stratum``) is always added, so the awkward cases are checked every run.

    Cost: one full rebuild per checked target. On the real data (~10M flights), run the
    end-to-end test on a subset (a few days of flights as events, a few hundred targets),
    not on the whole table.
    """
    T = _aligned_T(T, targets.index)
    clean = build(targets, events, T)
    if isinstance(sample, int):
        rng = np.random.default_rng(seed)
        chosen = list(rng.choice(targets.index.to_numpy(), size=min(sample, len(targets)), replace=False))
    else:
        chosen = list(targets.index if sample is None else sample)
    if sample is not None:
        for idx in edge_case_sample(targets, tz, per_stratum, seed).values():
            chosen += idx
        chosen = list(dict.fromkeys(chosen))  # drop duplicates, keep order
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
    tz: Mapping[str, str] | None = None,
    per_stratum: int = 3,
) -> None:
    """Raise :class:`LeakError` if any checked feature depends on an event after its T.

    Arguments as in :func:`find_future_dependence`. On real data, pass a subset (it rebuilds
    once per checked target).
    """
    problems = find_future_dependence(build, targets, events, T, outcomes, sample, seed,
                                      tz=tz, per_stratum=per_stratum)
    if problems:
        by_col = pd.DataFrame(problems, columns=["index", "column"]).groupby("column")["index"]
        summary = by_col.agg(n_rows="count", example_index="first").reset_index()
        raise LeakError("corruption check failed (feature changed when the future was scrambled):\n"
                        + summary.to_string(index=False))
