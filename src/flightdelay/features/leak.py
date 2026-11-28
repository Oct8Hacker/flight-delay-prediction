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
these columns for any flight. A leg's departure and arrival enter features only through their
own times: a cancelled leg keeps a departure BTS recorded for it (a pushback before the
cancellation), and otherwise its ``actual_dep_utc`` is NaT, so it has simply not departed by T.
The corruption check scrambles these flags on *every*
row, whatever the time, so a builder that reads them is flagged. The column audit lists them
as outcome-like as a second line of defence.

**Which rows exist** is information too. The cleaned flights table has no cancelled flights,
and a flight that has not departed by T may still be cancelled, so whether its cleaned row
exists is not known at T. The corruption check therefore also varies the *rows* of the cleaned
table: it randomly drops rows whose actual departure is after T (or missing) and adds
synthetic not-yet-departed rows scheduled after T. A builder that counts or chooses rows there
(departures scheduled in the next hour, the aircraft's previous scheduled leg) changes and is
flagged. **Row counts and leg choices over flights must come from the raw schedule**, which
keeps cancelled flights and whose rows are known in advance. When the events table is the raw
schedule, pass ``rows_known_in_advance=True``: its rows are never dropped or added. The targets'
own rows are never varied either.

Builders follow the shared contract ``build(targets, events, T) -> DataFrame`` aligned to
``targets.index``. ``events`` is the flights table or the weather table, and ``outcomes`` says
which columns become known at which event timestamp (``FLIGHT_OUTCOMES``, ``WEATHER_OUTCOMES``).

``asof__`` columns deliberately do not match the ``^g[1-5]_`` feature pattern, so they can
never be fed to a model by mistake. ``build_features`` checks them, then drops them.
"""
from __future__ import annotations

import datetime
import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence

import dateutil.tz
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

# A cleaned-flights row exists only if the flight departed, so it is known at this time.
ROW_TIME = "actual_dep_utc"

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


# The tz database's names for UTC itself (all links to Etc/UTC). Etc/GMT and GMT are a separate
# zone, so they are not accepted, and neither is any zone that is merely at UTC+0 sometimes.
_UTC_NAMES = frozenset({"UTC", "Etc/UTC", "UCT", "Etc/UCT", "Universal", "Etc/Universal",
                        "Zulu", "Etc/Zulu"})


def _tz_is_utc(tz) -> bool:
    if tz is datetime.timezone.utc or isinstance(tz, dateutil.tz.tzutc):
        return True
    # zoneinfo has .key, pytz has .zone; pandas' own "UTC" and fixed UTC+0 print as "UTC"
    name = getattr(tz, "key", None) or getattr(tz, "zone", None) or str(tz)
    return name in _UTC_NAMES


def is_utc(s: pd.Series) -> bool:
    """Whether ``s`` holds tz-aware timestamps in UTC, at any resolution.

    Every genuine UTC representation is accepted: pandas ``"UTC"``, ``"Etc/UTC"`` and the
    other tz-database names for UTC, ``zoneinfo.ZoneInfo("UTC")`` / ``ZoneInfo("Etc/UTC")``,
    ``datetime.timezone.utc``, ``dateutil.tz.UTC`` and ``pytz.utc``. Naive timestamps and every
    other zone are rejected, including ones at UTC+0 for part of the year (``Europe/London``)
    or always (``Etc/GMT``): checkpoints and event times must be UTC.
    """
    return isinstance(s.dtype, pd.DatetimeTZDtype) and _tz_is_utc(s.dtype.tz)


def aligned_T(T: pd.Series, index: pd.Index) -> pd.Series:
    """``T`` (one checkpoint per row) reindexed to ``index``, checked for use by a builder.

    Raises ``ValueError`` if ``T`` is not tz-aware UTC (:func:`is_utc`), if any label of
    ``index`` has no entry in ``T``, or if any of those entries is missing (NaT). Builders call
    it first, so a misaligned or partial ``T`` fails loudly instead of yielding NaN features.
    The result is always in pandas' canonical ``"UTC"``, whichever UTC alias ``T`` used.
    """
    if not is_utc(T):
        raise ValueError(f"T must be tz-aware UTC timestamps, got {T.dtype}")
    if not index.isin(T.index).all():
        raise ValueError("T has no checkpoint for some feature rows")
    T = T.reindex(index)
    if T.isna().any():
        raise ValueError("T is missing for some feature rows")
    return T.dt.tz_convert("UTC")  # one spelling of UTC downstream, whatever alias came in


# Old private names, kept so #18 (G4 weather), which imports them, keeps working.
# Remove these aliases once #18 switches to ``aligned_T`` and ``is_utc``.
_is_utc = is_utc
_aligned_T = aligned_T


# ---------------------------------------------------------------- 1. as-of check


def find_asof_violations(features: pd.DataFrame, T: pd.Series) -> pd.DataFrame:
    """One row per (column, problem) with the number of affected rows and an example index.

    A NaT as-of is allowed only where the value is missing too: "no source event, no value"
    (e.g. no previous leg). A present value with no as-of could hide a leak, so it fails.
    """
    T = aligned_T(T, features.index)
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
        if not is_utc(stamp):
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


def _new_labels(index: pd.Index, n: int) -> pd.Index:
    if pd.api.types.is_integer_dtype(index.dtype):
        start = int(index.max()) + 1 if len(index) else 0
        return pd.RangeIndex(start, start + n)
    return pd.Index([f"__synthetic_{k}" for k in range(n)])


def _vary_rows(events: pd.DataFrame, cutoff: pd.Series, rng: np.random.Generator
               ) -> tuple[pd.DataFrame, pd.Series]:
    """Drop about half the rows whose existence is unknown at the cutoff (``ROW_TIME`` after it,
    or missing) and add as many synthetic not-yet-departed rows scheduled after the cutoff."""
    unknown = ~(events[ROW_TIME] <= cutoff).fillna(False).to_numpy(dtype=bool)
    drop = unknown & (rng.random(len(events)) < 0.5)
    pool = np.flatnonzero(unknown & (events["sched_dep_utc"] > cutoff).fillna(False).to_numpy(dtype=bool))
    kept, kept_cutoff = events.loc[~drop], cutoff.loc[~drop]
    n_add = int(drop.sum())
    if not n_add or not len(pool):
        return kept, kept_cutoff
    src = rng.choice(pool, size=n_add, replace=True)
    added = events.iloc[src].copy()
    added_cutoff = cutoff.iloc[src].copy()
    # move every timestamp of the copy by the same jitter, then keep it not yet departed: both
    # its scheduled and (if any) its actual departure stay after the cutoff. A copy of an early
    # pushback shifted only by its schedule could depart before T, i.e. become a row that is
    # known at T, and an honest builder would then rightly change.
    shift = pd.Series(pd.to_timedelta(rng.integers(-30, 31, n_add), unit="min"), index=added.index)
    latest_need = added_cutoff - added[["sched_dep_utc", ROW_TIME]].min(axis=1)
    need = latest_need + pd.Timedelta(minutes=1)
    shift = shift.where(shift >= need, need)
    for c in [c for c in added.columns if isinstance(added[c].dtype, pd.DatetimeTZDtype)]:
        added[c] = added[c] + shift
    if "flight_id" in added:
        start = int(events["flight_id"].max()) + 1
        added["flight_id"] = np.arange(start, start + n_add).astype(events["flight_id"].dtype)
    labels = _new_labels(events.index, n_add)
    added.index, added_cutoff.index = labels, labels
    return pd.concat([kept, added]), pd.concat([kept_cutoff, added_cutoff])


def corrupt_after(
    events: pd.DataFrame,
    cutoff: pd.Timestamp | pd.Series,
    outcomes: Mapping[str, Sequence[str]],
    seed: int = 0,
    undated: Sequence[str] = UNDATED_OUTCOMES,
    *,
    rows_known_in_advance: bool = False,
) -> pd.DataFrame:
    """Copy of ``events`` with every outcome that happens strictly after ``cutoff`` scrambled.

    The ``undated`` columns (no event time exists) are scrambled on every row.

    Rows: unless ``rows_known_in_advance`` (the raw schedule, or the targets themselves), a
    table with ``actual_dep_utc`` and ``sched_dep_utc`` is treated as the cleaned flights table,
    whose rows exist only for flights that departed. About half its rows that depart after the
    cutoff (or never) are dropped, and as many synthetic not-yet-departed rows scheduled after
    the cutoff are added (copies of such rows, jittered, with new ``flight_id`` and index).
    Tables without those columns (weather) keep their rows.

    ``cutoff`` is one timestamp, or a Series aligned to ``events`` (each row's own T). Events at
    exactly the cutoff are kept, because the rule is "happened at or before T". A NaT event time
    means the event never happened (e.g. no arrival for a diverted flight), so there is nothing
    to scramble.
    """
    rng = np.random.default_rng(seed)
    if not isinstance(cutoff, pd.Series):
        cutoff = pd.Series(cutoff, index=events.index, dtype="datetime64[ns, UTC]")
    if not rows_known_in_advance and {ROW_TIME, "sched_dep_utc"} <= set(events.columns):
        events, cutoff = _vary_rows(events, cutoff, rng)
    out = events.copy()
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
    rows_known_in_advance: bool = False,
) -> list[tuple[Hashable, str]]:
    """``(target index, column)`` pairs whose value changes when the future is scrambled.

    For each checked target i: scramble every event outcome after T_i, and every target's own
    outcomes after that target's own T (a builder must never read the flight it predicts).
    Then rebuild the whole table and compare row i with the clean build.

    ``sample`` is a number of random targets drawn with ``seed``, an explicit list of target
    indices, or ``None`` for all targets. Unless it is ``None``, ``edge_case_sample`` (with
    ``tz`` and ``per_stratum``) is always added, so the awkward cases are checked every run.

    ``rows_known_in_advance``: ``events`` is the raw schedule, so its rows are never dropped or
    added (see :func:`corrupt_after`). The targets' rows are never varied.

    Cost: one full rebuild per checked target. On the real data (~10M flights), run the
    end-to-end test on a subset (a few days of flights as events, a few hundred targets),
    not on the whole table.
    """
    T = aligned_T(T, targets.index)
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
    bad_targets = corrupt_after(targets, T, outcomes, seed=seed, rows_known_in_advance=True)

    problems = []
    for k, i in enumerate(chosen):
        bad_events = corrupt_after(events, T.loc[i], outcomes, seed=seed + k + 1,
                                   rows_known_in_advance=rows_known_in_advance)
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
    rows_known_in_advance: bool = False,
) -> None:
    """Raise :class:`LeakError` if any checked feature depends on an event after its T.

    Arguments as in :func:`find_future_dependence`. On real data, pass a subset (it rebuilds
    once per checked target).
    """
    problems = find_future_dependence(build, targets, events, T, outcomes, sample, seed,
                                      tz=tz, per_stratum=per_stratum,
                                      rows_known_in_advance=rows_known_in_advance)
    if problems:
        by_col = pd.DataFrame(problems, columns=["index", "column"]).groupby("column")["index"]
        summary = by_col.agg(n_rows="count", example_index="first").reset_index()
        raise LeakError("corruption check failed (feature changed when the future was scrambled):\n"
                        + summary.to_string(index=False))
