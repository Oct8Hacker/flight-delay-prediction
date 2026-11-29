"""Dataset build: run G1-G5 for the target flights at one checkpoint and save one table.

This is the single place where the leak rules are *enforced* for the whole dataset, not
just tested per group. A model can only ever see what passes here:

1. Each group's builder must return columns with its own ``gX_`` prefix, aligned to the
   targets' index, so no group can overwrite another's columns or shuffle rows.
2. Each group's ``asof__`` stamps must be <= T (``leak.assert_asof_before_T``). A group with
   missing stamps is refused, not trusted.
3. Every feature must be in the column audit and none may be outcome-like
   (``audit.unaudited`` / ``audit.outcome_like``).
4. The stamps are then dropped, so they can never reach a model.

The end-to-end corruption test (``tests/features/test_build.py::test_end_to_end_leak``)
checks the combined table produced by ``build_group_table``.

Builders are imported from their own modules (``GROUPS``). If one is missing, the build
stops and names the group and its owner. It never substitutes a placeholder.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from flightdelay.audit import outcome_like, unaudited
from flightdelay.config import DEFAULT_CONFIG, Config
from flightdelay.features.leak import ASOF_PREFIX, LeakError, assert_asof_before_T, strip_asof

META_COLS = ["flight_id", "sched_dep_utc", "origin", "late", "dep_delay_min"]
CAT_COLS = ["g1_carrier", "g1_origin", "g1_dest"]


@dataclass(frozen=True)
class FeatureInputs:
    """Everything a builder may read. ``schedule`` is the raw schedule from the cleaning stage,
    cancelled and diverted legs included. The features stage always passes it and fails
    without it. ``None`` makes G3 and G5 use ``flights`` (tests only), which fails the leak check
    by design: which cleaned rows exist after T is not known at T. ``tz`` maps origin IATA
    -> IANA zone."""

    flights: pd.DataFrame
    weather: pd.DataFrame
    tz: Mapping[str, str]
    schedule: pd.DataFrame | None = None


Call = Callable[[Callable, pd.DataFrame, pd.Series, FeatureInputs, Config], pd.DataFrame]


@dataclass(frozen=True)
class GroupSpec:
    group: str
    module: str
    function: str
    owner: str
    call: Call  # adapts the shared inputs to the builder's signature (plan Interfaces)


GROUPS: tuple[GroupSpec, ...] = (
    GroupSpec("G1", "flightdelay.features.schedule", "build_g1_schedule", "Aryan",
              lambda f, t, T, i, c: f(t, tz=i.tz)),
    GroupSpec("G2", "flightdelay.features.history", "build_g2_history", "Om",
              lambda f, t, T, i, c: f(t, i.flights, T, cfg=c)),
    # congestion counts come from the raw schedule (cancelled flights included)
    GroupSpec("G3", "flightdelay.features.congestion", "build_g3_congestion", "Taneesh",
              lambda f, t, T, i, c: f(t, i.flights if i.schedule is None else i.schedule, T,
                                      window_h=c.congestion_window_h)),
    GroupSpec("G4", "flightdelay.features.weather", "build_g4_weather", "Tanuj",
              lambda f, t, T, i, c: f(t, i.weather, T, max_age_h=c.weather_max_age_h)),
    GroupSpec("G5", "flightdelay.features.rotation", "build_g5_rotation", "Hrishabh",
              lambda f, t, T, i, c: f(t, i.flights, T, tz=i.tz, schedule=i.schedule,
                                      max_gap_h=c.rotation_max_gap_h)),
)


class MissingBuilderError(RuntimeError):
    """A feature group's builder has not been merged yet."""


def load_builders(groups: Sequence[GroupSpec] = GROUPS) -> dict[str, Callable]:
    builders, missing = {}, []
    for spec in groups:
        try:
            module = importlib.import_module(spec.module)
        except ModuleNotFoundError as e:
            if e.name != spec.module:  # a real import error inside the module must surface
                raise
            module = None
        fn = getattr(module, spec.function, None)
        if fn is None:
            missing.append(f"{spec.group} ({spec.module}.{spec.function}, owner {spec.owner})")
        else:
            builders[spec.group] = fn
    if missing:
        raise MissingBuilderError("feature builders not available: " + "; ".join(missing))
    return builders


def _check_group(group: str, out: pd.DataFrame, targets: pd.DataFrame, T: pd.Series) -> None:
    if not out.index.equals(targets.index):
        raise ValueError(f"{group}: output index does not match targets.index")
    prefix = group.lower() + "_"
    bad = [c for c in out.columns if not c.startswith((prefix, ASOF_PREFIX + prefix))]
    if bad:
        raise ValueError(f"{group}: columns must start with {prefix!r} (or asof__{prefix}): {bad}")
    try:
        assert_asof_before_T(out, T)
    except LeakError as e:
        raise LeakError(f"{group}: {e}") from None


def build_group_table(
    targets: pd.DataFrame,
    T: pd.Series,
    inputs: FeatureInputs,
    cfg: Config,
    groups: Sequence[GroupSpec] = GROUPS,
) -> pd.DataFrame:
    """All groups' features *with* their as-of stamps, checked group by group."""
    builders = load_builders(groups)
    parts = []
    for spec in groups:
        out = spec.call(builders[spec.group], targets, T, inputs, cfg)
        _check_group(spec.group, out, targets, T)
        parts.append(out)
    return pd.concat(parts, axis=1)


def target_airports_file(cfg: Config) -> Path:
    """``configs/airports_top{n_top_airports}.txt``, the list the cleaning stage writes."""
    return DEFAULT_CONFIG.with_name(f"airports_top{cfg.n_top_airports}.txt")


def read_target_airports(path: str | Path) -> list[str]:
    path = Path(path)
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_features(
    flights: pd.DataFrame,
    weather: pd.DataFrame,
    cfg: Config,
    checkpoint_h: float,
    *,
    tz: Mapping[str, str],
    schedule: pd.DataFrame | None = None,
    target_airports: Sequence[str] | None = None,
) -> pd.DataFrame:
    """``META_COLS`` + every ``g1_``-``g5_`` feature for flights leaving the target airports,
    at ``T = sched_dep_utc - checkpoint_h``. Target airports default to
    ``configs/airports_top{n_top_airports}.txt`` (ranked on development data only)."""
    airports = list(target_airports) if target_airports is not None else read_target_airports(target_airports_file(cfg))
    targets = flights.loc[flights["origin"].isin(airports)]
    T = targets["sched_dep_utc"] - pd.Timedelta(hours=checkpoint_h)
    table = build_group_table(targets, T, FeatureInputs(flights, weather, tz, schedule), cfg)

    feats = strip_asof(table)
    bad = unaudited(feats.columns)
    if bad:
        raise ValueError(f"unaudited features (add them to the group's GX_AUDIT_ROWS): {bad}")
    bad = outcome_like(feats.columns)
    if bad:
        raise ValueError(f"outcome-like features must not be built: {bad}")

    out = pd.concat([targets[META_COLS], feats], axis=1).reset_index(drop=True)
    for c in CAT_COLS:
        if c in out:
            out[c] = out[c].astype("str").astype("category")  # str categories survive Parquet
    return out


def feature_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    """Feature columns by group, from their prefix (used by the ladder analysis)."""
    return {f"G{k}": [c for c in df.columns if c.startswith(f"g{k}_")] for k in range(1, 6)}


def features_path(cfg: Config, checkpoint_h: float) -> Path:
    """``features_T6h.parquet``, ``features_T0.5h.parquet``: the name the benchmark reads."""
    return cfg.paths["processed"] / f"features_T{float(checkpoint_h):g}h.parquet"


def write_features(df: pd.DataFrame, cfg: Config, checkpoint_h: float) -> Path:
    path = features_path(cfg, checkpoint_h)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    df.to_parquet(temp, index=False)
    temp.replace(path)  # never leave a half-written table behind
    return path
