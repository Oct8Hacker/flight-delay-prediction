"""Development-only diagnostic that deliberately reveals a future aircraft arrival."""
from collections.abc import Mapping

import pandas as pd

from flightdelay.analysis.validation import analysis_columns, evaluate_models, load_development, validation_splits
from flightdelay.config import Config
from flightdelay.features.rotation import build_g5_rotation

CANARY_COLUMN = "canary_prev_arr_delay_unmasked"
SCHEDULE_COLUMNS = [
    "flight_id", "tail", "origin", "dest", "flight_num", "sched_dep_utc", "sched_arr_utc",
    "actual_dep_utc", "actual_arr_utc",
]


def previous_arrival_canary(
    targets: pd.DataFrame, schedule: pd.DataFrame, cfg: Config, *, checkpoint: float,
    tz: Mapping[str, str],
) -> pd.DataFrame:
    """Reuse G5's previous-leg lookup and reveal its arrival through dev_end."""
    scheduled = targets["sched_dep_utc"]
    if not scheduled.between(cfg.window_start, cfg.dev_end).all():
        raise ValueError("The leakage diagnostic accepts only development flights.")
    real_checkpoint = scheduled - pd.Timedelta(hours=checkpoint)
    end_of_development = pd.Series(cfg.dev_end, index=targets.index)
    rotation = build_g5_rotation(targets, None, end_of_development, schedule=schedule,
                                 tz=tz, max_gap_h=cfg.rotation_max_gap_h)
    return pd.DataFrame({
        CANARY_COLUMN: rotation["g5_prev_arr_delay"],
        "future_arrival": rotation["asof__g5_prev_arr_delay"].gt(real_checkpoint),
    })


def leak_canary(
    cfg: Config, checkpoint: float, model: str, params: dict, *, tz: Mapping[str, str],
) -> pd.DataFrame:
    """Refit clean and intentionally leaky variants on the same development folds."""
    frame = load_development(cfg, checkpoint)
    splits = validation_splits(frame, cfg)
    columns = [column for group in analysis_columns(frame, checkpoint).values() for column in group]
    schedule = pd.read_parquet(
        cfg.paths["interim"] / "schedule.parquet", columns=SCHEDULE_COLUMNS,
        filters=[("sched_dep_utc", ">=", cfg.window_start), ("sched_dep_utc", "<=", cfg.dev_end)],
    )
    indexed = schedule.set_index("flight_id")
    if not indexed.index.is_unique:
        raise ValueError("Expected unique flight IDs in the development schedule.")
    targets = indexed.reindex(frame.index)
    if not targets["sched_dep_utc"].equals(frame["sched_dep_utc"]):
        raise ValueError(f"Development flight IDs or scheduled times differ at T-{checkpoint:g}h.")
    canary = previous_arrival_canary(targets, schedule, cfg, checkpoint=checkpoint, tz=tz)
    counts = {fold: int(canary["future_arrival"].iloc[valid].sum())
              for fold, (_, valid) in enumerate(splits.folds)}

    settings = {model: params}
    clean = evaluate_models(frame, splits, cfg, settings, columns, checkpoint=checkpoint)
    leaky = evaluate_models(frame.assign(**{CANARY_COLUMN: canary[CANARY_COLUMN]}),
                            splits, cfg, settings, [*columns, CANARY_COLUMN], checkpoint=checkpoint)
    runs = pd.concat([clean.assign(variant="clean"), leaky.assign(variant="future_arrival")],
                     ignore_index=True)
    return runs.assign(n_future_arrivals=runs["fold"].map(counts))
