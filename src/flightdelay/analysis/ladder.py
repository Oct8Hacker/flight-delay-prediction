"""Measure the incremental value of each feature group on development folds."""
from __future__ import annotations

import pandas as pd

from flightdelay.analysis.validation import (
    analysis_columns,
    evaluate_models,
    load_development,
    validation_splits,
)
from flightdelay.config import Config


def information_ladder(cfg: Config, checkpoint: float, settings: dict[str, dict]) -> pd.DataFrame:
    """Refit each applicable model as groups G1 through G5 are added cumulatively."""
    frame = load_development(cfg, checkpoint)
    splits = validation_splits(frame, cfg)
    groups = analysis_columns(frame, checkpoint)
    runs = []
    columns = []
    for n_groups, (group, added) in enumerate(groups.items(), start=1):
        columns.extend(added)
        applicable = {model: params for model, params in settings.items()
                      if n_groups >= 2 or model != "hist_rate"}
        if applicable:
            scores = evaluate_models(frame, splits, cfg, applicable, columns, checkpoint=checkpoint)
            runs.append(scores.assign(n_groups=n_groups, added_group=group))
    return pd.concat(runs, ignore_index=True)
