"""Compare predicted delay probabilities with observed delay frequencies."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


def calibration_report(y, p) -> tuple[pd.DataFrame, float]:
    """Return the occupied equal-width probability bins and the Brier score.

    A bin is left-closed and right-open, except the last bin also includes 1.
    Each point uses the mean prediction in its bin instead of the bin midpoint.
    """
    outcomes = np.asarray(y)
    probabilities = np.asarray(p, dtype=float)
    if outcomes.ndim != 1 or outcomes.shape != probabilities.shape or not outcomes.size:
        raise ValueError("Expected equally sized, nonempty outcome and probability vectors")
    if not np.isin(outcomes, [0, 1]).all():
        raise ValueError("Expected binary outcomes encoded as 0 or 1")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Expected finite probabilities in [0, 1]")

    edges = np.arange(11) / 10
    indices = np.searchsorted(edges[1:-1], probabilities, side="right")
    flights = pd.DataFrame({"bin": indices, "prediction": probabilities, "late": outcomes})
    bins = flights.groupby("bin", as_index=False).agg(
        count=("late", "size"),
        mean_prediction=("prediction", "mean"),
        observed_rate=("late", "mean"),
    )
    bins.insert(1, "bin_lower", edges[bins["bin"]])
    bins.insert(2, "bin_upper", edges[bins["bin"] + 1])
    return bins, float(brier_score_loss(outcomes, probabilities, pos_label=1))
