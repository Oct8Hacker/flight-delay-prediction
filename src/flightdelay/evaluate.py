"""Development metrics consume validation predictions only after the estimator is fitted."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def score(y, p, delay_min):
    """Split tied scores at the top-decile boundary proportionally to avoid row-order bias."""
    p = np.asarray(p, dtype=float)
    minutes = np.maximum(np.asarray(delay_min, dtype=float), 0)
    if p.ndim != 1 or minutes.shape != p.shape or len(y) != len(p) or not len(p):
        raise ValueError("Expected equally sized, nonempty outcome, probability and delay vectors")
    k = int(np.ceil(len(p) / 10))
    boundary = np.partition(p, len(p) - k)[len(p) - k]
    above = p > boundary
    tied = p == boundary
    share = (k - above.sum()) / tied.sum()
    captured = minutes[above].sum() + share * minutes[tied].sum()
    return {
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "dmc_at_10": captured / minutes.sum() if minutes.sum() else np.nan,
    }
