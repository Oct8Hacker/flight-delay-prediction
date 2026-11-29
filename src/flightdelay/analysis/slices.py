"""Measure ranking and probability errors by flight subgroup."""
from collections.abc import Sequence

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def slice_metrics(pred_df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Return one row per observed subgroup, including missing group values."""
    rows = []
    for dimension in by:
        for value, group in pred_df.groupby(dimension, observed=True, dropna=False, sort=False):
            y, p = group["late"], group["p"]
            n_late = int(y.sum())
            rows.append({
                "dimension": dimension,
                "value": value,
                "n_flights": len(group),
                "n_late": n_late,
                "late_rate": y.mean(),
                "mean_prediction": p.mean(),
                "roc_auc": roc_auc_score(y, p) if 0 < n_late < len(y) else None,
                "pr_auc": average_precision_score(y, p) if n_late else None,
                "brier": brier_score_loss(y, p, pos_label=1),
            })
    return pd.DataFrame(rows)
