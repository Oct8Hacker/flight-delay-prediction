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

def run_cv(name, df, splits, params, seeds, feature_cols, *, checkpoint=None):
    """Fit a fresh pipeline per positional fold and seed; use an explicit checkpoint or the frame attribute.

    An unlabeled input yields an unlabeled result. Benchmark callers loading a
    checkpoint-specific file should pass its horizon explicitly.
    """
    from time import perf_counter

    import pandas as pd

    from flightdelay.models.registry import build_model

    if checkpoint is None:
        checkpoint = df.attrs.get("checkpoint")
    if set(feature_cols) & {"flight_id", "sched_dep_utc", "origin", "late", "dep_delay_min"}:
        raise ValueError("Only predictor columns can be passed to the model")
    rows = []
    for fold, (train, valid) in enumerate(splits.folds):
        training = df.iloc[train]
        validation = df.iloc[valid]
        for seed in seeds:
            estimator = build_model(name, params, seed)
            start = perf_counter()
            estimator.fit(training[feature_cols], training["late"])
            elapsed = perf_counter() - start
            probabilities = estimator.predict_proba(validation[feature_cols])
            positive = probabilities[:, estimator.classes_ == 1].sum(axis=1)
            metrics = score(validation["late"], positive, validation["dep_delay_min"])
            rows.append(dict(model=name, checkpoint=checkpoint, fold=fold, seed=seed,
                             **metrics, fit_seconds=elapsed))
    return pd.DataFrame(rows)
