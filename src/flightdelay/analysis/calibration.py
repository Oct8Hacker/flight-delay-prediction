"""Compare predicted delay probabilities with observed delay frequencies."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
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


def write_calibration_reports(predictions: pd.DataFrame, checkpoint: float, out_dir: Path) -> None:
    """Write each model's curve and score for its seed-averaged probabilities."""
    model_columns: dict[str, list[str]] = {}
    for column in predictions.columns:
        match = re.fullmatch(r"p_(.+)_s\d+", column)
        if match:
            model_columns.setdefault(match[1], []).append(column)
    if not model_columns:
        raise ValueError("Expected model probabilities in p_<model>_s<seed> columns")

    reports = []
    for model, columns in model_columns.items():
        probabilities = predictions[columns].mean(axis=1, skipna=False)
        bins, brier = calibration_report(predictions["late"], probabilities)
        reports.append(bins.assign(model=model, checkpoint=checkpoint, brier=brier))
    report = pd.concat(reports, ignore_index=True)

    stem = f"calibration_T{checkpoint:g}h"
    report.to_csv(out_dir / f"{stem}.csv", index=False)
    _plot_reliability(report, checkpoint, out_dir / f"{stem}.png")


def _plot_reliability(report: pd.DataFrame, checkpoint: float, path: Path) -> None:
    """Use the same probability axes for every model at this checkpoint."""
    groups = report.groupby("model", sort=False)
    columns = min(3, len(groups))
    rows = (len(groups) + columns - 1) // columns
    figure = Figure(figsize=(3.35 * columns, 2.85 * rows + 0.45), layout="constrained")
    axes = figure.subplots(rows, columns, squeeze=False, sharex=True, sharey=True).ravel()
    for axis, (model, bins) in zip(axes, groups):
        axis.plot([0, 1], [0, 1], color="0.55", linestyle="--", linewidth=1)
        axis.plot(bins["mean_prediction"], bins["observed_rate"], color="#1768a6", marker="o")
        axis.set(xlim=(0, 1), ylim=(0, 1), title=f"{model} · Brier {bins['brier'].iat[0]:.4f}")
        axis.grid(alpha=0.18)
    for axis in axes[len(groups):]:
        axis.set_visible(False)
    figure.suptitle(f"Delay probability calibration · {checkpoint:g}h before departure")
    figure.supxlabel("Mean predicted probability of delay")
    figure.supylabel("Observed fraction of flights delayed")
    figure.savefig(path, dpi=150)
