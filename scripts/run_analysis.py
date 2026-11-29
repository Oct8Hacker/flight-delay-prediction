"""Run the feature ladder and lead-time comparison on development validation folds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from flightdelay.analysis.ladder import information_ladder
from flightdelay.analysis.time_curve import time_curve
from flightdelay.config import DEFAULT_CONFIG, REPO_ROOT, load_config
from flightdelay.models.registry import MODEL_NAMES


def load_settings(tuned_dir: Path, models: list[str], checkpoint: float) -> dict[str, dict]:
    settings = {}
    for model in models:
        path = tuned_dir / f"{model}_T{checkpoint:g}h.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing tuned settings {path}. Run tuning at T-{checkpoint:g}h first.")
        settings[model] = json.loads(path.read_text(encoding="utf-8"))
    return settings


def write_tables(runs: pd.DataFrame, keys: list[str], stem: Path) -> pd.DataFrame:
    summary = runs.groupby(keys, as_index=False, sort=False).agg(
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
        pr_auc_mean=("pr_auc", "mean"),
        pr_auc_std=("pr_auc", "std"),
        runs=("seed", "size"),
    )
    runs.to_csv(stem.parent / f"{stem.name}_cv.csv", index=False)
    summary.to_csv(stem.parent / f"{stem.name}_summary.csv", index=False)
    return summary


def plot_scores(summary, dimension, values, labels, xlabel, title, path):
    """Give each model the same metric axes and show spread across folds and seeds."""
    groups = summary.groupby("model", sort=False)
    columns = min(3, len(groups))
    rows = (len(groups) + columns - 1) // columns
    figure = Figure(figsize=(3.6 * columns, 2.65 * rows + 0.8), layout="constrained")
    axes = figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False).ravel()
    x = np.arange(len(values))
    for axis, (model, scores) in zip(axes, groups):
        scores = scores.set_index(dimension).reindex(values)
        for metric, label, color in (("roc_auc", "ROC-AUC", "tab:blue"),
                                     ("pr_auc", "PR-AUC", "tab:orange")):
            mean = scores[f"{metric}_mean"].to_numpy()
            spread = scores[f"{metric}_std"].to_numpy()
            axis.plot(x, mean, marker="o", label=label, color=color)
            axis.fill_between(x, np.clip(mean - spread, 0, 1), np.clip(mean + spread, 0, 1),
                              color=color, alpha=0.15)
        axis.set(title=model, ylim=(0, 1), xticks=x, xticklabels=labels)
        axis.tick_params(labelbottom=True)
        axis.grid(axis="y", alpha=0.2)
    for axis in axes[len(groups):]:
        axis.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right")
    figure.suptitle(title)
    figure.supxlabel(xlabel)
    figure.supylabel("Validation score")
    figure.savefig(path, dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", choices=("all", "ladder", "time-curve"), default="all")
    parser.add_argument("--model", choices=MODEL_NAMES, action="append",
                        help="Select a model, repeatable. All models run by default.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tuned-dir", type=Path, default=REPO_ROOT / "configs" / "tuned")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-checkpoint", type=float,
                        help="Use settings tuned at this benchmark checkpoint throughout the time curve.")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    models = list(dict.fromkeys(args.model or MODEL_NAMES))
    anchor = cfg.checkpoint_hours[0] if args.reference_checkpoint is None else args.reference_checkpoint
    if args.analysis != "ladder" and anchor not in cfg.checkpoint_hours:
        parser.error("--reference-checkpoint must be one of the configured benchmark checkpoints")

    output = args.output_dir or cfg.paths["reports"] / "analysis"
    output.mkdir(parents=True, exist_ok=True)

    if args.analysis in ("all", "ladder"):
        runs = pd.concat([
            information_ladder(cfg, h, load_settings(args.tuned_dir, models, h))
            for h in cfg.checkpoint_hours
        ], ignore_index=True)
        summary = write_tables(runs, ["checkpoint", "model", "n_groups", "added_group"], output / "ladder")
        for checkpoint, group in summary.groupby("checkpoint", sort=False):
            plot_scores(group, "n_groups", range(1, 6), [f"G{k}" for k in range(1, 6)],
                        "Last feature group added (cumulative)", f"Feature ladder at T-{checkpoint:g}h",
                        output / f"ladder_T{checkpoint:g}h.png")

    if args.analysis in ("all", "time-curve"):
        runs = time_curve(cfg, load_settings(args.tuned_dir, models, anchor), reference_checkpoint=anchor)
        summary = write_tables(runs, ["checkpoint", "model", "settings_checkpoint"], output / "time_curve")
        plot_scores(summary, "checkpoint", cfg.time_curve_hours,
                    [f"{h:g}h" if h >= 1 else f"{h * 60:g}min" for h in cfg.time_curve_hours],
                    "Time before scheduled departure", "Validation performance by lead time",
                    output / "time_curve.png")

    print(f"Wrote validation analysis reports to {output}")


if __name__ == "__main__":
    main()
