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
from flightdelay.config import Config, DEFAULT_CONFIG, REPO_ROOT, load_config
from flightdelay.features.build import features_path
from flightdelay.models.registry import MODEL_NAMES
from flightdelay.test_run import best_cv_model, check_cv_coverage


def load_settings(tuned_dir: Path, models: list[str], checkpoint: float) -> dict[str, dict]:
    settings = {}
    for model in models:
        path = tuned_dir / f"{model}_T{checkpoint:g}h.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing tuned settings {path}. Run tuning at T-{checkpoint:g}h first.")
        settings[model] = json.loads(path.read_text(encoding="utf-8"))
    return settings


def select_curve_model(cfg: Config, checkpoint: float) -> str:
    """Select the model by mean development PR-AUC at the settings checkpoint."""
    path = cfg.paths["reports"] / "tables" / "cv_raw.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing development CV results {path}. Run CV at T-{checkpoint:g}h "
            "or select models explicitly with --model or --all-models."
        )
    cv = pd.read_csv(path)
    check_cv_coverage(cv, MODEL_NAMES, [checkpoint], len(cfg.val_months), cfg.seeds)
    return best_cv_model(cv, checkpoint, MODEL_NAMES)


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
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", choices=MODEL_NAMES, action="append",
                           help="Select a model for the requested analyses, repeatable.")
    selection.add_argument("--all-models", action="store_true",
                           help="Include every model in the lead-time curve.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tuned-dir", type=Path, default=REPO_ROOT / "configs" / "tuned")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-checkpoint", type=float,
                        help="Use settings tuned at this benchmark checkpoint throughout the time curve.")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    run_ladder = args.analysis in ("all", "ladder")
    run_curve = args.analysis in ("all", "time-curve")
    models = list(dict.fromkeys(args.model or MODEL_NAMES))
    anchor = cfg.checkpoint_hours[0] if args.reference_checkpoint is None else args.reference_checkpoint
    if run_curve and anchor not in cfg.checkpoint_hours:
        parser.error("--reference-checkpoint must be one of the configured benchmark checkpoints")

    ladder_hours = cfg.checkpoint_hours if run_ladder else ()
    curve_hours = cfg.time_curve_hours if run_curve else ()
    feature_files = [features_path(cfg, h) for h in dict.fromkeys((*ladder_hours, *curve_hours))]
    missing = [str(path) for path in feature_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing feature tables. Run the feature build for these checkpoints first:\n"
                                + "\n".join(missing))

    ladder_settings = {h: load_settings(args.tuned_dir, models, h) for h in ladder_hours}
    curve_settings = {}
    if run_curve:
        curve_models = models if args.model or args.all_models else [select_curve_model(cfg, anchor)]
        if anchor in ladder_settings:
            curve_settings = {model: ladder_settings[anchor][model] for model in curve_models}
        else:
            curve_settings = load_settings(args.tuned_dir, curve_models, anchor)

    output = args.output_dir or cfg.paths["reports"] / "analysis"
    output.mkdir(parents=True, exist_ok=True)

    if run_ladder:
        runs = pd.concat([
            information_ladder(cfg, h, settings) for h, settings in ladder_settings.items()
        ], ignore_index=True)
        summary = write_tables(runs, ["checkpoint", "model", "n_groups", "added_group"], output / "ladder")
        for checkpoint, group in summary.groupby("checkpoint", sort=False):
            plot_scores(group, "n_groups", range(1, 6), [f"G{k}" for k in range(1, 6)],
                        "Last feature group added (cumulative)", f"Feature ladder at T-{checkpoint:g}h",
                        output / f"ladder_T{checkpoint:g}h.png")

    if curve_settings:
        runs = time_curve(cfg, curve_settings, reference_checkpoint=anchor)
        summary = write_tables(runs, ["checkpoint", "model", "settings_checkpoint"], output / "time_curve")
        plot_scores(summary, "checkpoint", cfg.time_curve_hours,
                    [f"{h:g}h" if h >= 1 else f"{h * 60:g}min" for h in cfg.time_curve_hours],
                    "Time before scheduled departure", "Validation performance by lead time",
                    output / "time_curve.png")

    print(f"Wrote validation analysis reports to {output}")


if __name__ == "__main__":
    main()
