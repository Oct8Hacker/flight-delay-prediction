"""Compare clean validation scores with scores that deliberately see a future arrival."""
import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure

from flightdelay.analysis.canary import leak_canary
from flightdelay.config import DEFAULT_CONFIG, load_config
from flightdelay.data.airports import load_airports
from flightdelay.models.registry import MODEL_NAMES
from flightdelay.test_run import TUNED_DIR, settings_path

CANARY_MODELS = [name for name in MODEL_NAMES if name not in {"majority", "hist_rate"}]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=float, help="Benchmark checkpoint in hours. Defaults to 6h.")
    parser.add_argument("--model", choices=CANARY_MODELS, default="lightgbm",
                        help="Choose a model that can use the added feature. Defaults to LightGBM.")
    parser.add_argument("--tuned-dir", type=Path, default=TUNED_DIR)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    checkpoint = cfg.checkpoint_hours[0] if args.checkpoint is None else args.checkpoint
    if checkpoint not in cfg.checkpoint_hours:
        parser.error("--checkpoint must be one of the configured benchmark checkpoints")

    params = json.loads(settings_path(args.tuned_dir, args.model, checkpoint).read_text(encoding="utf-8"))
    airports = load_airports(cfg)
    tz = dict(zip(airports["iata"], airports["tz"]))
    runs = leak_canary(cfg, checkpoint, args.model, params, tz=tz)
    output = cfg.paths["reports"] / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    stem = f"canary_{args.model}_T{checkpoint:g}h"
    runs.to_csv(output / f"{stem}_cv.csv", index=False)

    metrics = ["roc_auc", "pr_auc"]
    summary = runs.groupby("variant", sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(output / f"{stem}_summary.csv")

    figure = Figure(figsize=(6.6, 3.8), layout="constrained")
    axis = figure.subplots()
    styles = [("clean", "Clean checkpoint", "#1768a6", -0.18),
              ("future_arrival", "With future arrival delay", "#b6522f", 0.18)]
    for variant, label, color, shift in styles:
        scores = summary.loc[variant, ["roc_auc_mean", "pr_auc_mean"]]
        axis.bar([shift, 1 + shift], scores, width=0.36, label=label, color=color)
    axis.set(xticks=[0, 1], xticklabels=["ROC-AUC", "PR-AUC"], ylim=(0, 1),
             ylabel="Mean validation score", title=f"Leakage check · {args.model} at T-{checkpoint:g}h")
    axis.legend()
    figure.savefig(output / f"{stem}.png", dpi=150)
    print(f"Saved validation-only leakage results to {output}")


if __name__ == "__main__":
    main()
