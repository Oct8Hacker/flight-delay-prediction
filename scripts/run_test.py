"""Score the test period ONCE: refit tuned models on all dev data, write metrics + test analyses.

    python scripts/run_test.py            # every registered model, every configured checkpoint
    python scripts/run_test.py --force    # only if the team agreed to re-run (recorded in LOCK)

There is deliberately no model filter: a subset run would use up the holdout and pick the "best"
model from the subset. Subset runs are for tests (``run_test`` on synthetic data) only.

Run only after tuning/CV (Task 12) and the test-analysis code (Task 15) are merged.
The pre-declared test analyses are imported *before* the lock is claimed, so a missing module
stops the script without using up the one run.
"""
from __future__ import annotations

import argparse

import pandas as pd

from flightdelay.config import load_config
from flightdelay.models.registry import MODEL_NAMES
from flightdelay.test_run import run_test

SHAP_ROWS = 20_000


def make_analyses():
    """Task 15 analyses (calibration, weekly drift, slices, SHAP) bound to the test predictions."""
    from flightdelay.analysis.calibration import write_calibration_reports
    from flightdelay.analysis.explain import shap_summary
    from flightdelay.analysis.slices import slice_metrics

    def analyses(*, checkpoint, predictions, test, feature_cols, best_model, estimator, out_dir):
        h = f"{checkpoint:g}"
        write_calibration_reports(predictions, checkpoint, out_dir)

        pred = predictions.copy()
        utc = pred["sched_dep_utc"].dt.tz_localize(None)
        pred["week"] = utc.dt.to_period("W").astype(str)
        if "g1_hour_local" in pred:
            pred["hour_local"] = pred["g1_hour_local"]
        if "g1_carrier" in test:
            pred["carrier"] = test["g1_carrier"].array

        by = [c for c in ["week", "origin", "carrier", "hour_local", "g4_ts", "g4_snow", "g4_wx_missing"]
              if c in pred]
        slices = []
        for name in MODEL_NAMES:
            p_cols = predictions.filter(regex=rf"^p_{name}_s\d+$").columns
            if len(p_cols):
                pred["p"] = predictions[p_cols].mean(axis=1, skipna=False)
                slices.append(slice_metrics(pred, by=by).assign(model=name, checkpoint=checkpoint))
        pd.concat(slices, ignore_index=True).to_csv(out_dir / f"slices_T{h}h.csv", index=False)

        sample = test[feature_cols].sample(min(SHAP_ROWS, len(test)), random_state=0)
        shap_summary(estimator, sample, out_dir / f"shap_{best_model}_T{h}h.png")

    return analyses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-run even though LOCK exists")
    args = parser.parse_args(argv)
    analyses = make_analyses()  # fail here, before the lock, if Task 15 code is missing
    metrics = run_test(load_config(), MODEL_NAMES, force=args.force, analyses=analyses)
    summary = metrics.groupby(["checkpoint", "model"])[["roc_auc", "pr_auc"]].agg(["mean", "std"])
    with pd.option_context("display.width", 140):
        print(summary.round(4))


if __name__ == "__main__":
    main()
