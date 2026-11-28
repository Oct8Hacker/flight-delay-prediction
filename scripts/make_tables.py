"""Build the report's results tables from the CV and test outputs.

    python scripts/make_tables.py

Reads ``reports/tables/cv_raw.csv`` (Task 12) and, if the test run has happened,
``reports/test/test_metrics.csv`` + ``reports/test/LOCK`` (Task 13). Writes
``reports/tables/results_{cv,test}.{csv,md,tex}``. The LaTeX uses ``booktabs``.
"""
from __future__ import annotations

import json

import pandas as pd

from flightdelay.config import load_config
from flightdelay.tables import test_header, write_tables


def main() -> None:
    cfg = load_config()
    tables = cfg.paths["reports"] / "tables"
    test_dir = cfg.paths["reports"] / "test"

    cv_path = tables / "cv_raw.csv"
    if not cv_path.exists():
        raise SystemExit(f"{cv_path} not found: run scripts/run_cv.py first")
    cv = pd.read_csv(cv_path)
    n = cv.groupby(["model", "checkpoint"]).size()
    write_tables(cv, tables / "results_cv",
                 header=f"Validation (rolling-origin): mean ± std over folds × seeds ({n.min()}-{n.max()} runs per cell)")
    print(f"wrote {tables / 'results_cv'}.{{csv,md,tex}}")

    metrics_path, lock_path = test_dir / "test_metrics.csv", test_dir / "LOCK"
    if metrics_path.exists() and lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("status") != "complete":
            raise SystemExit(f"{lock_path} says the test run did not complete")
        write_tables(pd.read_csv(metrics_path), tables / "results_test",
                     header=test_header(lock) + "; mean ± std over seeds")
        print(f"wrote {tables / 'results_test'}.{{csv,md,tex}}")
    else:
        print("no completed test run yet: skipped results_test")


if __name__ == "__main__":
    main()
