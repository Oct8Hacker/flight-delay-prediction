"""Build the report's results tables from the CV and test outputs.

    python scripts/make_tables.py

Reads ``reports/tables/cv_raw.csv`` (Task 12) and, if the test run has happened,
``reports/test/test_metrics.csv`` + ``reports/test/LOCK`` (Task 13). Writes
``reports/tables/results_{cv,test}.{csv,md,tex}`` (LaTeX uses ``booktabs``).

Coverage is checked first: every registered model × configured checkpoint must have every
fold × seed (CV) or every seed (test). If anything is missing the tables are written as
``results_*_provisional.*`` with the missing groups in the header, never under the final names.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from flightdelay.config import load_config
from flightdelay.models.registry import MODEL_NAMES
from flightdelay.tables import coverage_gaps, test_header, write_tables


def _write(runs: pd.DataFrame, stem: Path, header: str, gaps: list[str]) -> None:
    if gaps:
        stem = stem.with_name(stem.name + "_provisional")
        header = f"PROVISIONAL (incomplete runs: {'; '.join(gaps)}). " + header
        print("incomplete coverage:\n  " + "\n  ".join(gaps))
    write_tables(runs, stem, header=header)
    print(f"wrote {stem}.{{csv,md,tex}}")


def main() -> None:
    cfg = load_config()
    tables = cfg.paths["reports"] / "tables"
    test_dir = cfg.paths["reports"] / "test"

    cv_path = tables / "cv_raw.csv"
    if not cv_path.exists():
        raise SystemExit(f"{cv_path} not found: run scripts/run_cv.py first")
    cv = pd.read_csv(cv_path)
    folds = range(len(cfg.val_months))
    gaps = coverage_gaps(cv, MODEL_NAMES, cfg.checkpoint_hours, folds, cfg.seeds)
    _write(cv, tables / "results_cv", gaps=gaps,
           header=f"Validation (rolling-origin): mean ± std over {len(folds)} folds × {len(cfg.seeds)} seeds")

    metrics_path, lock_path = test_dir / "test_metrics.csv", test_dir / "LOCK"
    if metrics_path.exists() and lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("status") != "complete":
            raise SystemExit(f"{lock_path} says the test run did not complete")
        metrics = pd.read_csv(metrics_path)
        gaps = coverage_gaps(metrics, MODEL_NAMES, cfg.checkpoint_hours, None, cfg.seeds)
        _write(metrics, tables / "results_test", gaps=gaps,
               header=test_header(lock) + f"; mean ± std over {len(cfg.seeds)} seeds")
    else:
        print("no completed test run yet: skipped results_test")


if __name__ == "__main__":
    main()
