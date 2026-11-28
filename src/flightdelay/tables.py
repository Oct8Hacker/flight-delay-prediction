"""Results tables for the report: mean ± std per model × checkpoint × metric, best value in bold.

CV tables average over 4 folds × 3 seeds; the test table averages over the 3 seeds of the one
test run. The spread is the sample standard deviation (ddof=1), so it shows how much a score moves
between months and seeds, which is what "a well-defended result" needs next to the mean.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# report order: baselines, required models, then boosting; unknown models are appended
MODEL_ORDER = ["majority", "hist_rate", "decision_tree", "random_forest", "logreg", "pca_logreg",
               "adaboost", "sklearn_gb", "xgboost", "lightgbm", "catboost"]
METRICS = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "brier": "Brier", "dmc_at_10": "DMC@10"}
LOWER_IS_BETTER = {"brier"}
DIGITS = 4


def _label(h) -> str:
    return f"T-{float(h):g}h"


def results_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Wide table: index = model, columns = (checkpoint label, metric, mean|std)."""
    long = (runs.melt(id_vars=["model", "checkpoint"], value_vars=list(METRICS), var_name="metric")
                .groupby(["model", "checkpoint", "metric"], sort=False)["value"]
                .agg(mean="mean", std=lambda v: v.std(ddof=1)))  # NaN with < 2 runs: spread not measured
    long = long.reset_index()
    checkpoints = sorted(long["checkpoint"].unique(), key=float, reverse=True)
    models = [m for m in MODEL_ORDER if m in set(long["model"])]
    models += sorted(set(long["model"]) - set(models))

    cols = pd.MultiIndex.from_tuples(
        [(_label(h), m, s) for h in checkpoints for m in METRICS for s in ("mean", "std")])
    table = pd.DataFrame(index=pd.Index(models, name="model"), columns=cols, dtype=float)
    for r in long.itertuples():
        table.loc[r.model, (_label(r.checkpoint), r.metric, "mean")] = r.mean
        table.loc[r.model, (_label(r.checkpoint), r.metric, "std")] = r.std
    return table


def _cells(table: pd.DataFrame, bold: tuple[str, str], pm: str) -> tuple[list[tuple[str, str]], list[list[str]]]:
    heads = list(dict.fromkeys((c, m) for c, m, _ in table.columns))
    body = []
    best = {}
    for c, m in heads:
        means = table[(c, m, "mean")]
        top = means.min() if m in LOWER_IS_BETTER else means.max()
        best[c, m] = f"{top:.{DIGITS}f}"  # display-tie policy: bold every cell that SHOWS the best value
    for model in table.index:
        row = []
        for c, m in heads:
            mean, std = table.loc[model, (c, m, "mean")], table.loc[model, (c, m, "std")]
            if np.isnan(mean):
                row.append("—")
                continue
            shown = f"{mean:.{DIGITS}f}"
            text = shown + pm + ("n/a" if np.isnan(std) else f"{std:.{DIGITS}f}")
            row.append(f"{bold[0]}{text}{bold[1]}" if shown == best[c, m] else text)
        body.append(row)
    return heads, body


def to_markdown(table: pd.DataFrame) -> str:
    heads, body = _cells(table, ("**", "**"), " ± ")
    lines = ["| model | " + " | ".join(f"{c} {METRICS[m]}" for c, m in heads) + " |",
             "|---|" + "---:|" * len(heads)]
    lines += [f"| {model} | " + " | ".join(row) + " |" for model, row in zip(table.index, body)]
    return "\n".join(lines) + "\n"


def to_latex(table: pd.DataFrame, caption: str = "") -> str:
    heads, body = _cells(table, ("\\textbf{", "}"), " $\\pm$ ")
    esc = lambda s: str(s).replace("_", "\\_")  # noqa: E731
    checkpoints = list(dict.fromkeys(c for c, _ in heads))
    per = len(METRICS)
    out = ["\\begin{table}[ht]", "\\centering", "\\small",
           "\\begin{tabular}{l" + "r" * len(heads) + "}", "\\toprule",
           " & " + " & ".join(f"\\multicolumn{{{per}}}{{c}}{{{c}}}" for c in checkpoints) + " \\\\",
           "model & " + " & ".join(METRICS[m] for _, m in heads) + " \\\\", "\\midrule"]
    out += [f"{esc(model)} & " + " & ".join(row) + " \\\\" for model, row in zip(table.index, body)]
    out += ["\\bottomrule", "\\end{tabular}"]
    if caption:
        out.append(f"\\caption{{{esc(caption)}}}")
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def write_tables(runs: pd.DataFrame, stem: Path, header: str = "") -> pd.DataFrame:
    """Write ``stem.{csv,md,tex}``; the CSV is long (model, checkpoint, metric, mean, std)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    table = results_table(runs)
    long = table.stack(level=[0, 1], future_stack=True).reset_index()
    long.columns = ["model", "checkpoint", "metric", "mean", "std"]
    long.to_csv(stem.with_suffix(".csv"), index=False)
    md = to_markdown(table)
    stem.with_suffix(".md").write_text((header + "\n\n" if header else "") + md, encoding="utf-8")
    stem.with_suffix(".tex").write_text(to_latex(table, caption=header), encoding="utf-8")
    return table


def coverage_gaps(runs: pd.DataFrame, models, checkpoints, folds, seeds) -> list[str]:
    """``"model T-h: got/expected runs"`` for every model × checkpoint without full coverage.

    ``folds`` is None for test metrics (one run per seed). Duplicated runs do not count twice.
    """
    keys = ["fold", "seed"] if folds is not None else ["seed"]
    expected = len(list(seeds)) * (len(list(folds)) if folds is not None else 1)
    want_seeds, want_folds = set(seeds), set(folds) if folds is not None else None
    gaps = []
    for m in models:
        for h in checkpoints:
            got = runs[(runs["model"] == m) & (runs["checkpoint"].astype(float) == float(h))]
            got = got[got["seed"].isin(want_seeds)]
            if want_folds is not None:
                got = got[got["fold"].isin(want_folds)]
            n = len(got.drop_duplicates(keys))
            if n < expected:
                gaps.append(f"{m} {_label(h)}: {n}/{expected} runs")
    return gaps


def test_header(lock: dict) -> str:
    """Header for the test table from ``reports/test/LOCK``: test start date and flight counts."""
    start = str(lock["test_start"])[:10]
    end = str(lock["test_end"])[:10]
    counts = ", ".join(f"{_label(h)}: {int(n):,}" for h, n in
                       sorted(lock["n_test"].items(), key=lambda kv: float(kv[0]), reverse=True))
    return f"Test period {start} to {end} (scored once); test flights {counts}"


test_header.__test__ = False  # not a pytest test despite the name
