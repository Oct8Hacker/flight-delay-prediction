"""G5 checkpoint ablation: how much do the rotation (``g5_``) features add at each checkpoint?

For every checkpoint in the config (``checkpoint_hours`` + ``time_curve_hours``), build the
development feature table and train the same classifier with and without the ``g5_`` columns
for every rolling-origin fold and configured seed. Report ROC-AUC, PR-AUC and their paired
gains as mean ± sample standard deviation across folds and seeds.

What it shows: the value of aircraft-rotation information against lead time. The earlier
the checkpoint, the less of the aircraft's day has happened by T, so G5 has less to say. The
curve shows how quickly that value builds as departure approaches.

Protocol:
- ``flightdelay.split.make_splits`` supplies all development folds. Flight and schedule rows
  after ``dev_end`` and weather observations after ``dev_end`` are excluded before feature building.
- Each fold trains on the development rows before its training gap and validates on its
  configured month. Model fitting and category selection use only that fold's training rows.
- Each validation month and seed contributes one equally weighted pair of scores. The runs CSV
  records both scores separately with the validation month, split sizes and validation late rate.

The classifier sits behind ``fit_and_score`` so it can be replaced by the project's model
pipeline without touching the rest.

Usage::

    python -m scripts.analysis.g5_checkpoint_ablation               # real data in data/interim
    python -m scripts.analysis.g5_checkpoint_ablation --synthetic   # synthetic data, G3/G4 stand-ins

(run from the repo root; ``-m`` puts the root on the path, which ``--synthetic`` needs for
``tests.fixtures``.)
"""
from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from flightdelay.config import DEFAULT_CONFIG, REPO_ROOT, Config, load_config
from flightdelay.features.build import META_COLS, build_features
from flightdelay.split import make_splits

FitAndScore = Callable[[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, int], dict[str, float]]

METRICS = ("roc_auc", "pr_auc")
TABLES = REPO_ROOT / "reports" / "tables"
FIGURES = REPO_ROOT / "reports" / "figures"
NAME = "g5_checkpoint_ablation"


def checkpoints(cfg: Config) -> list[float]:
    """Every checkpoint the project uses, longest first (12, 6, 3, 1, 0.5)."""
    return sorted(set(cfg.checkpoint_hours) | set(cfg.time_curve_hours), reverse=True)


def feature_sets(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(all ``g1_``-``g5_`` features, the same without ``g5_``)."""
    feats = [c for c in df.columns if c[:3] in {"g1_", "g2_", "g3_", "g4_", "g5_"}]
    without = [c for c in feats if not c.startswith("g5_")]
    if len(without) == len(feats):
        raise ValueError("feature table has no g5_ columns")
    return feats, without


def fit_and_score(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame,
                  y_val: pd.Series, seed: int) -> dict[str, float]:
    """Fit a small fixed LightGBM on the training split only and score the validation split.

    Fixed hyperparameters and a fixed number of trees: nothing is tuned or early-stopped on
    validation. Categorical columns use LightGBM's native handling, with validation
    categories mapped onto the training categories (unseen values become missing).
    """
    from lightgbm import LGBMClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    if y_val.nunique() < 2:
        raise ValueError("validation split must contain both classes")
    X_train, X_val = X_train.copy(), X_val.copy()
    for c in X_train.select_dtypes("category"):
        X_train[c] = X_train[c].cat.remove_unused_categories()
        X_val[c] = pd.Categorical(X_val[c].astype(object), categories=X_train[c].cat.categories)
    model = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=seed, deterministic=True, force_row_wise=True, verbose=-1,
    )
    model.fit(X_train, y_train)
    p = model.predict_proba(X_val)[:, 1]
    return {"roc_auc": float(roc_auc_score(y_val, p)),
            "pr_auc": float(average_precision_score(y_val, p))}


def ablate_checkpoint(df: pd.DataFrame, checkpoint_h: float, seeds: Sequence[int], *,
                      cfg: Config, fit: FitAndScore = fit_and_score) -> pd.DataFrame:
    """One row per (validation month, seed, with/without G5) at this checkpoint."""
    splits = make_splits(df, cfg)
    if not len(splits.dev_idx):
        raise ValueError(f"no development rows ({cfg.window_start} <= sched_dep_utc <= {cfg.dev_end})")
    for month, (train_idx, val_idx) in zip(cfg.val_months, splits.folds, strict=True):
        if not len(train_idx) or not len(val_idx):
            raise ValueError(f"empty split: {len(train_idx)} train / {len(val_idx)} validation rows "
                             f"(validation month {month})")

    with_g5, without_g5 = feature_sets(df)
    rows = []
    for month, (train_idx, val_idx) in zip(cfg.val_months, splits.folds, strict=True):
        train, val = df.iloc[train_idx], df.iloc[val_idx]
        val_late_rate = float(val["late"].mean())
        for seed in seeds:
            for g5, cols in [(True, with_g5), (False, without_g5)]:
                scores = fit(train[cols], train["late"], val[cols], val["late"], seed)
                rows.append({"checkpoint_h": checkpoint_h, "val_month": month, "seed": seed,
                             "g5": g5, **scores, "n_train": len(train), "n_val": len(val),
                             "val_late_rate": val_late_rate})
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample standard deviation per checkpoint, paired by month and seed."""
    out = []
    for h, grp in runs.groupby("checkpoint_h"):
        keys = ["val_month", "seed"]
        w = grp.loc[grp["g5"]].set_index(keys).sort_index()
        wo = grp.loc[~grp["g5"]].set_index(keys).sort_index()
        if not w.index.is_unique or not wo.index.is_unique:
            raise ValueError(f"T-{h:g}h has duplicate runs for a validation month and seed")
        if not w.index.equals(wo.index):
            raise ValueError(f"T-{h:g}h has unmatched with-G5 and without-G5 runs")
        row = {"checkpoint_h": h, "n_folds": grp["val_month"].nunique(),
               "n_seeds": grp["seed"].nunique(), "n_pairs": len(w)}
        for m in METRICS:
            for name, s in [("with_g5", w[m]), ("without_g5", wo[m]), ("gain", w[m] - wo[m])]:
                row[f"{m}_{name}_mean"] = s.mean()
                row[f"{m}_{name}_std"] = s.std(ddof=1)
        out.append(row)
    return pd.DataFrame(out).sort_values("checkpoint_h", ascending=False, ignore_index=True)


def format_table(summary: pd.DataFrame) -> str:
    """Markdown table with mean ± std cells."""
    def cell(r, key, sign=""):
        return f"{r[key + '_mean']:{sign}.3f} ± {r[key + '_std']:.3f}"

    head = ("| T-h | ROC-AUC +G5 | ROC-AUC −G5 | ΔROC-AUC | PR-AUC +G5 | PR-AUC −G5 | ΔPR-AUC "
            "| Folds | Seeds | Paired runs |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['checkpoint_h']:g} | {cell(r, 'roc_auc_with_g5')} | {cell(r, 'roc_auc_without_g5')} "
            f"| {cell(r, 'roc_auc_gain', '+')} | {cell(r, 'pr_auc_with_g5')} "
            f"| {cell(r, 'pr_auc_without_g5')} | {cell(r, 'pr_auc_gain', '+')} "
            f"| {int(r['n_folds'])} | {int(r['n_seeds'])} | {int(r['n_pairs'])} |")
    return "\n".join(lines)


def plot_gain(summary: pd.DataFrame, path: Path, title_note: str = "") -> Path:
    """PR-AUC gain from G5 (mean ± std across folds and seeds) against checkpoint hours."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, blue = "#191919", "#666666", "#e5e5e5", "#257de0"
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    x = summary["checkpoint_h"].to_numpy(float)
    y = summary["pr_auc_gain_mean"].to_numpy(float)
    e = summary["pr_auc_gain_std"].fillna(0).to_numpy(float)
    ax.axhline(0, color=ink2, linewidth=1)
    ax.fill_between(x, y - e, y + e, color=blue, alpha=0.15, linewidth=0)
    ax.plot(x, y, color=blue, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2)
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:+.3f}", (xi, yi), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color=ink)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.minorticks_off()
    ax.invert_xaxis()  # time runs toward departure, left to right
    ax.set_xlabel("Checkpoint: hours before scheduled departure", color=ink2)
    ax.set_ylabel("PR-AUC gain from G5 (with − without)", color=ink2)
    ax.set_title("PR-AUC gain from G5 (mean ± std across folds and seeds)"
                 + (f"\n{title_note}" if title_note else ""), fontsize=10, color=ink, loc="left")
    ax.grid(axis="y", color=grid, linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def run(flights: pd.DataFrame, weather: pd.DataFrame, cfg: Config, *, tz: Mapping[str, str],
        schedule: pd.DataFrame | None = None, target_airports: Sequence[str] | None = None,
        seeds: Sequence[int] | None = None, hours: Sequence[float] | None = None,
        fit: FitAndScore = fit_and_score
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary per checkpoint, raw per-fold and per-seed runs)."""
    flights = flights.loc[flights["sched_dep_utc"].between(cfg.window_start, cfg.dev_end)]
    weather = weather.loc[weather["obs_utc"].le(cfg.dev_end)]
    if schedule is not None:
        schedule = schedule.loc[schedule["sched_dep_utc"].le(cfg.dev_end)]
    seeds = list(cfg.seeds if seeds is None else seeds)
    parts = []
    for h in hours or checkpoints(cfg):
        df = build_features(flights, weather, cfg, h, tz=tz, schedule=schedule,
                            target_airports=target_airports)
        logging.info("T-%gh: %d target flights x %d columns", h, len(df), df.shape[1])
        parts.append(ablate_checkpoint(df, h, seeds, cfg=cfg, fit=fit))
    runs = pd.concat(parts, ignore_index=True)
    return summarize(runs), runs


def save(summary: pd.DataFrame, csv_path: Path, png_path: Path, title_note: str = ""
         ) -> tuple[Path, Path]:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(csv_path, index=False, float_format="%.6f")
    return csv_path, plot_gain(summary, png_path, title_note)


def _real_inputs(cfg: Config):
    from flightdelay.data.airports import load_airports

    interim = cfg.paths["interim"]
    sched = interim / "schedule.parquet"
    if not sched.is_file():
        raise FileNotFoundError(f"{sched} is missing: run `python scripts/build_dataset.py --stage clean` first")
    flights = pd.read_parquet(interim / "flights.parquet", filters=[
        ("sched_dep_utc", ">=", cfg.window_start), ("sched_dep_utc", "<=", cfg.dev_end),
    ])
    weather = pd.read_parquet(interim / "weather.parquet", filters=[
        ("obs_utc", "<=", cfg.dev_end),
    ])
    schedule = pd.read_parquet(sched, filters=[("sched_dep_utc", "<=", cfg.dev_end)])
    airports = load_airports(cfg)
    return flights, weather, dict(zip(airports["iata"], airports["tz"])), schedule, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--synthetic", action="store_true",
                        help="Synthetic flights/weather with the G3/G4 test stand-ins (pipeline check only)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)

    if args.synthetic:
        import pytest  # dev dependency; only for registering the stand-in builders

        from tests.fixtures.stub_builders import install_stubs
        from tests.fixtures.synthetic import _AIRPORTS, make_synthetic_flights, make_synthetic_weather

        first = pd.Timestamp(cfg.val_months[0])
        start = first - pd.Timedelta(days=cfg.fold_gap_days + 14)
        end = pd.Timestamp(cfg.val_months[-1]) + pd.offsets.MonthBegin()
        flights = make_synthetic_flights(start=str(start.date()), n_days=(end - start).days,
                                         n_airports=6, n_tails=12)
        weather = make_synthetic_weather(flights)
        suffix, note = "_synthetic", "SYNTHETIC data, G3/G4 stand-ins: pipeline check, not a result"
        with pytest.MonkeyPatch.context() as mp:
            install_stubs(mp)
            summary, runs = run(flights, weather, cfg, tz=_AIRPORTS, target_airports=["ATL", "ORD", "DEN"])
    else:
        flights, weather, tz, schedule, targets = _real_inputs(cfg)
        suffix, note = "", ""
        summary, runs = run(flights, weather, cfg, tz=tz, schedule=schedule, target_airports=targets)

    csv, png = save(summary, TABLES / f"{NAME}{suffix}.csv", FIGURES / f"{NAME}{suffix}.png", note)
    runs.to_csv(TABLES / f"{NAME}{suffix}_runs.csv", index=False, float_format="%.6f")
    print(format_table(summary))
    logging.info("Saved %s, %s and the per-fold and per-seed runs", csv, png)


if __name__ == "__main__":
    main()
