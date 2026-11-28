"""G5 checkpoint ablation (scripts/analysis/g5_checkpoint_ablation.py).

The ablation trains the same classifier with and without the ``g5_`` columns at every
checkpoint and reports the gain. These tests pin down what makes the comparison fair:
the project's time split (latest rolling-origin fold, development rows only), identical feature sets apart from G5, fitting only on
the training split, and paired mean +/- std over seeds.
"""
import numpy as np
import pandas as pd
import pytest

from flightdelay.config import load_config
from flightdelay.split import make_splits
from scripts.analysis import g5_checkpoint_ablation as abl
from tests.fixtures.stub_builders import install_stubs
from tests.fixtures.synthetic import _AIRPORTS, make_synthetic_flights, make_synthetic_weather

TARGET_AIRPORTS = ["ATL", "ORD"]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _table(n=400, seed=0, start="2024-03-01", days=61):
    """A small feature table shaped like build_features output. The default spans March and
    April 2024, so the latest fold (validate on April) has training rows."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start, tz="UTC")
    sched = t0 + pd.to_timedelta(np.sort(rng.uniform(0, days * 24, n)), unit="h")
    g5 = rng.normal(size=n)
    df = pd.DataFrame({
        "flight_id": np.arange(n), "sched_dep_utc": sched, "origin": "ATL",
        "dep_delay_min": 0.0,
        "g1_carrier": pd.Categorical(rng.choice(["AA", "DL"], n)),
        "g1_distance": rng.normal(size=n),
        "g5_prev_dep_delay": g5, "g5_has_prev_leg": 1,
    })
    df["late"] = (g5 + rng.normal(scale=0.5, size=n) > 0.5).astype("int8")
    return df


# ---------------------------------------------------------------- checkpoints


def test_checkpoints_come_from_config(cfg):
    assert abl.checkpoints(cfg) == [12, 6, 3, 1, 0.5]


# ---------------------------------------------------------------- split and feature sets


def test_latest_fold_is_the_project_split_last_fold(cfg):
    df = _table().sample(frac=1, random_state=0)  # order must not depend on row order
    train, val = abl.latest_fold(df, cfg)
    train_idx, val_idx = make_splits(df, cfg).folds[-1]
    assert train.index.equals(df.index[train_idx]) and val.index.equals(df.index[val_idx])
    assert len(train) and len(val)
    month = pd.Timestamp(cfg.val_months[-1], tz="UTC")
    assert val["sched_dep_utc"].min() >= month
    assert val["sched_dep_utc"].max() < month + pd.offsets.MonthBegin()
    assert train["sched_dep_utc"].max() < month - pd.Timedelta(days=cfg.fold_gap_days)
    assert set(train["flight_id"]).isdisjoint(val["flight_id"])


def test_feature_sets_differ_by_exactly_g5():
    df = _table()
    with_g5, without_g5 = abl.feature_sets(df)
    assert set(with_g5) - set(without_g5) == {"g5_prev_dep_delay", "g5_has_prev_leg"}
    assert not any(c.startswith("g5_") for c in without_g5)
    assert "g1_carrier" in without_g5 and "g1_distance" in without_g5
    assert not set(with_g5) & set(abl.META_COLS)


def test_feature_sets_refuse_table_without_g5():
    with pytest.raises(ValueError, match="g5_"):
        abl.feature_sets(_table().drop(columns=["g5_prev_dep_delay", "g5_has_prev_leg"]))


# ---------------------------------------------------------------- the classifier


def test_fit_and_score_returns_both_metrics_in_range(cfg):
    df = _table()
    train, val = abl.latest_fold(df, cfg)
    cols, _ = abl.feature_sets(df)
    s = abl.fit_and_score(train[cols], train["late"], val[cols], val["late"], seed=0)
    assert set(s) == {"roc_auc", "pr_auc"}
    assert 0.5 < s["roc_auc"] <= 1 and 0 < s["pr_auc"] <= 1  # g5 column is informative


def test_fit_and_score_is_deterministic_per_seed(cfg):
    df = _table()
    train, val = abl.latest_fold(df, cfg)
    cols, _ = abl.feature_sets(df)
    args = (train[cols], train["late"], val[cols], val["late"])
    assert abl.fit_and_score(*args, seed=1) == abl.fit_and_score(*args, seed=1)


def test_fit_and_score_learns_nothing_from_validation():
    """x predicts y perfectly in validation but not at all in training. A model that only
    sees the training split cannot rank validation well."""
    rng = np.random.default_rng(0)
    n = 600
    X_tr = pd.DataFrame({"x": rng.normal(size=n)})
    y_tr = pd.Series(rng.integers(0, 2, n))
    X_va = pd.DataFrame({"x": rng.normal(size=n)})
    y_va = pd.Series((X_va["x"] > 0).astype(int))
    s = abl.fit_and_score(X_tr, y_tr, X_va, y_va, seed=0)
    assert s["roc_auc"] < 0.65


def test_fit_and_score_refuses_single_class_validation():
    X = pd.DataFrame({"x": np.arange(50.0)})
    with pytest.raises(ValueError, match="both classes"):
        abl.fit_and_score(X, pd.Series([0, 1] * 25), X, pd.Series([0] * 50), seed=0)


# ---------------------------------------------------------------- one checkpoint


def test_ablate_checkpoint_calls_fit_with_and_without_g5_per_seed(cfg):
    df = _table()
    calls = []

    def fake_fit(X_tr, y_tr, X_va, y_va, seed):
        calls.append((tuple(X_tr.columns), tuple(X_va.columns), seed, X_tr.index, X_va.index))
        return {"roc_auc": 0.6 + 0.1 * any(c.startswith("g5_") for c in X_tr), "pr_auc": 0.3}

    runs = abl.ablate_checkpoint(df, 6, seeds=[0, 1, 2], cfg=cfg, fit=fake_fit)
    assert len(calls) == 6
    assert sorted(c[2] for c in calls) == [0, 0, 1, 1, 2, 2]
    for tr_cols, va_cols, *_ in calls:
        assert tr_cols == va_cols
    col_sets = {c[0] for c in calls}
    assert len(col_sets) == 2
    # train rows strictly earlier than val rows, every call
    for *_, tr_idx, va_idx in calls:
        assert df.loc[tr_idx, "sched_dep_utc"].max() < df.loc[va_idx, "sched_dep_utc"].min()
    assert list(runs.columns[:3]) == ["checkpoint_h", "seed", "g5"]
    assert len(runs) == 6 and set(runs["g5"]) == {True, False}
    assert set(runs["checkpoint_h"]) == {6}
    assert runs.loc[runs["g5"], "roc_auc"].eq(0.7).all()


# ---------------------------------------------------------------- development data only


def test_ablation_never_trains_or_validates_after_dev_end(cfg):
    # 2024-03-20 to 2024-05-20, across dev_end (2024-04-30 23:59:59Z), the gap day and into test
    df = _table(n=900, start="2024-03-20", days=61)
    test_rows = df["sched_dep_utc"] > cfg.dev_end
    assert test_rows.any() and (~test_rows).any()
    seen = []

    def spy(X_tr, y_tr, X_va, y_va, seed):
        seen.append((X_tr.index, X_va.index))
        return {"roc_auc": 0.5, "pr_auc": 0.5}

    runs = abl.ablate_checkpoint(df, 6, seeds=[0, 1], cfg=cfg, fit=spy)
    dev = df.loc[~test_rows]
    april = dev.index[dev["sched_dep_utc"] >= pd.Timestamp(cfg.val_months[-1], tz="UTC")]
    for tr_idx, va_idx in seen:
        used = df.loc[tr_idx.union(va_idx), "sched_dep_utc"]
        assert used.max() <= cfg.dev_end, "a training or validation row is after dev_end"
        # validation = every development row in the last validation month
        assert va_idx.sort_values().equals(april.sort_values())
        gap = df.loc[va_idx, "sched_dep_utc"].min() - df.loc[tr_idx, "sched_dep_utc"].max()
        assert gap > pd.Timedelta(days=cfg.fold_gap_days)
    assert runs["n_train"].iloc[0] + runs["n_val"].iloc[0] <= len(dev)


def test_ablation_refuses_a_table_with_no_development_rows(cfg):
    df = _table(start="2024-05-02", days=10)
    with pytest.raises(ValueError, match="development"):
        abl.ablate_checkpoint(df, 6, seeds=[0], cfg=cfg, fit=lambda *a: {})


# ---------------------------------------------------------------- summary


def test_summarize_reports_paired_mean_and_std():
    runs = pd.DataFrame({
        "checkpoint_h": [1] * 6,
        "seed": [0, 0, 1, 1, 2, 2],
        "g5": [True, False] * 3,
        "roc_auc": [0.80, 0.70, 0.82, 0.71, 0.84, 0.72],
        "pr_auc": [0.50, 0.40, 0.52, 0.40, 0.60, 0.40],
        "n_train": 100, "n_val": 20, "val_late_rate": 0.25,
    })
    s = abl.summarize(runs).iloc[0]
    assert s["checkpoint_h"] == 1
    assert s["roc_auc_with_g5_mean"] == pytest.approx(0.82)
    assert s["roc_auc_without_g5_mean"] == pytest.approx(0.71)
    assert s["roc_auc_gain_mean"] == pytest.approx(0.11)
    assert s["roc_auc_gain_std"] == pytest.approx(np.std([0.10, 0.11, 0.12], ddof=1))
    assert s["pr_auc_gain_mean"] == pytest.approx(np.mean([0.10, 0.12, 0.20]))
    assert s["pr_auc_gain_std"] == pytest.approx(np.std([0.10, 0.12, 0.20], ddof=1))
    assert s["pr_auc_without_g5_std"] == pytest.approx(0.0)
    assert s["n_seeds"] == 3
    assert s["n_train"] == 100 and s["n_val"] == 20


def test_summarize_orders_checkpoints_longest_first():
    rows = []
    for h in [0.5, 12, 6]:
        for seed in [0, 1]:
            for g5 in [True, False]:
                rows.append(dict(checkpoint_h=h, seed=seed, g5=g5, roc_auc=0.7, pr_auc=0.4,
                                 n_train=10, n_val=5, val_late_rate=0.2))
    assert abl.summarize(pd.DataFrame(rows))["checkpoint_h"].tolist() == [12, 6, 0.5]


def test_format_table_shows_mean_plus_minus_std():
    runs = pd.DataFrame({"checkpoint_h": [1] * 4, "seed": [0, 0, 1, 1], "g5": [True, False] * 2,
                         "roc_auc": [0.8, 0.7, 0.9, 0.7], "pr_auc": [0.5, 0.4, 0.5, 0.4],
                         "n_train": 1, "n_val": 1, "val_late_rate": 0.1})
    text = abl.format_table(abl.summarize(runs))
    assert "0.850 ± 0.071" in text  # ROC-AUC with G5
    assert "+0.150 ± 0.071" in text  # gain


# ---------------------------------------------------------------- end to end on synthetic data


def test_run_on_synthetic_data_writes_csv_and_plot(cfg, tmp_path, monkeypatch):
    install_stubs(monkeypatch)
    # 2024-03-24 to 2024-05-07: training Mar 24-30, validation April, the gap day and the
    # last six days (test period) are left out
    flights = make_synthetic_flights(n_days=45, start="2024-03-24")
    weather = make_synthetic_weather(flights)
    summary, runs = abl.run(flights, weather, cfg, tz=_AIRPORTS, target_airports=TARGET_AIRPORTS,
                            seeds=[0, 1, 2])
    dev_targets = flights["origin"].isin(TARGET_AIRPORTS) & (flights["sched_dep_utc"] <= cfg.dev_end)
    val_targets = dev_targets & (flights["sched_dep_utc"] >= pd.Timestamp(cfg.val_months[-1], tz="UTC"))
    assert (runs["n_train"] + runs["n_val"] <= dev_targets.sum()).all()
    assert runs["n_val"].eq(int(val_targets.sum())).all()
    assert summary["checkpoint_h"].tolist() == [12, 6, 3, 1, 0.5]
    assert len(runs) == 5 * 3 * 2
    for m in ["roc_auc", "pr_auc"]:
        for k in ["with_g5", "without_g5"]:
            assert summary[f"{m}_{k}_mean"].between(0, 1).all()
        assert np.allclose(summary[f"{m}_gain_mean"],
                           summary[f"{m}_with_g5_mean"] - summary[f"{m}_without_g5_mean"])

    csv, png = abl.save(summary, tmp_path / "tables" / "x.csv", tmp_path / "figures" / "x.png")
    back = pd.read_csv(csv)
    assert back["checkpoint_h"].tolist() == [12, 6, 3, 1, 0.5]
    assert png.stat().st_size > 1000
