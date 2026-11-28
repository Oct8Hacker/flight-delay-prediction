"""G5 checkpoint ablation (scripts/analysis/g5_checkpoint_ablation.py).

The ablation trains the same classifier with and without the ``g5_`` columns at every
checkpoint and reports the gain. These tests pin down what makes the comparison fair:
all of the project's rolling-origin development folds, identical feature sets apart from G5,
and paired mean +/- std across folds and seeds.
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


def _table(n=400, seed=0, start="2023-12-01", days=152):
    """A feature table spanning all four development folds by default."""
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
    train_idx, val_idx = make_splits(df, cfg).folds[-1]
    train, val = df.iloc[train_idx], df.iloc[val_idx]
    cols, _ = abl.feature_sets(df)
    s = abl.fit_and_score(train[cols], train["late"], val[cols], val["late"], seed=0)
    assert set(s) == {"roc_auc", "pr_auc"}
    assert 0.5 < s["roc_auc"] <= 1 and 0 < s["pr_auc"] <= 1  # g5 column is informative


def test_fit_and_score_is_deterministic_per_seed(cfg):
    df = _table()
    train_idx, val_idx = make_splits(df, cfg).folds[-1]
    train, val = df.iloc[train_idx], df.iloc[val_idx]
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


def test_ablate_checkpoint_uses_every_fold_and_seed(cfg):
    start = cfg.window_start - pd.Timedelta(days=1)
    df = _table(n=3000, start=str(start.date()), days=510).sample(frac=1, random_state=0)
    splits = make_splits(df, cfg)
    assert len(splits.test_idx)
    seeds = [0, 1, 2]
    calls = []

    def fake_fit(X_tr, y_tr, X_va, y_va, seed):
        assert X_tr.index.equals(y_tr.index) and X_va.index.equals(y_va.index)
        assert X_tr.columns.equals(X_va.columns)
        calls.append((tuple(X_tr.columns), seed, X_tr.index, X_va.index))
        return {"roc_auc": 0.7, "pr_auc": 0.3}

    runs = abl.ablate_checkpoint(df, 6, seeds=seeds, cfg=cfg, fit=fake_fit)
    assert len(calls) == len(runs) == len(splits.folds) * len(seeds) * 2
    with_g5, without_g5 = abl.feature_sets(df)
    for month, (train_idx, val_idx) in zip(cfg.val_months, splits.folds, strict=True):
        fold = runs.loc[runs["val_month"].eq(month)]
        assert fold[["seed", "g5"]].value_counts().to_dict() == {
            (seed, g5): 1 for seed in seeds for g5 in [True, False]
        }
        assert fold["n_train"].eq(len(train_idx)).all()
        assert fold["n_val"].eq(len(val_idx)).all()
        assert np.allclose(fold["val_late_rate"], df.iloc[val_idx]["late"].mean())
        for seed in seeds:
            for columns in [with_g5, without_g5]:
                matching = [c for c in calls if c[0] == tuple(columns) and c[1] == seed
                            and c[2].equals(df.index[train_idx])
                            and c[3].equals(df.index[val_idx])]
                assert len(matching) == 1


def test_ablation_identifies_empty_development_fold(cfg):
    df = _table(start="2024-03-01", days=61)
    with pytest.raises(ValueError, match=r"empty split.*2024-01"):
        abl.ablate_checkpoint(df, 6, seeds=[0], cfg=cfg, fit=lambda *args: {})


def test_ablation_refuses_a_table_with_no_development_rows(cfg):
    df = _table(start="2024-05-02", days=10)
    with pytest.raises(ValueError, match="development"):
        abl.ablate_checkpoint(df, 6, seeds=[0], cfg=cfg, fit=lambda *a: {})


# ---------------------------------------------------------------- summary


def test_summarize_reports_paired_mean_and_std():
    runs = pd.DataFrame({
        "checkpoint_h": [1] * 8,
        "val_month": ["2024-01"] * 4 + ["2024-02"] * 4,
        "seed": [0, 0, 1, 1] * 2,
        "g5": [True, False] * 4,
        "roc_auc": [0.80, 0.70, 0.82, 0.71, 0.74, 0.72, 0.84, 0.72],
        "pr_auc": [0.50, 0.40, 0.52, 0.40, 0.42, 0.40, 0.60, 0.40],
    }).sample(frac=1, random_state=7)
    s = abl.summarize(runs).iloc[0]
    assert s["checkpoint_h"] == 1
    assert s["roc_auc_with_g5_mean"] == pytest.approx(np.mean([0.80, 0.82, 0.74, 0.84]))
    assert s["roc_auc_without_g5_mean"] == pytest.approx(np.mean([0.70, 0.71, 0.72, 0.72]))
    for metric, gains in [("roc_auc", [0.10, 0.11, 0.02, 0.12]),
                          ("pr_auc", [0.10, 0.12, 0.02, 0.20])]:
        assert s[f"{metric}_gain_mean"] == pytest.approx(np.mean(gains))
        assert s[f"{metric}_gain_std"] == pytest.approx(np.std(gains, ddof=1))
    assert s["pr_auc_without_g5_std"] == pytest.approx(0.0)
    assert (s["n_folds"], s["n_seeds"], s["n_pairs"]) == (2, 2, 4)


def test_summarize_orders_checkpoints_longest_first():
    rows = []
    for h in [0.5, 12, 6]:
        for seed in [0, 1]:
            for g5 in [True, False]:
                rows.append(dict(checkpoint_h=h, val_month="2024-01", seed=seed, g5=g5, roc_auc=0.7, pr_auc=0.4,
                                 n_train=10, n_val=5, val_late_rate=0.2))
    assert abl.summarize(pd.DataFrame(rows))["checkpoint_h"].tolist() == [12, 6, 0.5]


def test_format_table_shows_mean_plus_minus_std():
    runs = pd.DataFrame({"checkpoint_h": [1] * 4, "val_month": "2024-01", "seed": [0, 0, 1, 1], "g5": [True, False] * 2,
                         "roc_auc": [0.8, 0.7, 0.9, 0.7], "pr_auc": [0.5, 0.4, 0.5, 0.4],
                         "n_train": 1, "n_val": 1, "val_late_rate": 0.1})
    text = abl.format_table(abl.summarize(runs))
    assert "0.850 ± 0.071" in text  # ROC-AUC with G5
    assert "+0.150 ± 0.071" in text  # gain


# ---------------------------------------------------------------- end to end on synthetic data


def test_run_on_synthetic_data_writes_csv_and_plot(cfg, tmp_path, monkeypatch):
    install_stubs(monkeypatch)
    flights = make_synthetic_flights(n_days=159, start="2023-12-01", n_tails=4)
    weather = make_synthetic_weather(flights)
    schedule = flights.copy()
    seen = []
    real_build = abl.build_features

    def build_spy(flights, weather, cfg, h, *, schedule, **kwargs):
        for frame, time_col in [(flights, "sched_dep_utc"), (weather, "obs_utc"),
                                (schedule, "sched_dep_utc")]:
            assert frame[time_col].le(cfg.dev_end).all()
        seen.append(h)
        return real_build(flights, weather, cfg, h, schedule=schedule, **kwargs)

    def fake_fit(train, y_train, val, y_val, seed):
        gain = 0.05 if "g5_has_prev_leg" in train else 0
        return {"roc_auc": 0.6 + gain, "pr_auc": 0.4 + gain}

    monkeypatch.setattr(abl, "build_features", build_spy)
    summary, runs = abl.run(flights, weather, cfg, tz=_AIRPORTS, schedule=schedule,
                            target_airports=TARGET_AIRPORTS, seeds=[0, 1, 2], fit=fake_fit)
    assert seen == summary["checkpoint_h"].tolist() == [12, 6, 3, 1, 0.5]
    assert len(runs) == 5 * len(cfg.val_months) * 3 * 2
    assert set(runs["val_month"]) == set(cfg.val_months)
    for m in ["roc_auc", "pr_auc"]:
        for k in ["with_g5", "without_g5"]:
            assert summary[f"{m}_{k}_mean"].between(0, 1).all()
        assert np.allclose(summary[f"{m}_gain_mean"],
                           summary[f"{m}_with_g5_mean"] - summary[f"{m}_without_g5_mean"])

    csv, png = abl.save(summary, tmp_path / "tables" / "x.csv", tmp_path / "figures" / "x.png")
    back = pd.read_csv(csv)
    assert back["checkpoint_h"].tolist() == [12, 6, 3, 1, 0.5]
    assert png.stat().st_size > 1000
