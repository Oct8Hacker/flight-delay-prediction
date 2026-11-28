import numpy as np
import pandas as pd
import pytest

from flightdelay.tables import METRICS, results_table, to_latex, to_markdown, write_tables


@pytest.fixture
def cv():
    rows = []
    for h in (6, 1):
        for model, base in [("majority", 0.2), ("lightgbm", 0.5), ("decision_tree", 0.4)]:
            for fold in range(4):
                for seed in range(3):
                    rows.append(dict(model=model, checkpoint=h, fold=fold, seed=seed,
                                     roc_auc=np.nan if model == "majority" else 0.6 + base / 10 + fold / 100,
                                     pr_auc=base + fold / 100 + (h == 1) / 10,
                                     brier=0.2 - base / 10,
                                     dmc_at_10=base / 2, fit_seconds=1.0))
    return pd.DataFrame(rows)


def test_mean_and_std_over_folds_and_seeds(cv):
    t = results_table(cv)
    sub = cv[(cv.model == "lightgbm") & (cv.checkpoint == 6)]
    assert t.loc["lightgbm", ("T-6h", "pr_auc", "mean")] == pytest.approx(sub.pr_auc.mean())
    assert t.loc["lightgbm", ("T-6h", "pr_auc", "std")] == pytest.approx(sub.pr_auc.std(ddof=1))


def test_rows_follow_registry_order_and_checkpoints_descend(cv):
    t = results_table(cv)
    assert list(t.index) == ["majority", "decision_tree", "lightgbm"]
    assert list(dict.fromkeys(t.columns.get_level_values(0))) == ["T-6h", "T-1h"]
    assert list(dict.fromkeys(t.columns.get_level_values(1))) == list(METRICS)


def test_markdown_bolds_best_per_column(cv):
    md = to_markdown(results_table(cv))
    lines = [l for l in md.splitlines() if l.startswith("| lightgbm")]
    assert lines[0].count("**") == 2 * len(METRICS) * 2  # best in every column at both checkpoints
    maj = next(l for l in md.splitlines() if l.startswith("| majority"))
    assert "**" not in maj and "—" in maj  # NaN ROC-AUC shown as a dash


def test_brier_lower_is_better():
    cv = pd.DataFrame([dict(model=m, checkpoint=6, fold=0, seed=s, roc_auc=0.7, pr_auc=0.25,
                            brier=b, dmc_at_10=0.2) for m, b in [("logreg", 0.1), ("random_forest", 0.3)]
                       for s in range(2)])
    md = to_markdown(results_table(cv))
    assert "**0.1000 ± 0.0000**" in md
    assert "**0.3000" not in md


def test_latex_is_a_tabular_with_bold(cv):
    tex = to_latex(results_table(cv), caption="CV results")
    assert tex.count("\\begin{tabular}") == 1 and "\\textbf{" in tex and "\\pm" in tex
    assert "decision\\_tree" in tex


def test_write_tables_with_test_header(cv, tmp_path):
    write_tables(cv, tmp_path / "results_test", header="Test period from 2024-05-02, 812,345 flights")
    for ext in ("csv", "md", "tex"):
        assert (tmp_path / f"results_test.{ext}").exists()
    assert (tmp_path / "results_test.md").read_text(encoding="utf-8").startswith(
        "Test period from 2024-05-02, 812,345 flights")
    back = pd.read_csv(tmp_path / "results_test.csv")
    assert {"model", "checkpoint", "metric", "mean", "std"} <= set(back.columns)


def test_header_states_start_date_and_counts():
    from flightdelay.tables import test_header

    lock = {"test_start": "2024-05-02 00:00:00+00:00", "test_end": "2024-06-30 23:59:59+00:00",
            "n_test": {"1": 812345, "6": 812300}}
    assert test_header(lock) == ("Test period 2024-05-02 to 2024-06-30 (scored once); "
                                 "test flights T-6h: 812,300, T-1h: 812,345")


def _flat(model_means, metric="roc_auc", n=2):
    rows = []
    for m, v in model_means.items():
        for s in range(n):
            r = dict(model=m, checkpoint=6, fold=0, seed=s, roc_auc=0.7, pr_auc=0.25, brier=0.2, dmc_at_10=0.2)
            r[metric] = v
            rows.append(r)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("metric, worse, better", [
    ("roc_auc", 0.800049, 0.800051),
    ("brier", 0.100051, 0.100049),
])
def test_near_tie_bolds_only_the_displayed_best(metric, worse, better):
    md = to_markdown(results_table(_flat({"logreg": worse, "random_forest": better}, metric)))
    rf = next(l for l in md.splitlines() if l.startswith("| random_forest"))
    lr = next(l for l in md.splitlines() if l.startswith("| logreg"))
    shown = f"{better:.4f}"
    assert f"**{shown} ± 0.0000**" in rf
    assert f"**{worse:.4f}" not in lr


def test_single_observation_has_no_spread(tmp_path):
    runs = _flat({"logreg": 0.7}, n=1)
    t = results_table(runs)
    assert np.isnan(t.loc["logreg", ("T-6h", "roc_auc", "std")])
    md = to_markdown(t)
    assert "0.7000 ± n/a" in md
    write_tables(runs, tmp_path / "r")
    assert pd.read_csv(tmp_path / "r.csv")["std"].isna().all()


def test_coverage_gaps_lists_missing_groups():
    from flightdelay.tables import coverage_gaps

    runs = pd.DataFrame([dict(model="majority", checkpoint=6, fold=f, seed=s)
                         for f in range(4) for s in range(3)])
    runs = runs[~((runs.fold == 3) & (runs.seed == 2))]  # one run missing
    gaps = coverage_gaps(runs, models=["majority", "logreg"], checkpoints=[6, 1],
                         folds=range(4), seeds=[0, 1, 2])
    assert "majority T-6h: 11/12 runs" in gaps
    assert "majority T-1h: 0/12 runs" in gaps
    assert "logreg T-6h: 0/12 runs" in gaps and "logreg T-1h: 0/12 runs" in gaps
    full = pd.DataFrame([dict(model="majority", checkpoint=h, fold=f, seed=s)
                         for h in (6, 1) for f in range(4) for s in range(3)])
    assert coverage_gaps(full, ["majority"], [6, 1], range(4), [0, 1, 2]) == []
    # test metrics have no fold column: coverage is over seeds only
    test = pd.DataFrame([dict(model="majority", checkpoint=6, seed=s) for s in range(2)])
    assert coverage_gaps(test, ["majority"], [6], None, [0, 1, 2]) == ["majority T-6h: 2/3 runs"]
