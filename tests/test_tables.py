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
