import pandas as pd
import pytest

from flightdelay.models.registry import build_model


def test_slice_keeps_missing_groups_and_reports_one_class_slices():
    from flightdelay.analysis.slices import slice_metrics

    predictions = pd.DataFrame({
        "origin": pd.Categorical(["ATL", "ATL", "ORD", None], categories=["ATL", "ORD", "DFW"]),
        "late": [0, 1, 0, 1],
        "dep_delay_min": [0, 30, 5, 40],
        "p": [0.2, 0.8, 0.3, 0.7],
    })
    results = slice_metrics(predictions, by=["origin"])

    assert results["n_flights"].sum() == 4
    assert "DFW" not in results["value"].tolist()
    by_origin = results.set_index("value")
    assert by_origin.loc["ATL", "roc_auc"] == 1.0
    assert by_origin.loc["ORD", "brier"] == pytest.approx(0.09)
    assert pd.isna(by_origin.loc["ORD", "roc_auc"])
    assert pd.isna(by_origin.loc["ORD", "pr_auc"])
    assert results.loc[results["value"].isna(), "n_late"].item() == 1


@pytest.mark.parametrize("name", ["decision_tree", "pca_logreg"])
def test_shap_summary_explains_tree_and_non_tree_pipelines(tmp_path, name):
    from flightdelay.analysis.explain import shap_summary

    features = pd.DataFrame({
        "g1_carrier": pd.Categorical(["AA", "DL"] * 8),
        "g3_overdue_now": [0, 0, 3, 3] * 4,
        "g4_ts": [float("nan"), 1] * 8,
    })
    outcomes = [0, 0, 1, 1] * 4
    model = build_model(name, {}, 0).fit(features, outcomes)
    png = tmp_path / f"{name}.png"
    result = shap_summary(model, features, png)

    assert result.iloc[0]["feature"] == "g3_overdue_now"
    assert result.iloc[0]["mean_abs_shap"] > 0
    assert result["method"].unique().tolist() == [
        "Tree SHAP" if name == "decision_tree" else "Permutation SHAP"
    ]
    assert png.read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / f"{name}.csv").is_file()


def test_final_callback_writes_calibration_slices_and_shap(tmp_path):
    from scripts.run_test import make_analyses

    predictions = pd.DataFrame({
        "sched_dep_utc": pd.date_range("2024-05-02", periods=4, tz="UTC"),
        "origin": ["ATL", "ATL", "ORD", "ORD"],
        "late": [0, 1, 0, 1],
        "dep_delay_min": [5, 25, 0, 50],
        "g1_hour_local": [10, 10, 11, 11],
        "p_majority_s0": [0.5] * 4,
        "p_decision_tree_s0": [0.0, 1.0, 0.0, 1.0],
    })
    features = pd.DataFrame({"g1_carrier": ["DL", "DL", "UA", "UA"], "g3_overdue_now": [0, 3, 0, 3]})
    model = build_model("decision_tree", {}, 0).fit(features, predictions["late"])
    make_analyses()(checkpoint=6, predictions=predictions, test=features,
                    feature_cols=list(features), best_model="decision_tree", estimator=model, out_dir=tmp_path)

    slices = pd.read_csv(tmp_path / "slices_T6h.csv")
    assert set(slices["model"]) == {"majority", "decision_tree"}
    assert set(slices["dimension"]) == {"week", "origin", "hour_local", "carrier"}
    assert (slices.groupby(["model", "dimension"])["n_flights"].sum() == 4).all()
    assert (tmp_path / "calibration_T6h.png").is_file()
    assert (tmp_path / "shap_decision_tree_T6h.png").is_file()



@pytest.mark.parametrize(("best_model", "rows"), [("lightgbm", 20_000), ("random_forest", 2_000)])
def test_shap_sample_is_smaller_for_random_forest(best_model, rows):
    """Tree SHAP on a 200-tree forest is ~0.085 s per row, so 20k rows would take ~30 min."""
    from scripts.run_test import shap_rows

    assert shap_rows(best_model) == rows
