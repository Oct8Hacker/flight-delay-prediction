"""Post-hoc feature attributions for the model selected on development CV."""
from pathlib import Path
from warnings import warn

import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure

TREE_MODELS = {
    "DecisionTreeClassifier", "RandomForestClassifier", "GradientBoostingClassifier",
    "XGBClassifier", "LGBMClassifier", "DataFrameCatBoostClassifier",
}
PERMUTATION_ROWS = 128
BACKGROUND_ROWS = 16


def _tree_attributions(estimator, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    model = estimator["model"]
    preprocess = estimator["preprocess"]
    transformed = preprocess.transform(X)
    values = shap.TreeExplainer(model).shap_values(transformed)
    positive = int(np.flatnonzero(model.classes_ == 1)[0])
    if isinstance(values, list):
        values = values[positive]
    elif values.ndim == 3:
        values = values[..., positive]

    if isinstance(transformed, pd.DataFrame):
        names = list(transformed.columns)
    else:
        names = [name.split("__", 1)[-1] for name in preprocess.get_feature_names_out()]
    return values, names


def _permutation_attributions(estimator, X: pd.DataFrame) -> np.ndarray:
    # The masker operates on numeric arrays. Encode categories reversibly so the
    # fitted pipeline still sees its original column names and category labels.
    sample = X.sample(min(PERMUTATION_ROWS, len(X)), random_state=0)
    encoded = pd.DataFrame(index=sample.index)
    categories = {}
    for column in sample:
        series = sample[column]
        if pd.api.types.is_numeric_dtype(series):
            encoded[column] = series.astype(float)
        else:
            category = pd.Categorical(series)
            categories[column] = category.categories
            encoded[column] = category.codes.astype(float)

    def late_probability(values):
        frame = pd.DataFrame(values, columns=sample.columns)
        for column, levels in categories.items():
            frame[column] = pd.Categorical.from_codes(frame[column].to_numpy(dtype=int), categories=levels)
        p = estimator.predict_proba(frame)
        return p[:, np.asarray(estimator.classes_) == 1].sum(axis=1)

    background = encoded.sample(min(BACKGROUND_ROWS, len(encoded)), random_state=1)
    explainer = shap.PermutationExplainer(late_probability, background.to_numpy(), seed=0)
    return explainer(encoded.to_numpy(), max_evals=4 * encoded.shape[1] + 2, silent=True).values


def shap_summary(estimator, X_sample: pd.DataFrame, out_png: Path) -> pd.DataFrame:
    """Write a global SHAP chart and the feature values used to draw it."""
    if X_sample.empty:
        raise ValueError("SHAP needs at least one flight and one feature.")
    model = estimator["model"]
    values = None
    method, scale = "Tree SHAP", "model output"
    if type(model).__name__ in TREE_MODELS and set(model.classes_) == {0, 1}:
        try:
            values, names = _tree_attributions(estimator, X_sample)
        except (ValueError, TypeError, AttributeError, RuntimeError, NotImplementedError,
                shap.utils._exceptions.ExplainerError) as exc:
            warn(f"Tree SHAP unavailable for {type(model).__name__}. Using permutation SHAP: {exc}",
                 RuntimeWarning, stacklevel=2)
    if values is None:
        values = _permutation_attributions(estimator, X_sample)
        names = list(X_sample.columns)
        method, scale = "Permutation SHAP", "delay probability"

    summary = pd.DataFrame({
        "feature": names, "mean_abs_shap": np.abs(values).mean(axis=0),
        "n_flights": len(values), "method": method, "output_scale": scale,
    }).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    summary.to_csv(out_png.with_suffix(".csv"), index=False)

    displayed = summary.head(15).iloc[::-1]
    figure = Figure(figsize=(8.5, max(3, 0.33 * len(displayed) + 1.5)), layout="constrained")
    axis = figure.subplots()
    axis.barh(displayed["feature"], displayed["mean_abs_shap"], color="#1768a6")
    axis.set(title=f"{method} · {len(values):,} flights",
             xlabel=f"Mean absolute SHAP value ({scale} units)")
    figure.savefig(out_png, dpi=150)
    return summary
