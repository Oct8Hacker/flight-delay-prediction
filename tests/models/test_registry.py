import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier

from flightdelay.models.registry import build_model


@pytest.fixture
def features():
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "g1_origin": np.repeat(["ATL", "ORD"], 120),
        "g2_rate_carrier_origin_hour": rng.random(240),
        "g1_distance": rng.normal(600, 100, 240),
    })


def test_baseline_probabilities(features):
    y = np.arange(len(features)) % 3 == 0
    hist = build_model("hist_rate", {}, 0).fit(features, y)
    X = features.iloc[:3].copy()
    X.iloc[0, 1] = np.nan
    np.testing.assert_allclose(hist.predict_proba(X)[:, 1], [y.mean(), *X.iloc[1:, 1]])
    majority = build_model("majority", {}, 0).fit(features, y)
    assert np.all(majority.predict(X) == 0)

def test_decision_tree(features):
    model = build_model("decision_tree", {"ccp_alpha": 0.001}, 2)
    model.fit(features, np.arange(len(features)) % 2)
    future = features.iloc[:1].assign(g1_origin="unseen", g1_distance=np.nan)
    assert np.isclose(model.predict_proba(future).sum(), 1)

def test_random_forest(features):
    model = build_model("random_forest", {"n_estimators": 3}, 17)
    model.fit(features, np.arange(len(features)) % 2)
    assert model["model"].random_state == 17
    assert np.isfinite(model.predict_proba(features)).all()

@pytest.mark.parametrize(
    ("name", "estimator_type", "tuned_params"),
    [
        pytest.param("adaboost", AdaBoostClassifier,
                     {"n_estimators": 100, "learning_rate": 0.2}, id="adaboost"),
        pytest.param("sklearn_gb", GradientBoostingClassifier,
                     {"n_estimators": 150, "learning_rate": 0.2, "max_depth": 2}, id="sklearn_gb"),
    ],
)
def test_sklearn_boosting_uses_tuned_parameters_and_congestion(features, name, estimator_type, tuned_params):
    from optuna.trial import FixedTrial

    from flightdelay.models.spaces import SEARCH_SPACES

    params = SEARCH_SPACES[name](FixedTrial(tuned_params))
    model = build_model(name, params, seed=17)
    classifier = model["model"]
    assert isinstance(classifier, estimator_type)
    estimator_params = classifier.get_params()
    for key, value in tuned_params.items():
        assert estimator_params[key] == value
    assert estimator_params["random_state"] == 17

    # Overdue departures are the only input that changes between these predictions.
    late = np.arange(len(features)) % 2
    model.fit(features.assign(g3_overdue_now=3 * late), late)
    future = features.iloc[[0, 0]].assign(
        g1_origin="unseen", g1_distance=np.nan, g3_overdue_now=[0, 3]
    )
    np.testing.assert_array_equal(model.predict(future), [0, 1])
    np.testing.assert_allclose(model.predict_proba(future).sum(axis=1), [1, 1])


def test_logreg_scaler_uses_training_rows_only(features):
    model = build_model("logreg", {}, 0)
    model.fit(features, np.arange(len(features)) % 2)
    model.predict_proba(features.iloc[:2].assign(g1_distance=1e9, g1_origin="NEW"))
    scaler = model["preprocess"].named_transformers_["numeric"]["scale"]
    assert scaler.mean_[1] == pytest.approx(features.g1_distance.mean())

def test_pca_variance(features):
    model = build_model("pca_logreg", {"n_components": 0.95}, 0)
    model.fit(features, np.arange(len(features)) % 2)
    assert model["pca"].explained_variance_ratio_.sum() >= 0.95
    assert np.isfinite(model.predict_proba(features)).all()

def test_pca_keeps_wide_one_hot_inputs_sparse(features):
    from scipy.sparse import issparse

    X = pd.concat([features.assign(g1_dest=str(i)) for i in range(20)])
    model = build_model("pca_logreg", {"n_components": 0.95}, 0)
    model.fit(X, np.arange(len(X)) % 2)
    assert issparse(model["preprocess"].transform(X))

def test_all_pca_search_candidates_fit_narrow_training_fold(features):
    from optuna.trial import FixedTrial
    from flightdelay.models.spaces import SEARCH_SPACES

    class EnumerateComponents(FixedTrial):
        def suggest_categorical(self, name, choices):
            if name == "n_components":
                self.candidates = choices
                return choices[0]
            return super().suggest_categorical(name, choices)

    probe = EnumerateComponents({"C": 1.0, "class_weight": None})
    params = SEARCH_SPACES["pca_logreg"](probe)
    for target in probe.candidates:
        model = build_model("pca_logreg", {**params, "n_components": target}, 0)
        model.fit(features, np.arange(len(features)) % 2)
        assert np.isfinite(model.predict_proba(features)).all()
