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
    assert model["model"].n_jobs == -1  # all cores; results do not depend on it
    assert np.isfinite(model.predict_proba(features)).all()

@pytest.mark.parametrize(
    ("name", "estimator_type", "tuned_params"),
    [
        pytest.param("adaboost", AdaBoostClassifier,
                     {"n_estimators": 100, "learning_rate": 0.2}, id="adaboost"),
        pytest.param("sklearn_gb", GradientBoostingClassifier,
                     {"n_estimators": 100, "learning_rate": 0.2, "max_depth": 2}, id="sklearn_gb"),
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


@pytest.fixture
def native_category_examples(features):
    late = np.arange(len(features)) % 2
    training = features.assign(
        g1_origin=pd.Categorical(features["g1_origin"], categories=["ORD", "ATL", "PHX"]),
        g3_overdue_now=3 * late,
    )
    future = features.iloc[[0, 0, 0, 0]].assign(
        g1_origin=pd.Categorical(["ORD", "ORD", "PHX", None], categories=["PHX", "ATL", "ORD"]),
        g1_distance=np.nan,
        g3_overdue_now=[0, 3, 3, 3],
    )
    return training, late, future


def test_xgboost_uses_congestion_and_training_airport_categories(native_category_examples):
    from optuna.trial import FixedTrial

    from flightdelay.models.spaces import SEARCH_SPACES

    tuned = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4}
    params = SEARCH_SPACES["xgboost"](FixedTrial(tuned))
    model = build_model("xgboost", params, seed=17)
    training, late, future = native_category_examples
    model.fit(training, late)

    training_airports = model["preprocess"].transform(training)["g1_origin"]
    future_airports = model["preprocess"].transform(future)["g1_origin"]
    assert set(training_airports.cat.categories) == {"ATL", "ORD"}
    assert future_airports.cat.categories.equals(training_airports.cat.categories)
    assert future_airports.iloc[:2].tolist() == ["ORD", "ORD"]
    assert future_airports.iloc[2:].isna().all()

    classifier = model["model"]
    assert {key: classifier.get_params()[key] for key in tuned} == tuned
    assert (classifier.subsample, classifier.colsample_bytree) == (0.8, 0.8)  # fixed, not tuned
    assert classifier.random_state == 17
    booster = classifier.get_booster()
    assert booster.feature_types[booster.feature_names.index("g1_origin")] == "c"
    np.testing.assert_array_equal(model.predict(future), [0, 1, 1, 1])
    np.testing.assert_allclose(model.predict_proba(future).sum(axis=1), 1)


def test_lightgbm_uses_congestion_and_training_airport_categories(native_category_examples):
    from optuna.trial import FixedTrial

    from flightdelay.models.spaces import SEARCH_SPACES

    tuned = {"n_estimators": 200, "learning_rate": 0.08, "num_leaves": 23}
    params = SEARCH_SPACES["lightgbm"](FixedTrial(tuned))
    model = build_model("lightgbm", {**params, "n_jobs": 1}, seed=17)
    training, late, future = native_category_examples
    model.fit(training, late)

    classifier = model["model"]
    assert {key: classifier.get_params()[key] for key in tuned} == tuned
    assert (classifier.min_child_samples, classifier.colsample_bytree) == (50, 0.8)  # fixed
    assert classifier.random_state == 17
    assert classifier.booster_.dump_model()["pandas_categorical"] == [["ORD", "ATL"]]
    np.testing.assert_array_equal(model.predict(future), [0, 1, 1, 1])
    np.testing.assert_allclose(model.predict_proba(future).sum(axis=1), 1)


def test_catboost_uses_congestion_with_unseen_and_missing_airports(native_category_examples):
    from optuna.trial import FixedTrial

    from flightdelay.models.spaces import SEARCH_SPACES

    tuned = {"iterations": 200, "learning_rate": 0.1, "depth": 5}
    params = SEARCH_SPACES["catboost"](FixedTrial(tuned))
    model = build_model("catboost", {**params, "thread_count": 1}, seed=17)
    training, late, future = native_category_examples
    model.fit(training, late)

    classifier = model["model"]
    assert {key: classifier.get_params()[key] for key in tuned} == tuned
    assert classifier.random_seed_ == 17
    assert classifier.get_cat_feature_indices() == [training.columns.get_loc("g1_origin")]
    future_airports = model["preprocess"].transform(future)["g1_origin"]
    assert future_airports.iloc[:3].tolist() == ["ORD", "ORD", "PHX"]
    assert future_airports.notna().all()
    np.testing.assert_array_equal(model.predict(future), [0, 1, 1, 1])
    np.testing.assert_allclose(model.predict_proba(future).sum(axis=1), 1)


def test_catboost_accepts_numeric_only_feature_groups(native_category_examples):
    training, late, future = native_category_examples
    columns = ["g3_overdue_now"]
    model = build_model("catboost", {"iterations": 5, "thread_count": 1}, seed=17)
    model.fit(training[columns], late)

    assert model["model"].get_cat_feature_indices() == []
    np.testing.assert_array_equal(model.predict(future[columns]), [0, 1, 1, 1])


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

    probe = EnumerateComponents({"C": 1.0})
    params = SEARCH_SPACES["pca_logreg"](probe)
    for target in probe.candidates:
        model = build_model("pca_logreg", {**params, "n_components": target}, 0)
        model.fit(features, np.arange(len(features)) % 2)
        assert np.isfinite(model.predict_proba(features)).all()
