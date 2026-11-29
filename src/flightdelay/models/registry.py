"""Construct fresh estimators so fitted parameters cannot cross validation folds."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


class HistoricalRate(ClassifierMixin, BaseEstimator):
    """Use the checkpoint-safe historical rate, using train prevalence for cold starts."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.prior_ = np.mean(y)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "prior_")
        p = X["g2_rate_carrier_origin_hour"].fillna(self.prior_).to_numpy()
        return np.column_stack((1 - p, p))

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def _majority(params, seed):
    return Pipeline([("model", DummyClassifier(strategy="prior", **params))])


def _historical(params, seed):
    return Pipeline([("model", HistoricalRate(**params))])


def _categorical(X):
    return [c for c in X if c in ("g1_carrier", "g1_origin", "g1_dest")]


def _numeric(X):
    return [c for c in X if c not in _categorical(X)]


def _tree_pipeline(estimator):
    transform = ColumnTransformer([
        ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                       encoded_missing_value=-1), _categorical),
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), _numeric),
    ])
    return Pipeline([("preprocess", transform), ("model", estimator)])


def _decision_tree(params, seed):
    return _tree_pipeline(DecisionTreeClassifier(random_state=seed, **params))



def _random_forest(params, seed):
    # All cores: sklearn's forest is single-threaded by default; the fitted trees are the same.
    return _tree_pipeline(RandomForestClassifier(random_state=seed, **{"n_jobs": -1, **params}))



def _adaboost(params, seed):
    return _tree_pipeline(AdaBoostClassifier(random_state=seed, **params))


def _gradient_boosting(params, seed):
    return _tree_pipeline(GradientBoostingClassifier(random_state=seed, **params))


class _NativeCategories(TransformerMixin, BaseEstimator):
    """Use training category codes on later rows, with unseen categories treated as missing."""

    def fit(self, X, y=None):
        self.categories_ = {
            column: pd.Categorical(X[column]).remove_unused_categories().categories
            for column in _categorical(X)
        }
        return self

    def transform(self, X):
        check_is_fitted(self, "categories_")
        return X.assign(**{
            column: pd.Categorical.from_codes(categories.get_indexer(X[column]), categories=categories)
            for column, categories in self.categories_.items()
        })


def _xgboost(params, seed):
    from xgboost import XGBClassifier

    return Pipeline([
        ("preprocess", _NativeCategories()),
        ("model", XGBClassifier(tree_method="hist", enable_categorical=True, random_state=seed, **params)),
    ])


def _lightgbm(params, seed):
    from lightgbm import LGBMClassifier

    return Pipeline([
        ("preprocess", _NativeCategories()),
        ("model", LGBMClassifier(random_state=seed, verbosity=-1, **params)),
    ])


def _catboost_categories(X):
    # CatBoost needs a string label for missing categories and hashes unseen labels itself.
    return X.assign(**{
        column: X[column].astype("string").fillna("__missing__").astype("category")
        for column in _categorical(X)
    })


def _catboost(params, seed):
    from flightdelay.models._catboost import DataFrameCatBoostClassifier

    return Pipeline([
        ("preprocess", FunctionTransformer(_catboost_categories)),
        ("model", DataFrameCatBoostClassifier(
            random_seed=seed, verbose=False, allow_writing_files=False, **params
        )),
    ])


def _linear_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    categorical = OneHotEncoder(min_frequency=100, handle_unknown="ignore")
    return ColumnTransformer([("numeric", numeric, _numeric),
                              ("categorical", categorical, _categorical)])


def _logreg(params, seed):
    return Pipeline([("preprocess", _linear_preprocessor()),
                     ("model", LogisticRegression(max_iter=1000, random_state=seed, **params))])



def _pca_logreg(params, seed):
    params = params.copy()
    components = params.pop("n_components", 0.95)
    model = _logreg(params, seed)
    model["preprocess"].set_params(sparse_threshold=1.0)
    model.steps.insert(1, ("pca", PCA(n_components=components, svd_solver="covariance_eigh", random_state=seed)))
    return model


MODEL_BUILDERS = {
    "majority": _majority,
    "hist_rate": _historical,
    "decision_tree": _decision_tree,
    "random_forest": _random_forest,
    "logreg": _logreg,
    "pca_logreg": _pca_logreg,
    "adaboost": _adaboost,
    "sklearn_gb": _gradient_boosting,
    "xgboost": _xgboost,
    "lightgbm": _lightgbm,
    "catboost": _catboost,
}
MODEL_NAMES = list(MODEL_BUILDERS)


def build_model(name, params, seed):
    return MODEL_BUILDERS[name](params, seed)
