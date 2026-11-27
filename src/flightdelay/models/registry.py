"""Construct fresh estimators so fitted parameters cannot cross validation folds."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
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


MODEL_BUILDERS = {"majority": _majority, "hist_rate": _historical}
MODEL_NAMES = list(MODEL_BUILDERS)


def build_model(name, params, seed):
    return MODEL_BUILDERS[name](params, seed)
