"""Adapt CatBoost to the categorical columns present in a prepared feature table."""

from catboost import CatBoostClassifier


class DataFrameCatBoostClassifier(CatBoostClassifier):
    def fit(self, X, y=None, cat_features=None, *args, **kwargs):
        if cat_features is None:
            cat_features = X.select_dtypes(include="category").columns.tolist()
        return super().fit(X, y, cat_features, *args, **kwargs)
