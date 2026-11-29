"""Optuna search spaces used only with development-fold validation scores.

Kept small so 10 trials cover them on the 200,000-row training cap: each model tunes only the
two or three settings that matter most for it, and the rest are fixed at standard values.
Ranges are sized for 200k rows (e.g. leaves of at most 1,000 rows, at most 300 trees).
Class weights are not tuned: the metrics rank flights, and reweighting would distort the
probabilities that the Brier score and calibration analysis read.
"""


def _fixed(trial):
    return {}


SEARCH_SPACES = {"majority": _fixed, "hist_rate": _fixed}


def _decision_tree(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 1000, log=True),
        # cost-complexity pruning, kept because the report justifies the tree with it
        "ccp_alpha": trial.suggest_float("ccp_alpha", 0, 0.001),
    }


SEARCH_SPACES["decision_tree"] = _decision_tree


def _random_forest(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 200, step=50),
        "max_depth": trial.suggest_int("max_depth", 6, 16),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 500, log=True),
        "max_features": "sqrt",
    }


SEARCH_SPACES["random_forest"] = _random_forest


def _logreg(trial):
    return {"C": trial.suggest_float("C", 0.01, 10, log=True)}


SEARCH_SPACES["logreg"] = _logreg


def _pca_logreg(trial):
    return {**_logreg(trial), "n_components": trial.suggest_categorical(
        "n_components", [0.80, 0.90, 0.95])}


SEARCH_SPACES["pca_logreg"] = _pca_logreg


def _adaboost(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 25, 100, step=25),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 1.0, log=True),
    }


SEARCH_SPACES["adaboost"] = _adaboost


def _gradient_boosting(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 150, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 3),
    }


SEARCH_SPACES["sklearn_gb"] = _gradient_boosting


def _xgboost(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    }


SEARCH_SPACES["xgboost"] = _xgboost


def _lightgbm(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "min_child_samples": 50,
        "colsample_bytree": 0.8,
    }


SEARCH_SPACES["lightgbm"] = _lightgbm


def _catboost(trial):
    return {
        "iterations": trial.suggest_int("iterations", 100, 300, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2, log=True),
        "depth": trial.suggest_int("depth", 4, 6),
    }


SEARCH_SPACES["catboost"] = _catboost
