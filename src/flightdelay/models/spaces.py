"""Optuna search spaces used only with development-fold validation scores."""

def _fixed(trial):
    return {}


SEARCH_SPACES = {"majority": _fixed, "hist_rate": _fixed}

def _decision_tree(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 50, 5000, log=True),
        "ccp_alpha": trial.suggest_float("ccp_alpha", 0, 0.001),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


SEARCH_SPACES["decision_tree"] = _decision_tree

def _random_forest(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
        "max_depth": trial.suggest_int("max_depth", 5, 24),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 2000, log=True),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


SEARCH_SPACES["random_forest"] = _random_forest

def _logreg(trial):
    return {"C": trial.suggest_float("C", 0.001, 100, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}


SEARCH_SPACES["logreg"] = _logreg

def _pca_logreg(trial):
    return {**_logreg(trial), "n_components": trial.suggest_categorical(
        "n_components", [0.70, 0.80, 0.90, 0.95, 0.99])}


SEARCH_SPACES["pca_logreg"] = _pca_logreg


def _adaboost(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 25, 200, step=25),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 1.0, log=True),
    }


SEARCH_SPACES["adaboost"] = _adaboost


def _gradient_boosting(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 200, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 3),
    }


SEARCH_SPACES["sklearn_gb"] = _gradient_boosting


def _xgboost(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
    }


SEARCH_SPACES["xgboost"] = _xgboost


def _lightgbm(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
    }


SEARCH_SPACES["lightgbm"] = _lightgbm


def _catboost(trial):
    return {
        "iterations": trial.suggest_int("iterations", 100, 400, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "depth": trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 10.0, log=True),
    }


SEARCH_SPACES["catboost"] = _catboost
