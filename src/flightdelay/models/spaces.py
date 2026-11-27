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
