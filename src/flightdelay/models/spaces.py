"""Optuna search spaces used only with development-fold validation scores."""

def _fixed(trial):
    return {}


SEARCH_SPACES = {"majority": _fixed, "hist_rate": _fixed}
