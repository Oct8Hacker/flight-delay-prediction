"""Combining the teammates' tuning/CV handoffs into the one benchmark the test run reads."""
import dataclasses
import json

import pandas as pd
import pytest

from flightdelay.config import load_config
from scripts.combine_cv import combine

MODELS = ["majority", "logreg", "xgboost"]


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config()
    return dataclasses.replace(cfg, paths={**cfg.paths, "reports": tmp_path / "reports"})


def _handoff(root, name, models, cfg, *, skip=None):
    """A teammate's folder: their cv_raw.csv plus one settings file per model and checkpoint."""
    folder = root / name
    (folder / "tuned").mkdir(parents=True)
    rows = []
    for h in cfg.checkpoint_hours:
        for m in models:
            (folder / "tuned" / f"{m}_T{h}h.json").write_text(json.dumps({"seed_note": m}))
            rows += [dict(checkpoint=h, model=m, fold=f, seed=s, roc_auc=0.7, pr_auc=0.4,
                          brier=0.15, dmc_at_10=0.3, fit_seconds=1.0)
                     for f in range(len(cfg.val_months)) for s in cfg.seeds
                     if (m, h, f, s) != skip]
    pd.DataFrame(rows).to_csv(folder / "cv_raw.csv", index=False)
    return folder


def _run(tmp_path, cfg, handoffs):
    return combine(handoffs, cfg, models=MODELS, tuned_dir=tmp_path / "out_tuned")


def test_combines_every_handoff(tmp_path, cfg):
    a = _handoff(tmp_path, "om", ["majority", "xgboost"], cfg)
    b = _handoff(tmp_path, "aryan", ["logreg"], cfg)
    cv = _run(tmp_path, cfg, [a, b])

    expected = len(MODELS) * len(cfg.checkpoint_hours) * len(cfg.val_months) * len(cfg.seeds)
    assert len(cv) == expected
    written = pd.read_csv(cfg.paths["reports"] / "tables" / "cv_raw.csv")
    assert len(written) == expected
    tuned = sorted(p.name for p in (tmp_path / "out_tuned").glob("*.json"))
    assert tuned == sorted(f"{m}_T{h}h.json" for m in MODELS for h in cfg.checkpoint_hours)


@pytest.mark.parametrize("problem", ["missing_model", "missing_run", "duplicate_model", "missing_settings",
                                     "unknown_settings", "extra_seed", "extra_fold", "extra_checkpoint",
                                     "settings_in_other_handoff", "fractional_seed", "fractional_fold"])
def test_refuses_incomplete_or_conflicting_handoffs(tmp_path, cfg, problem):
    a = _handoff(tmp_path, "om", ["majority", "xgboost"], cfg)
    if problem == "missing_model":
        handoffs = [a]
    elif problem == "missing_run":
        handoffs = [a, _handoff(tmp_path, "aryan", ["logreg"], cfg, skip=("logreg", 6, 0, 1))]
    elif problem == "duplicate_model":
        handoffs = [a, _handoff(tmp_path, "aryan", ["logreg", "xgboost"], cfg)]
    elif problem == "missing_settings":
        b = _handoff(tmp_path, "aryan", ["logreg"], cfg)
        (b / "tuned" / "logreg_T1h.json").unlink()
        handoffs = [a, b]
    elif problem == "unknown_settings":
        b = _handoff(tmp_path, "aryan", ["logreg"], cfg)
        (b / "tuned" / "logreg_T3h.json").write_text("{}")
        handoffs = [a, b]
    elif problem in ("extra_seed", "extra_fold", "extra_checkpoint", "fractional_seed", "fractional_fold"):
        b = _handoff(tmp_path, "aryan", ["logreg"], cfg)
        cv = pd.read_csv(b / "cv_raw.csv")
        extra = cv.iloc[[0]].assign(pr_auc=1.0)  # a bogus "best" run outside the protocol
        column, value = {"extra_seed": ("seed", 99), "extra_fold": ("fold", 9),
                         "extra_checkpoint": ("checkpoint", 3), "fractional_seed": ("seed", 0.5),
                         "fractional_fold": ("fold", 0.5)}[problem]
        pd.concat([cv, extra.assign(**{column: value})]).to_csv(b / "cv_raw.csv", index=False)
        handoffs = [a, b]
    else:  # a settings file handed in by someone who did not run that model
        b = _handoff(tmp_path, "aryan", ["logreg"], cfg)
        (a / "tuned" / "xgboost_T6h.json").rename(b / "tuned" / "xgboost_T6h.json")
        handoffs = [a, b]
    with pytest.raises(ValueError):
        _run(tmp_path, cfg, handoffs)
    assert not (cfg.paths["reports"] / "tables" / "cv_raw.csv").exists()  # nothing half-written
    assert not (tmp_path / "out_tuned").exists()
