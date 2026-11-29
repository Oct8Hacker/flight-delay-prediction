"""Choose hyperparameters by mean monthly validation average precision, using development data."""
import json

import optuna

from flightdelay import benchmark
from flightdelay.evaluate import run_cv
from flightdelay.models.spaces import SEARCH_SPACES


def storage_url(db):
    # Optuna formats storage URLs using str.format, including braces in user paths.
    path = db.as_posix().replace("{", "{{").replace("}", "}}")
    return f"sqlite:///{path}"


def main(argv=None):
    cfg, checkpoint, models = benchmark.arguments(argv, __doc__)
    frame, splits, columns = benchmark.load_development(cfg, checkpoint, tune=True)
    studies = cfg.paths["reports"] / "tuning"
    studies.mkdir(exist_ok=True, parents=True)
    for model in models:
        folds = benchmark.training_folds(model, frame, splits, cfg, seed=0)
        db = studies / f"{model}_T{checkpoint}h.db"
        study = optuna.create_study(direction="maximize", storage=storage_url(db),
                                    sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=5))

        def objective(trial):
            params = SEARCH_SPACES[model](trial)
            scores = run_cv(model, frame, folds, params, [0], columns, checkpoint=checkpoint)
            trial.set_user_attr("model_params", params)
            return scores.pr_auc.mean()

        budget = 1 if model in ("majority", "hist_rate") else cfg.n_trials
        study.optimize(objective, n_trials=budget)
        with benchmark.atomic_output(benchmark.settings_path(model, checkpoint)) as path:
            path.write_text(json.dumps(study.best_trial.user_attrs["model_params"], indent=2)
                            + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
