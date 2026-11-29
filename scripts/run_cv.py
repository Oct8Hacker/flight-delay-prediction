"""Benchmark tuned models on development folds, reporting every configured seed separately."""
import json

import pandas as pd
from filelock import FileLock

from flightdelay import benchmark
from flightdelay.evaluate import run_cv


def save_results(rows, path):
    keys = ["checkpoint", "model", "fold", "seed"]
    path.parent.mkdir(exist_ok=True, parents=True)
    with FileLock(str(path) + ".lock"):
        if path.exists():
            previous = pd.read_csv(path)
            replaced = pd.MultiIndex.from_frame(rows[keys[:2]].drop_duplicates())
            keep = ~pd.MultiIndex.from_frame(previous[keys[:2]]).isin(replaced)
            rows = pd.concat([previous.loc[keep], rows], ignore_index=True)
        rows = rows.sort_values(keys)
        with benchmark.atomic_output(path) as temporary:
            rows.to_csv(temporary, index=False)


def main(argv=None):
    cfg, checkpoint, models = benchmark.arguments(argv, __doc__)
    settings = {name: json.loads(benchmark.settings_path(name, checkpoint).read_text(encoding="utf-8"))
                for name in models}
    frame, splits, columns = benchmark.load_development(cfg, checkpoint)
    path = cfg.paths["reports"] / "tables" / "cv_raw.csv"
    for name, params in settings.items():
        runs = []
        for seed in cfg.seeds:
            folds = benchmark.training_folds(name, frame, splits, cfg, seed)
            runs.append(run_cv(name, frame, folds, params, [seed], columns, checkpoint=checkpoint))
        save_results(pd.concat(runs, ignore_index=True), path)


if __name__ == "__main__":
    main()
