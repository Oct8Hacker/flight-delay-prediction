"""Combine the teammates' tuning + CV handoffs into the benchmark the one-time test run reads.

    python scripts/combine_cv.py handoffs/om handoffs/taneesh handoffs/tanuj handoffs/hrishabh handoffs/aryan

Each handoff folder holds that person's ``cv_raw.csv`` and their ``<model>_T<h>h.json`` settings
files (anywhere inside the folder). Writes ``configs/tuned/*.json`` and
``reports/tables/cv_raw.csv``.

Everything is checked before anything is written, so a bad handoff never leaves a half-combined
benchmark behind:
* every registered model x checkpoint comes from exactly one handoff (no one ran a model twice);
* the CV rows are exactly the configured checkpoint x model x fold x seed grid: nothing missing,
  duplicated or extra (an extra run could change which model counts as best);
* each handoff's settings files match its own CV rows, so the test refit uses the settings that
  were scored in CV, not a stale file from someone else.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from flightdelay.benchmark import atomic_output
from flightdelay.config import Config, load_config
from flightdelay.models.registry import MODEL_NAMES
from flightdelay.test_run import TUNED_DIR, _h, check_cv_coverage

KEYS = ["checkpoint", "model", "fold", "seed"]
SETTINGS = re.compile(r"^(?P<model>.+)_T(?P<h>[0-9.]+)h\.json$")


def _read_handoff(folder: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], Path]]:
    csvs = sorted(folder.rglob("cv_raw.csv"))
    if len(csvs) != 1:
        raise ValueError(f"{folder}: expected one cv_raw.csv, found {len(csvs)}")
    cv = pd.read_csv(csvs[0]).assign(source=folder.name)
    settings = {}
    for path in sorted(folder.rglob("*.json")):
        match = SETTINGS.match(path.name)
        if not match:
            raise ValueError(f"{path}: not a <model>_T<h>h.json settings file")
        json.loads(path.read_text(encoding="utf-8"))  # must be valid JSON
        key = (match["model"], _h(float(match["h"])))
        if key in settings:
            raise ValueError(f"{folder}: two settings files for {key[0]} T-{key[1]}h")
        settings[key] = path
    return cv, settings


def combine(handoffs: Sequence[Path], cfg: Config, *, models: Sequence[str] = MODEL_NAMES,
            tuned_dir: Path = TUNED_DIR) -> pd.DataFrame:
    """Check every handoff, then write the combined settings and CV rows; return the CV rows."""
    frames, settings, owner = [], {}, {}
    for folder in map(Path, handoffs):
        cv, found = _read_handoff(folder)
        ran = {(m, _h(h)) for m, h in cv[["model", "checkpoint"]].drop_duplicates().itertuples(index=False)}
        if set(found) != ran:
            raise ValueError(f"{folder.name}: settings files {sorted(found)} do not match its CV runs "
                             f"{sorted(ran)}")
        for key in sorted(ran):
            m = key[0]
            if key in owner:
                raise ValueError(f"{m} T-{key[1]}h is in both {owner[key]} and {folder.name}")
            owner[key] = folder.name
        for key, path in found.items():
            if key in settings:
                raise ValueError(f"settings for {key[0]} T-{key[1]}h are in two handoffs")
            settings[key] = path
        frames.append(cv)
    cv = pd.concat(frames, ignore_index=True)
    for column in ("fold", "seed"):  # 0.5 must not be truncated into a valid 0
        values = pd.to_numeric(cv[column], errors="coerce")
        if values.isna().any() or (values % 1 != 0).any():
            raise ValueError(f"non-integer {column} values: {sorted(set(cv[column][values.isna() | (values % 1 != 0)]))}")
        cv[column] = values.astype(int)

    duplicated = cv[cv.duplicated(KEYS, keep=False)]
    if len(duplicated):
        raise ValueError(f"duplicate CV runs: {duplicated[KEYS].drop_duplicates().to_dict('records')}")
    unknown = sorted(set(cv["model"]) - set(models))
    if unknown:
        raise ValueError(f"CV rows for unregistered models: {unknown}")
    check_cv_coverage(cv, models, cfg.checkpoint_hours, len(cfg.val_months), cfg.seeds)
    grid = {(_h(h), m, f, s) for h in cfg.checkpoint_hours for m in models
            for f in range(len(cfg.val_months)) for s in cfg.seeds}
    have = {(_h(h), m, int(f), int(s)) for h, m, f, s in cv[KEYS].itertuples(index=False)}
    if have != grid:
        raise ValueError(f"CV runs outside the configured grid: {sorted(have - grid)[:10]}")

    wanted = {(m, _h(h)) for m in models for h in cfg.checkpoint_hours}
    if set(settings) != wanted:
        missing = sorted(wanted - set(settings))
        extra = sorted(set(settings) - wanted)
        raise ValueError(f"settings files: missing {missing}, unexpected {extra}")

    # all checks passed: write
    tuned_dir = Path(tuned_dir)
    tuned_dir.mkdir(parents=True, exist_ok=True)
    for (m, h), path in sorted(settings.items()):
        shutil.copyfile(path, tuned_dir / f"{m}_T{h}h.json")
    out = cfg.paths["reports"] / "tables" / "cv_raw.csv"
    cv = cv.sort_values(KEYS, ignore_index=True)
    with atomic_output(out) as temporary:
        cv.drop(columns="source").to_csv(temporary, index=False)
    return cv


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("handoffs", nargs="+", type=Path, help="one folder per teammate")
    args = parser.parse_args(argv)
    cv = combine(args.handoffs, load_config())
    by_source = cv.groupby("source")["model"].unique().map(lambda m: ", ".join(sorted(m)))
    print(f"combined {len(cv)} CV rows and {cv[['model', 'checkpoint']].drop_duplicates().shape[0]} "
          f"settings files:\n" + by_source.to_string())


if __name__ == "__main__":
    main()
