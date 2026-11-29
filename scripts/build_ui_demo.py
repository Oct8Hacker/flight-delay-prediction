"""Save a small development-validation preview for the flight-delay dashboard."""
import argparse
from pathlib import Path

from flightdelay.analysis.calibration import write_calibration_reports
from flightdelay.analysis.validation import analysis_columns, load_development, validation_splits
from flightdelay.config import DEFAULT_CONFIG, Config, load_config
from flightdelay.predictions import FLIGHT_CONTEXT_COLUMNS
from flightdelay.split import time_stratified_sample
from flightdelay.test_run import META_COLS, refit_and_predict

DEMO_MODELS = {
    "logreg": {},
    "lightgbm": {"n_estimators": 30, "n_jobs": 2},
}


def build_preview(cfg: Config, *, training_limit: int, flight_limit: int) -> Path:
    """Fit the registered pipelines on a development fold and save same-flight predictions."""
    seed = cfg.seeds[0]
    preview = {}
    for checkpoint in cfg.checkpoint_hours:
        frame = load_development(cfg, checkpoint)
        train, valid = validation_splits(frame, cfg).folds[-1]
        if not preview:
            training_ids = frame.index[time_stratified_sample(train, frame, n=training_limit, seed=seed)]
            validation_ids = frame.index[time_stratified_sample(valid, frame, n=flight_limit, seed=seed)]
        if (not training_ids.isin(frame.index[train]).all()
                or not validation_ids.isin(frame.index[valid]).all()):
            raise ValueError(f"Matched development flights are missing at T-{checkpoint:g}h.")
        training, validation = frame.loc[training_ids], frame.loc[validation_ids]
        columns = [col for group in analysis_columns(frame, checkpoint).values() for col in group]
        display_columns = [c for c in FLIGHT_CONTEXT_COLUMNS if c in validation.columns]
        predictions = validation.reset_index()[META_COLS + display_columns].copy()
        for model, params in DEMO_MODELS.items():
            probability, *_ = refit_and_predict(model, params, training, validation, columns, cfg, seed)
            predictions[f"p_{model}_s{seed}"] = probability
        preview[checkpoint] = predictions

    directory = cfg.paths["processed"] / "ui_demo"
    analysis = directory / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    for checkpoint, predictions in preview.items():
        path = directory / f"predictions_T{checkpoint:g}h.parquet"
        temporary = path.with_suffix(".tmp")
        predictions.to_parquet(temporary, index=False)
        temporary.replace(path)
        write_calibration_reports(predictions, checkpoint, analysis)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--training-flights", type=int, default=6_000)
    parser.add_argument("--preview-flights", type=int, default=160)
    args = parser.parse_args(argv)
    if min(args.training_flights, args.preview_flights) < 2:
        parser.error("Flight limits must be at least 2.")
    path = build_preview(load_config(args.config), training_limit=args.training_flights,
                         flight_limit=args.preview_flights)
    print(f"Saved development preview predictions to {path}")


if __name__ == "__main__":
    main()
