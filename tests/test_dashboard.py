import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from flightdelay import config


def save_predictions(directory, checkpoint, *, prefix="predictions"):
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "flight_id": [11, 12],
        "sched_dep_utc": pd.to_datetime(["2024-04-05T11:00Z", "2024-04-05T18:00Z"]),
        "origin": ["ATL", "ORD"],
        "g1_dest": ["ORD", "ATL"],
        "g1_carrier": ["DL", "UA"],
        "g3_overdue_now": [3, 1],
        "late": [1, 0],
        "dep_delay_min": [25, 0],
        "p_logreg_s0": [0.3 if checkpoint == 6 else 0.5, 0.1],
        "p_logreg_s1": [0.5 if checkpoint == 6 else 0.7, 0.1],
        "p_hist_rate_s0": [0.25, 0.15],
    }).to_parquet(directory / f"{prefix}_T{checkpoint}h.parquet", index=False)


def test_dashboard_reads_one_flight_and_averages_probabilities(tmp_path):
    from flightdelay.dashboard import flight_catalog, flight_predictions, prediction_files

    save_predictions(tmp_path, 6)
    save_predictions(tmp_path, 1)
    files = prediction_files(tmp_path, [6, 1], holdout=False)
    assert list(files) == [6, 1]
    assert "late" not in flight_catalog(files[6]).columns
    row, probabilities = flight_predictions(files[1], 11)
    assert row["g1_dest"] == "ORD"
    assert row["g3_overdue_now"] == 3
    assert probabilities == pytest.approx({"logreg": 0.6, "hist_rate": 0.25})


def test_dashboard_opens_final_predictions_after_completed_run(tmp_path):
    from flightdelay.dashboard import prediction_files

    save_predictions(tmp_path, 6, prefix="test_predictions")
    lock = tmp_path / "LOCK"
    lock.write_text(json.dumps({"status": "started"}), encoding="utf-8")
    assert prediction_files(tmp_path, [6], holdout=True) == {}
    lock.write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    assert list(prediction_files(tmp_path, [6], holdout=True)) == [6]


def test_dashboard_changes_probability_when_checkpoint_changes(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    cfg = config.load_config()
    cfg = replace(cfg, paths={**cfg.paths, "processed": tmp_path / "features", "reports": tmp_path / "reports"})
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    path = Path(__file__).resolve().parents[1] / "scripts" / "flight_delay_app.py"
    app = testing.AppTest.from_file(str(path), default_timeout=30).run()
    assert not app.exception
    assert any("No saved predictions" in item.value for item in app.info)

    preview = cfg.paths["processed"] / "ui_demo"
    save_predictions(preview, 6)
    save_predictions(preview, 1)
    app.run()
    assert not app.exception
    assert app.metric[0].value == "40.0%"
    app.radio[0].set_value(1).run()
    assert not app.exception
    assert app.metric[0].value == "60.0%"

    analysis = preview / "analysis"
    analysis.mkdir()
    pd.DataFrame({
        "model": ["logreg", "logreg"],
        "mean_prediction": [0.1, 0.6],
        "observed_rate": [0.0, 1.0],
        "count": [1, 1],
        "brier": [0.085, 0.085],
    }).to_csv(analysis / "calibration_T1h.csv", index=False)
    next(widget for widget in app.selectbox if widget.label == "Analysis").set_value("Calibration").run()
    assert not app.exception
    assert app.dataframe[0].value["brier"].tolist() == [0.085]
