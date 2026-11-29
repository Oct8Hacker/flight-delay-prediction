import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from flightdelay import config


def save_predictions(directory, checkpoint, *, prefix="predictions"):
    directory.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame({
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
    })
    if prefix == "test_predictions":
        predictions = predictions.drop(columns=["g1_dest", "g1_carrier", "g3_overdue_now"])
    predictions.to_parquet(directory / f"{prefix}_T{checkpoint}h.parquet", index=False)


def save_features(directory, checkpoint):
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "flight_id": [99, 12, 11],
        "g1_dest": ["LAX", "ATL", "ORD"],
        "g1_carrier": ["AA", "UA", "DL"],
        "g3_overdue_now": [20, 1, 3 if checkpoint == 6 else 8],
    }).to_parquet(directory / f"features_T{checkpoint}h.parquet", index=False)


def test_holdout_context_looks_up_flight_ids_in_the_matching_checkpoint(tmp_path):
    from flightdelay.dashboard import flight_context

    save_features(tmp_path, 6)
    save_features(tmp_path, 1)
    six_hours = flight_context(tmp_path / "features_T6h.parquet", [11])
    one_hour = flight_context(tmp_path / "features_T1h.parquet", [11])
    assert six_hours.to_dict("index") == {
        11: {"g1_carrier": "DL", "g1_dest": "ORD", "g3_overdue_now": 3},
    }
    assert one_hour.loc[11, "g3_overdue_now"] == 8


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
    from streamlit.testing.v1 import AppTest

    cfg = config.load_config()
    cfg = replace(cfg, paths={**cfg.paths, "processed": tmp_path / "features", "reports": tmp_path / "reports"})
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    holdout = cfg.paths["reports"] / "test"
    for checkpoint in (6, 1):
        save_predictions(holdout, checkpoint, prefix="test_predictions")
        save_features(cfg.paths["processed"], checkpoint)
    (holdout / "LOCK").write_text(json.dumps({"status": "complete"}), encoding="utf-8")

    path = Path(__file__).resolve().parents[1] / "scripts" / "flight_delay_app.py"
    app = AppTest.from_file(str(path), default_timeout=45).run()
    assert not app.exception
    flights = next(widget for widget in app.selectbox if widget.label == "Scheduled flight")
    assert "ATL → ORD · DL" in flights.options[0]
    assert app.metric[0].value == "40.0%"
    assert "**Overdue flights at ATL**  3" in [item.value for item in app.markdown]

    app.radio[0].set_value(1).run()
    assert not app.exception
    assert app.metric[0].value == "60.0%"
    assert "**Overdue flights at ATL**  8" in [item.value for item in app.markdown]
