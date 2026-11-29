from dataclasses import replace

import pandas as pd
import pytest

from flightdelay.config import load_config
from flightdelay.features.build import write_features


@pytest.fixture
def analysis_data(tmp_path):
    cfg = load_config()
    cfg = replace(
        cfg, val_months=("2024-01-01",), seeds=(0, 1), time_curve_hours=(12, 6, 3, 1, 0.5),
        paths={**cfg.paths, "processed": tmp_path / "features", "reports": tmp_path / "reports"},
    )
    dates = (
        list(pd.date_range("2023-12-01", periods=4, tz="UTC"))
        + list(pd.date_range("2024-01-01", periods=4, tz="UTC"))
        + [cfg.test_start]
    )
    frame = pd.DataFrame({
        "flight_id": [f"flight-{i}" for i in range(len(dates))],
        "sched_dep_utc": dates,
        # Invalid holdout label makes an accidental fit or score on that row fail.
        "late": [0, 1, 0, 1, 0, 1, 0, 1, 999],
        "dep_delay_min": [0, 25, 0, 25, 0, 25, 0, 25, 0],
        "g1_distance": [500, 500, 700, 700, 500, 500, 700, 700, 500],
        "g2_rate_carrier_origin_hour": [0.2] * len(dates),
        "g3_overdue": [0, 2, 0, 2, 0, 2, 0, 2, 0],
        "g4_ts": [0] * len(dates),
        "g5_prev_arr_delay": [0] * len(dates),
    })
    return cfg, frame


def test_ladder_adds_congestion_and_keeps_the_baselines(analysis_data):
    from flightdelay.analysis.ladder import information_ladder

    cfg, frame = analysis_data
    write_features(frame, cfg, 6)
    runs = information_ladder(cfg, 6, {
        "majority": {}, "hist_rate": {}, "decision_tree": {"max_depth": 1},
    })

    assert len(runs) == (5 + 4 + 5) * 2
    assert set(runs["seed"]) == {0, 1}
    assert set(runs["checkpoint"]) == {6}
    assert set(runs.loc[runs["model"] == "hist_rate", "n_groups"]) == {2, 3, 4, 5}
    assert runs.loc[runs["model"] == "majority", "pr_auc"].tolist() == [0.5] * 10
    tree = runs.loc[runs["model"] == "decision_tree"].groupby("n_groups")["pr_auc"].mean()
    assert tree.to_dict() == {1: 0.5, 2: 0.5, 3: 1.0, 4: 1.0, 5: 1.0}
