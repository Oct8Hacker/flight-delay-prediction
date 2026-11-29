from dataclasses import replace

import pandas as pd
import pytest

from flightdelay.config import load_config
from flightdelay.features.build import write_features
from flightdelay.features.rotation import build_g5_rotation
from tests.features.test_g5_rotation import H, TZ, chain, leg, table


def test_canary_reveals_previous_arrival_only_after_the_real_checkpoint():
    from flightdelay.analysis.canary import CANARY_COLUMN, previous_arrival_canary

    cfg = load_config()
    schedule = chain(prev_arr_delay=65)
    target = schedule.iloc[[1]]
    clean = build_g5_rotation(target, None, target["sched_dep_utc"] - H, tz=TZ, schedule=schedule)
    canary = previous_arrival_canary(target, schedule, cfg, checkpoint=1, tz=TZ)

    assert pd.isna(clean["g5_prev_arr_delay"].iloc[0])
    assert canary[CANARY_COLUMN].iloc[0] == 65
    assert canary["future_arrival"].iloc[0]
    seen = previous_arrival_canary(target, chain(prev_arr_delay=-1), cfg, checkpoint=1, tz=TZ)
    assert not seen["future_arrival"].iloc[0]


def test_canary_rejects_holdout_flights():
    from flightdelay.analysis.canary import previous_arrival_canary

    cfg = load_config()
    schedule = chain()
    target = schedule.iloc[[1]].assign(sched_dep_utc=cfg.test_start)
    with pytest.raises(ValueError, match="development flights"):
        previous_arrival_canary(target, schedule, cfg, checkpoint=1, tz=TZ)


@pytest.mark.parametrize("model", ["majority", "hist_rate"])
def test_canary_command_rejects_baselines_that_ignore_the_future_feature(model, capsys):
    from scripts import run_leak_canary

    with pytest.raises(SystemExit) as error:
        run_leak_canary.main(["--model", model])
    assert error.value.code == 2
    assert f"invalid choice: '{model}'" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore:Skipping features without any observed values:UserWarning")
def test_canary_command_compares_same_development_folds_without_editing_features(tmp_path, monkeypatch):
    from flightdelay.analysis.canary import CANARY_COLUMN
    from scripts import run_leak_canary

    cfg = load_config()
    cfg = replace(cfg, val_months=("2024-01-01",), seeds=(0, 1),
                  paths={**cfg.paths, "processed": tmp_path, "interim": tmp_path, "reports": tmp_path})
    legs = []
    for number, day in enumerate(("2023-12-20", "2023-12-21", "2024-01-02", "2024-01-03")):
        for delayed in (False, True):
            tail = f"tail-{number}-{delayed}"
            legs.extend([
                leg(tail, "ORD", "PHX", f"{day} 16:00", f"{day} 19:30", arr_delay=60 if delayed else 0),
                leg(tail, "PHX", "ORD", f"{day} 20:00", f"{day} 23:00", delay=30 if delayed else 0),
            ])
    schedule, _ = table(*legs)
    schedule.to_parquet(tmp_path / "schedule.parquet", index=False)
    # Previous arrivals are still in the future at T-1h. Only the canary can rank this fixture.
    features = schedule.iloc[1::2][["flight_id", "sched_dep_utc", "origin", "late", "dep_delay_min"]].assign(
        g1_distance=1_000, g2_rate_carrier=0.25, g3_overdue_now=0, g4_ts=0,
        g5_prev_arr_delay=float("nan"),
    )
    path = write_features(features, cfg, 1)

    (tmp_path / "decision_tree_T1h.json").write_text('{"max_depth": 1}', encoding="utf-8")
    monkeypatch.setattr(run_leak_canary, "load_config", lambda *_: cfg)
    monkeypatch.setattr(run_leak_canary, "load_airports",
                        lambda _: pd.DataFrame({"iata": list(TZ), "tz": list(TZ.values())}))
    run_leak_canary.main(["--checkpoint", "1", "--model", "decision_tree", "--tuned-dir", str(tmp_path)])

    report = tmp_path / "analysis" / "canary_decision_tree_T1h"
    runs = pd.read_csv(report.parent / f"{report.name}_cv.csv")
    assert runs.groupby("variant")["pr_auc"].mean().to_dict() == {
        "clean": 0.5, "future_arrival": 1.0,
    }
    assert set(runs["seed"]) == {0, 1}
    assert set(runs["n_future_arrivals"]) == {4}
    assert CANARY_COLUMN not in pd.read_parquet(path).columns
    assert (report.parent / f"{report.name}_summary.csv").is_file()
    assert report.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
