import pandas as pd

from flightdelay.config import load_config


def test_config_values():
    cfg = load_config()
    assert cfg.test_start == pd.Timestamp("2024-05-02", tz="UTC")
    assert cfg.dev_end == pd.Timestamp("2024-04-30 23:59:59", tz="UTC")
    assert cfg.checkpoint_hours == (6, 1)
    assert cfg.seeds == (0, 1, 2)
    assert cfg.late_threshold_min == 15
    assert len(cfg.val_months) == 4


def test_config_dates_are_ordered_with_gap_day():
    cfg = load_config()
    assert cfg.window_start < cfg.dev_end < cfg.test_start <= cfg.test_end
    # at least one full day between development data and test (brief §4.2)
    assert cfg.test_start - cfg.dev_end >= pd.Timedelta(days=1) - pd.Timedelta(seconds=1)


def test_training_budget_fits_the_two_hour_split():
    """Tuning on a 5% sample with 10 trials; every model trains on at most 1M rows in CV and test."""
    from flightdelay.models.registry import MODEL_NAMES

    cfg = load_config()
    assert cfg.tune_sample_frac == 0.05
    assert cfg.n_trials == 10
    assert set(cfg.sample_only_models) == set(MODEL_NAMES)
    assert cfg.sample_only_rows == 1_000_000
