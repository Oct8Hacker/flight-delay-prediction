import numpy as np
import pandas as pd
import pytest

from flightdelay.config import load_config
from flightdelay.split import Splits, make_splits, time_stratified_sample


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def frame(cfg):
    # one row every 3 hours over the whole window, shuffled so nothing relies on row order
    t = pd.date_range(cfg.window_start, cfg.window_end, freq="3h", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"sched_dep_utc": t[rng.permutation(len(t))]})


def _times(frame, idx):
    return frame["sched_dep_utc"].to_numpy()[idx]


def test_returns_positional_indices(cfg, frame):
    s = make_splits(frame, cfg)
    assert isinstance(s, Splits)
    for arr in [s.dev_idx, s.test_idx, *[i for fold in s.folds for i in fold]]:
        assert arr.dtype.kind == "i"
        assert (np.diff(arr) > 0).all(), "indices must be sorted and unique"


def test_no_overlap_and_gap(cfg, frame):
    s = make_splits(frame, cfg)
    assert np.intersect1d(s.dev_idx, s.test_idx).size == 0
    gap_start = pd.Timestamp("2024-05-01", tz="UTC")
    assert _times(frame, s.dev_idx).max() < gap_start
    assert _times(frame, s.test_idx).min() >= pd.Timestamp("2024-05-02", tz="UTC")
    # nothing scheduled on the gap day ends up in dev or test
    on_gap = (frame["sched_dep_utc"] >= gap_start) & (frame["sched_dep_utc"] < cfg.test_start)
    assert on_gap.sum() > 0
    used = np.union1d(s.dev_idx, s.test_idx)
    assert np.intersect1d(np.flatnonzero(on_gap), used).size == 0


def test_dev_and_test_cover_their_periods(cfg, frame):
    s = make_splits(frame, cfg)
    t = frame["sched_dep_utc"]
    assert len(s.dev_idx) == ((t >= cfg.window_start) & (t <= cfg.dev_end)).sum()
    assert len(s.test_idx) == ((t >= cfg.test_start) & (t <= cfg.test_end)).sum()


def test_folds_forward_only(cfg, frame):
    s = make_splits(frame, cfg)
    assert len(s.folds) == len(cfg.val_months) == 4
    for train, val in s.folds:
        assert len(train) and len(val)
        assert _times(frame, train).max() < _times(frame, val).min() - pd.Timedelta(days=1)
        assert np.isin(train, s.dev_idx).all() and np.isin(val, s.dev_idx).all()


def test_val_months(cfg, frame):
    s = make_splits(frame, cfg)
    for month, (train, val) in zip(cfg.val_months, s.folds):
        start = pd.Timestamp(month, tz="UTC")
        end = start + pd.offsets.MonthBegin()
        tv = _times(frame, val)
        assert tv.min() >= start and tv.max() < end
        in_month = (frame["sched_dep_utc"] >= start) & (frame["sched_dep_utc"] < end)
        assert len(val) == in_month.sum()
        # training uses everything from the window start up to the gap before the month
        tt = _times(frame, train)
        assert tt.min() == frame["sched_dep_utc"].min()


def test_test_rows_never_in_folds(cfg, frame):
    s = make_splits(frame, cfg)
    for train, val in s.folds:
        assert np.intersect1d(train, s.test_idx).size == 0
        assert np.intersect1d(val, s.test_idx).size == 0


def test_works_on_dev_only_frame(cfg, frame):
    # the benchmark code passes a frame already filtered to dev rows
    dev = frame[frame["sched_dep_utc"] <= cfg.dev_end].reset_index(drop=True)
    s = make_splits(dev, cfg)
    assert len(s.test_idx) == 0 and len(s.dev_idx) == len(dev)


def test_rejects_naive_timestamps(cfg):
    df = pd.DataFrame({"sched_dep_utc": pd.date_range("2024-01-01", periods=3, freq="h")})
    with pytest.raises(ValueError, match="UTC"):
        make_splits(df, cfg)


def test_sample_covers_all_weeks(cfg, frame):
    idx = np.arange(len(frame))
    out = time_stratified_sample(idx, frame, frac=0.1, seed=0)
    weeks_all = frame["sched_dep_utc"].dt.tz_localize(None).dt.to_period("W").unique()
    weeks_out = frame["sched_dep_utc"].iloc[out].dt.tz_localize(None).dt.to_period("W").unique()
    assert set(weeks_out) == set(weeks_all)
    assert abs(len(out) - round(0.1 * len(idx))) <= 1


def test_sample_exact_n_subset_sorted_deterministic(cfg, frame):
    idx = np.flatnonzero(frame["sched_dep_utc"] < pd.Timestamp("2024-01-01", tz="UTC"))
    a = time_stratified_sample(idx, frame, n=500, seed=3)
    b = time_stratified_sample(idx, frame, n=500, seed=3)
    assert len(a) == 500
    assert np.isin(a, idx).all() and (np.diff(a) > 0).all()
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, time_stratified_sample(idx, frame, n=500, seed=4))


def test_sample_is_proportional_per_week(cfg, frame):
    idx = np.arange(len(frame))
    out = time_stratified_sample(idx, frame, frac=0.25, seed=1)
    weeks = frame["sched_dep_utc"].dt.tz_localize(None).dt.to_period("W")
    ratio = weeks.iloc[out].value_counts() / weeks.value_counts()
    assert ratio.min() > 0.15 and ratio.max() < 0.35


def test_sample_n_larger_than_idx_returns_all(cfg, frame):
    idx = np.arange(100)
    np.testing.assert_array_equal(time_stratified_sample(idx, frame, n=1000, seed=0), idx)


def test_sample_requires_exactly_one_of_frac_or_n(cfg, frame):
    with pytest.raises(ValueError):
        time_stratified_sample(np.arange(10), frame, seed=0)
    with pytest.raises(ValueError):
        time_stratified_sample(np.arange(10), frame, frac=0.5, n=3, seed=0)


@pytest.mark.parametrize(
    "override, match",
    [
        ({"fold_gap_days": 0}, "fold_gap_days"),
        ({"fold_gap_days": -1}, "fold_gap_days"),
        ({"test_start": pd.Timestamp("2024-05-01", tz="UTC")}, "gap day"),
        ({"test_start": pd.Timestamp("2024-05-01 23:59:59", tz="UTC")}, "gap day"),
        ({"test_end": pd.Timestamp("2024-07-01", tz="UTC")}, "window_end"),
        ({"window_start": pd.Timestamp("2024-05-01", tz="UTC")}, "window_start"),
    ],
)
def test_rejects_invalid_custom_config(cfg, frame, override, match):
    import dataclasses

    with pytest.raises(ValueError, match=match):
        make_splits(frame, dataclasses.replace(cfg, **override))


def test_wider_fold_gap_is_respected(cfg, frame):
    import dataclasses

    s = make_splits(frame, dataclasses.replace(cfg, fold_gap_days=3))
    for (train, val), month in zip(s.folds, cfg.val_months):
        start = pd.Timestamp(month, tz="UTC")
        assert _times(frame, train).max() < start - pd.Timedelta(days=3)
        assert not set(train) & set(val)
