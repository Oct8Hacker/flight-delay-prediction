import numpy as np
import pandas as pd
import pytest

from flightdelay.features.schedule import (
    ASOF_PREFIX,
    G1_AUDIT_ROWS,
    G1_COLUMNS,
    KNOWN_IN_ADVANCE,
    build_g1_schedule,
)
from tests.fixtures.synthetic import make_synthetic_flights

TZ = {
    "ATL": "America/New_York",
    "ORD": "America/Chicago",
    "DEN": "America/Denver",
    "PHX": "America/Phoenix",
    "LAX": "America/Los_Angeles",
    "JFK": "America/New_York",
}


def _one(origin, sched_dep_utc, **extra):
    """A single-row targets frame in the cleaned-flights schema."""
    f = make_synthetic_flights(n_days=1, n_tails=1).iloc[[0]].copy()
    f["origin"] = pd.array([origin], dtype="string")
    f["sched_dep_utc"] = pd.Series([pd.Timestamp(sched_dep_utc, tz="UTC")], index=f.index)
    for k, v in extra.items():
        f[k] = v
    return f


def _g1(origin, ts):
    return build_g1_schedule(_one(origin, ts), tz=TZ).iloc[0]


def test_g1_columns_index_and_asof():
    targets = make_synthetic_flights()
    out = build_g1_schedule(targets, tz=TZ)
    assert out.index.equals(targets.index)
    feats = [c for c in out.columns if not c.startswith(ASOF_PREFIX)]
    assert feats == list(G1_COLUMNS)
    assert all(c.startswith("g1_") for c in feats)
    for c in feats:
        stamp = out[ASOF_PREFIX + c]
        assert str(stamp.dtype) == "datetime64[ns, UTC]"
        assert (stamp == KNOWN_IN_ADVANCE).all()
    assert not out[feats].drop(columns=["g1_distance", "g1_sched_block_min"]).isna().any().any()


def test_g1_local_hour_across_dst():
    # Chicago switches to CDT at 2024-03-10 02:00 local (08:00Z)
    assert _g1("ORD", "2024-03-09 08:30")["g1_hour_local"] == 2   # CST, UTC-6
    assert _g1("ORD", "2024-03-10 08:30")["g1_hour_local"] == 3   # CDT, UTC-5
    # Phoenix has no DST: always UTC-7
    assert _g1("PHX", "2024-01-15 15:00")["g1_hour_local"] == 8
    assert _g1("PHX", "2024-07-15 15:00")["g1_hour_local"] == 8


def test_g1_calendar_uses_origin_local_date():
    # 2024-03-06 04:30Z is still Tuesday 2024-03-05 20:30 in Los Angeles
    r = _g1("LAX", "2024-03-06 04:30")
    assert (r["g1_dow"], r["g1_month"], r["g1_hour_local"]) == (1, 3, 20)
    # 2024-03-01 04:30Z is still February in Los Angeles
    assert _g1("LAX", "2024-03-01 04:30")["g1_month"] == 2
    # 05:30Z is 00:30 next day in Atlanta (a BTS "2400"-style after-midnight departure)
    r = _g1("ATL", "2024-03-06 05:30")
    assert (r["g1_dow"], r["g1_hour_local"]) == (2, 0)


@pytest.mark.parametrize(
    "local_day, to_next, since_last",
    [
        ("2024-07-02", 2, 8),   # 2 days before Independence Day; Juneteenth (06-19) > 7 days ago -> capped 8
        ("2024-07-04", 0, 0),   # on the holiday
        ("2024-07-06", 8, 2),   # 2 days after; next holiday (Labor Day) far away -> capped 8
        ("2024-11-27", 1, 8),   # day before Thanksgiving
        ("2024-12-30", 2, 5),   # New Year 2025 ahead, Christmas behind (crosses the year)
        ("2024-03-05", 8, 8),   # no holiday within a week either side
    ],
)
def test_g1_holiday_distance(local_day, to_next, since_last):
    # noon local in New York (UTC-4/-5) -> 17:00Z is safely the same local day
    r = _g1("JFK", f"{local_day} 17:00")
    assert r["g1_days_to_next_holiday"] == to_next
    assert r["g1_days_since_holiday"] == since_last


def test_g1_types():
    out = build_g1_schedule(make_synthetic_flights(), tz=TZ)
    for c in ["g1_carrier", "g1_origin", "g1_dest"]:
        assert isinstance(out[c].dtype, pd.CategoricalDtype), c
    for c in ["g1_hour_local", "g1_dow", "g1_month", "g1_days_to_next_holiday", "g1_days_since_holiday"]:
        assert str(out[c].dtype) == "int8", c
    for c in ["g1_distance", "g1_sched_block_min"]:
        assert str(out[c].dtype) == "float32", c


def test_g1_no_outcome_columns():
    """G1 must not change when every outcome of the flight itself is scrambled."""
    targets = make_synthetic_flights()
    clean = build_g1_schedule(targets, tz=TZ)
    bad = targets.copy()
    rng = np.random.default_rng(0)
    for c in ["dep_delay_min", "arr_delay_min"]:
        bad[c] = rng.permutation(bad[c].to_numpy())
    bad["actual_dep_utc"] = bad["actual_dep_utc"] + pd.Timedelta(hours=5)
    bad["actual_arr_utc"] = bad["actual_arr_utc"] + pd.Timedelta(hours=5)
    bad["late"] = (1 - bad["late"]).astype("int8")
    bad["diverted"] = ~bad["diverted"]
    pd.testing.assert_frame_equal(clean, build_g1_schedule(bad, tz=TZ))


def test_g1_missing_timezone_raises():
    with pytest.raises(ValueError, match="DEN"):
        build_g1_schedule(_one("DEN", "2024-03-05 12:00"), tz={"ATL": "America/New_York"})


def test_g1_rejects_naive_times():
    t = _one("ATL", "2024-03-05 12:00")
    t["sched_dep_utc"] = t["sched_dep_utc"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="UTC"):
        build_g1_schedule(t, tz=TZ)


def test_g1_empty_targets():
    t = make_synthetic_flights().iloc[:0]
    out = build_g1_schedule(t, tz=TZ)
    assert len(out) == 0 and list(c for c in out.columns if not c.startswith(ASOF_PREFIX)) == list(G1_COLUMNS)


def test_g1_audit_rows_cover_every_column():
    assert [r[0] for r in G1_AUDIT_ROWS] == list(G1_COLUMNS)
    for column, source, audit_type, justification in G1_AUDIT_ROWS:
        assert audit_type in {"known-in-advance", "static"}
        assert source and justification.strip()


def test_g1_passes_shared_leak_checks():
    """Run Hrishabh's leak checks (feat/leak-test) when that module is on this branch."""
    leak = pytest.importorskip("flightdelay.features.leak")
    assert leak.KNOWN_IN_ADVANCE == KNOWN_IN_ADVANCE and leak.ASOF_PREFIX == ASOF_PREFIX
    flights = make_synthetic_flights()
    T = flights["sched_dep_utc"] - pd.Timedelta(hours=6)
    out = build_g1_schedule(flights, tz=TZ)
    leak.assert_asof_before_T(out, T)
    leak.assert_no_future_dependence(
        lambda t, e, T_: build_g1_schedule(t, tz=TZ), flights, flights, T, sample=10, tz=TZ
    )


def test_g1_duplicate_index_labels_keep_each_rows_timezone():
    # same instant, two origins, duplicate index labels: each row must use its own origin's zone
    a = _one("ORD", "2024-03-10 08:30")
    b = _one("LAX", "2024-03-10 08:30")
    targets = pd.concat([a, b])
    targets.index = [0, 0]
    out = build_g1_schedule(targets, tz=TZ)
    assert list(out.index) == [0, 0]
    assert out["g1_hour_local"].tolist() == [3, 0]  # CDT 03:30, PST 00:30
