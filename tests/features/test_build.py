"""Dataset build: wires G1-G5 together, enforces the contract, the leak checks and the audit.

G1 (schedule), G2 (history) and G5 (rotation) are the real builders. G3 and G4 are stand-ins
(``tests/fixtures/stub_builders.py``) until congestion (PR #19) and weather (PR #18) merge.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from flightdelay.audit import outcome_like, unaudited
from flightdelay.config import load_config
from flightdelay.features import build, history
from flightdelay.features import schedule as g1_schedule
from flightdelay.features.build import (
    CAT_COLS,
    META_COLS,
    FeatureInputs,
    MissingBuilderError,
    build_features,
    build_group_table,
    feature_groups,
    features_path,
    write_features,
)
from flightdelay.features.leak import (
    FLIGHT_OUTCOMES,
    WEATHER_OUTCOMES,
    LeakError,
    asof_col,
    assert_no_future_dependence,
)
from flightdelay.split import make_splits
from tests.fixtures.stub_builders import (
    G3_AUDIT_ROWS,
    build_g3_congestion,
    build_g4_weather,
    install_stubs,
)
from tests.fixtures.synthetic import (
    _AIRPORTS,
    make_synthetic_flights,
    make_synthetic_weather,
)

TARGET_AIRPORTS = ["ATL", "ORD"]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def flights():
    return make_synthetic_flights()


@pytest.fixture(scope="module")
def weather(flights):
    return make_synthetic_weather(flights)


@pytest.fixture
def stubs(monkeypatch):
    """Stand-ins for G3 and G4 only; G1, G2 and G5 run for real."""
    install_stubs(monkeypatch)


def _build(flights, weather, cfg, h=1, **kw):
    kw.setdefault("tz", _AIRPORTS)
    kw.setdefault("target_airports", TARGET_AIRPORTS)
    return build_features(flights, weather, cfg, h, **kw)


# ---------------------------------------------------------------- the feature table


def test_table_layout(stubs, flights, weather, cfg):
    df = _build(flights, weather, cfg)
    assert df.columns[: len(META_COLS)].tolist() == META_COLS
    feats = df.columns[len(META_COLS):]
    assert all(c[:3] in {"g1_", "g2_", "g3_", "g4_", "g5_"} for c in feats)
    # groups appear in G1..G5 order
    assert [c[:2] for c in feats] == sorted(c[:2] for c in feats)
    assert not any(c.startswith("asof__") for c in df.columns)
    assert df.index.equals(pd.RangeIndex(len(df)))


def test_targets_are_flights_from_target_airports(stubs, flights, weather, cfg):
    df = _build(flights, weather, cfg)
    expected = flights.loc[flights["origin"].isin(TARGET_AIRPORTS), "flight_id"]
    assert df["flight_id"].tolist() == expected.tolist()
    assert set(df["origin"]) == set(TARGET_AIRPORTS)


def test_default_target_airports_come_from_config_file(stubs, flights, weather, cfg, tmp_path, monkeypatch):
    # the cleaning stage names the list after n_top_airports, next to the default config
    monkeypatch.setattr(build, "DEFAULT_CONFIG", tmp_path / "default.yaml")
    (tmp_path / "airports_top7.txt").write_text("ORD\n", encoding="utf-8")
    (tmp_path / "airports_top30.txt").write_text("ATL\n", encoding="utf-8")
    seven = replace(cfg, n_top_airports=7)
    assert build.target_airports_file(seven) == tmp_path / "airports_top7.txt"
    df = build_features(flights, weather, seven, 1, tz=_AIRPORTS)
    assert set(df["origin"]) == {"ORD"}


def test_T_is_checkpoint_hours_before_departure(stubs, flights, weather, cfg, monkeypatch):
    seen = {}
    real = history.build_g2_history

    def spy(targets, flights_, T, *, cfg):
        seen["cfg"] = cfg
        seen["delta"] = (targets["sched_dep_utc"] - T).unique().tolist()
        return real(targets, flights_, T, cfg=cfg)

    monkeypatch.setattr(history, "build_g2_history", spy)
    # a different split, still valid for make_splits (development ends with the March fold),
    # to see that it is the configuration G2 receives
    custom = replace(cfg, val_months=cfg.val_months[:-1],
                     dev_end=pd.Timestamp(cfg.val_months[-1], tz="UTC") - pd.Timedelta(seconds=1))
    make_splits(flights, custom)
    _build(flights, weather, custom, h=0.5)
    assert seen["cfg"] is custom
    assert seen["delta"] == [pd.Timedelta(minutes=30)]


def test_cat_cols_are_categorical(stubs, flights, weather, cfg):
    df = _build(flights, weather, cfg)
    assert CAT_COLS == ["g1_carrier", "g1_origin", "g1_dest"]
    for c in CAT_COLS:
        assert isinstance(df[c].dtype, pd.CategoricalDtype), c


def test_feature_groups_by_prefix(stubs, flights, weather, cfg):
    df = _build(flights, weather, cfg)
    groups = feature_groups(df)
    assert list(groups) == ["G1", "G2", "G3", "G4", "G5"]
    assert all(groups.values())
    assert groups["G5"][0] == "g5_has_prev_leg"
    assert sum(len(v) for v in groups.values()) == len(df.columns) - len(META_COLS)


def test_meta_not_in_features(stubs, flights, weather, cfg):
    df = _build(flights, weather, cfg)
    feats = {c for cols in feature_groups(df).values() for c in cols}
    assert not feats & set(META_COLS)


def test_every_feature_is_audited(stubs, flights, weather, cfg):
    df = _build(flights, weather, cfg)
    assert unaudited([c for cols in feature_groups(df).values() for c in cols]) == []


def test_no_outcome_like_in_features(stubs, flights, weather, cfg):
    df = _build(flights, weather, cfg)
    assert outcome_like([c for cols in feature_groups(df).values() for c in cols]) == []


# ---------------------------------------------------------------- refusing bad builders


def test_g1_receives_the_time_zones(stubs, flights, weather, cfg, monkeypatch):
    seen = {}
    real = g1_schedule.build_g1_schedule

    def spy(targets, *, tz):  # PR #14: build_g1_schedule(targets, *, tz)
        seen["tz"] = tz
        return real(targets, tz=tz)

    monkeypatch.setattr(g1_schedule, "build_g1_schedule", spy)
    df = _build(flights, weather, cfg)
    assert seen["tz"] == _AIRPORTS
    # G1's local hour uses those zones (Chicago is UTC-6 in early March)
    ord_row = df.loc[df["origin"].eq("ORD")].iloc[0]
    assert ord_row["g1_hour_local"] == ord_row["sched_dep_utc"].tz_convert("America/Chicago").hour


def test_missing_builder_names_group_and_module(stubs, flights, weather, cfg, monkeypatch):
    # G1 is merged, so make its module unimportable (a None entry makes import raise
    # ModuleNotFoundError for that name, as for a module that was never written)
    monkeypatch.setitem(__import__("sys").modules, "flightdelay.features.schedule", None)
    with pytest.raises(MissingBuilderError, match=r"G1.*flightdelay\.features\.schedule"):
        _build(flights, weather, cfg)


def test_misaligned_output_is_refused(flights, weather, cfg, monkeypatch):
    def shifted(targets, flights_, T, window_h=3):
        out = build_g3_congestion(targets, flights_, T, window_h)
        out.index = out.index + 1
        return out

    install_stubs(monkeypatch, G3=(shifted, G3_AUDIT_ROWS))
    with pytest.raises(ValueError, match="G3.*index"):
        _build(flights, weather, cfg)


def test_wrong_prefix_is_refused(flights, weather, cfg, monkeypatch):
    def renamed(targets, flights_, T, window_h=3):
        out = build_g3_congestion(targets, flights_, T, window_h)
        return out.rename(columns=lambda c: c.replace("g3_", "g9_"))

    install_stubs(monkeypatch, G3=(renamed, G3_AUDIT_ROWS))
    with pytest.raises(ValueError, match="G3.*g3_"):
        _build(flights, weather, cfg)


def test_missing_asof_stamps_are_refused(stubs, flights, weather, cfg, monkeypatch):
    """A builder that drops one of its stamps is refused, not trusted."""
    real = history.build_g2_history

    def unstamped(targets, flights_, T, *, cfg):
        return real(targets, flights_, T, cfg=cfg).drop(columns=asof_col("g2_rate_route"))

    monkeypatch.setattr(history, "build_g2_history", unstamped)
    with pytest.raises(LeakError, match=r"(?s)G2.*missing as-of column"):
        _build(flights, weather, cfg)


def test_leaky_builder_is_refused(flights, weather, cfg, monkeypatch):
    def peek(targets, weather_, T, max_age_h=3):  # stamps honestly, but reads the future
        return build_g4_weather(targets, weather_, T + pd.Timedelta(hours=2), max_age_h)

    install_stubs(monkeypatch, G4=(peek, [("g4_wind_kt", "s", "observed-by-T", "x"),
                                          ("g4_wx_missing", "s", "observed-by-T", "x")]))
    with pytest.raises(LeakError, match=r"(?s)G4.*as-of after T"):
        _build(flights, weather, cfg)


def test_unaudited_feature_is_refused(flights, weather, cfg, monkeypatch):
    def extra(targets, flights_, T, window_h=3):
        out = build_g3_congestion(targets, flights_, T, window_h)
        out["g3_extra"] = 1.0
        out[asof_col("g3_extra")] = T.astype("datetime64[ns, UTC]")
        return out

    install_stubs(monkeypatch, G3=(extra, G3_AUDIT_ROWS))
    with pytest.raises(ValueError, match="unaudited.*g3_extra"):
        _build(flights, weather, cfg)


def test_outcome_like_feature_is_refused(flights, weather, cfg, monkeypatch):
    install_stubs(monkeypatch, G3=(build_g3_congestion,
                                   [("g3_deps_last3h", "s", "outcome-like", "deliberately wrong")]))
    with pytest.raises(ValueError, match="outcome-like.*g3_deps_last3h"):
        _build(flights, weather, cfg)


# ---------------------------------------------------------------- end-to-end leak test


_cfg = load_config()
# every checkpoint the project uses: the model checkpoints plus the time-curve analysis
CHECKPOINTS = sorted(set(_cfg.checkpoint_hours) | set(_cfg.time_curve_hours), reverse=True)


def test_checkpoints_cover_config():
    assert CHECKPOINTS == [12, 6, 3, 1, 0.5]


@pytest.mark.parametrize("hours", CHECKPOINTS)
def test_end_to_end_leak(stubs, flights, weather, cfg, hours):
    """The key leak test: scramble everything after each target's T, rebuild all groups, and
    require every feature to stay the same. It runs once per input, the others kept clean:
    the cleaned flights (whose rows after T are also dropped and added, because a flight not
    departed by T may still be cancelled), the raw schedule (rows known in advance, so only
    its outcomes are scrambled) and the weather."""
    schedule = flights.assign(cancelled=flights.index % 9 == 4)  # every ninth leg cancelled
    for c in ["actual_dep_utc", "actual_arr_utc", "dep_delay_min", "arr_delay_min"]:
        schedule.loc[schedule["cancelled"], c] = pd.NA
    cleaned = flights.loc[~schedule["cancelled"]]
    targets = cleaned.loc[cleaned["origin"].isin(TARGET_AIRPORTS)]
    T = targets["sched_dep_utc"] - pd.Timedelta(hours=hours)

    def via_flights(t, events, T):
        return build_group_table(t, T, FeatureInputs(events, weather, _AIRPORTS, schedule), cfg)

    def via_schedule(t, events, T):
        return build_group_table(t, T, FeatureInputs(cleaned, weather, _AIRPORTS, events), cfg)

    def via_weather(t, events, T):
        return build_group_table(t, T, FeatureInputs(cleaned, events, _AIRPORTS, schedule), cfg)

    seed = int(hours * 10)
    assert_no_future_dependence(via_flights, targets, cleaned, T, FLIGHT_OUTCOMES,
                                sample=15, seed=seed, tz=_AIRPORTS)
    assert_no_future_dependence(via_schedule, targets, schedule, T, FLIGHT_OUTCOMES,
                                sample=15, seed=seed, tz=_AIRPORTS, rows_known_in_advance=True)
    assert_no_future_dependence(via_weather, targets, weather, T, WEATHER_OUTCOMES,
                                sample=15, seed=seed, tz=_AIRPORTS)


@pytest.mark.parametrize("hours", [6, 1])
def test_end_to_end_leak_fails_without_the_raw_schedule(stubs, flights, weather, cfg, hours):
    """Without a schedule, G3 and G5 fall back to the cleaned flights, which uses which of its
    rows exist after T. The build is meant to fail the leak check that way (tests only)."""
    targets = flights.loc[flights["origin"].isin(TARGET_AIRPORTS)]
    T = targets["sched_dep_utc"] - pd.Timedelta(hours=hours)

    def via_flights(t, events, T):
        return build_group_table(t, T, FeatureInputs(events, weather, _AIRPORTS), cfg)

    with pytest.raises(LeakError, match="g5_"):
        assert_no_future_dependence(via_flights, targets, flights, T, FLIGHT_OUTCOMES,
                                    sample=15, seed=int(hours * 10), tz=_AIRPORTS)


# ---------------------------------------------------------------- raw schedule from raw BTS rows
#
# Raw rows go through the cleaner's clean_bts_with_schedule, so the build sees the schedule
# exactly as the clean stage writes it. On 2024-01-15 aircraft 323NV flies DEN->ORD 11:00Z, then
# ORD->ATL at 16:00Z, which pushes back at 16:05Z and is cancelled, then the target ATL->ORD at
# 20:00Z. N100AA's ORD->ATL at 20:00Z is a target at ORD. At T-1h, T = 19:00Z.

def _raw_leg(tail, flight_num, origin, dest, crs_dep, elapsed, **kw):
    return {
        "FlightDate": "2024-01-15", "Reporting_Airline": "G4", "Tail_Number": tail,
        "Flight_Number_Reporting_Airline": str(flight_num), "Origin": origin, "Dest": dest,
        "CRSDepTime": crs_dep, "DepTime": None, "DepDelay": 0.0, "CRSArrTime": None,
        "ArrDelay": 0.0, "CRSElapsedTime": float(elapsed), "Cancelled": 0.0, "Diverted": 0.0,
        "Distance": 600.0, "DivReachedDest": None, "DivArrDelay": None,
    } | kw


@pytest.fixture(scope="module")
def raw_case(cfg):
    from flightdelay.clean import clean_bts_with_schedule

    raw = pd.DataFrame([
        _raw_leg("323NV", 100, "DEN", "ORD", "0400", 150),
        _raw_leg("323NV", 101, "ORD", "ATL", "1000", 120, Cancelled=1.0, DepDelay=5.0, ArrDelay=None),
        _raw_leg("323NV", 102, "ATL", "ORD", "1500", 150),
        _raw_leg("100AA", 200, "ORD", "ATL", "1400", 120, Tail_Number="N100AA"),
    ])
    raw["DivReachedDest"] = raw["DivReachedDest"].astype("Int8")
    airports = pd.DataFrame({"iata": list(_AIRPORTS), "tz": list(_AIRPORTS.values())})
    flights, schedule, _ = clean_bts_with_schedule(raw, airports, cfg)
    return flights, schedule, make_synthetic_weather(flights)


def _by_flight_num(df, flights, num):
    fid = flights.loc[flights["flight_num"].eq(num), "flight_id"].item()
    return df.set_index("flight_id").loc[fid]


def test_raw_schedule_reaches_congestion_and_rotation(raw_case, cfg, monkeypatch):
    flights, schedule, weather = raw_case
    seen = {}

    def spy(targets, events, T, window_h=3):
        seen["events"] = events
        return build_g3_congestion(targets, events, T, window_h)

    install_stubs(monkeypatch, G3=(spy, G3_AUDIT_ROWS))
    df = _build(flights, weather, cfg, schedule=schedule)

    assert seen["events"]["cancelled"].tolist() == [False, True, False, False]
    assert 101 not in flights["flight_num"].tolist()  # the cancelled leg is no target
    # congestion sees the pushback at ORD (16:05Z, inside 16:00-19:00Z)
    assert _by_flight_num(df, flights, 200)["g3_deps_last3h"] == 1
    # rotation: the previous leg is the cancelled ORD->ATL, which had departed by T
    r = _by_flight_num(df, flights, 102)
    assert r["g5_sched_turn_min"] == 120
    assert r["g5_prev_departed_by_T"] == 1
    assert r["g5_prev_dep_delay"] == 5
    assert r["g5_prev_arrived_by_T"] == 0


# ---------------------------------------------------------------- saving


@pytest.mark.parametrize("h, name", [(6, "features_T6h.parquet"), (1, "features_T1h.parquet"),
                                     (0.5, "features_T0.5h.parquet"), (6.0, "features_T6h.parquet")])
def test_features_path(cfg, h, name):
    assert features_path(cfg, h).name == name
    assert features_path(cfg, h).parent == cfg.paths["processed"]


def test_write_features_round_trip(stubs, flights, weather, cfg, tmp_path):
    local = replace(cfg, paths={**cfg.paths, "processed": tmp_path})
    df = _build(flights, weather, local)
    path = write_features(df, local, 1)
    back = pd.read_parquet(path)
    pd.testing.assert_frame_equal(back, df)
    # what the benchmark loader does: filter on sched_dep_utc, take ^g[1-5]_ columns
    filtered = pd.read_parquet(path, filters=[("sched_dep_utc", "<=", local.dev_end)])
    assert filtered.filter(regex=r"^g[1-5]_").shape[1] == len(df.columns) - len(META_COLS)
    assert not np.isinf(back.select_dtypes("number").to_numpy(dtype="float64")).any()


def _run_features_stage(raw_case, cfg, tmp_path, monkeypatch, *, write_schedule=True):
    import sys

    from scripts import build_dataset

    flights, schedule, weather = raw_case
    interim, processed, reports = tmp_path / "interim", tmp_path / "processed", tmp_path / "reports"
    interim.mkdir()
    flights.to_parquet(interim / "flights.parquet", index=False)
    weather.to_parquet(interim / "weather.parquet", index=False)
    if write_schedule:
        schedule.to_parquet(interim / "schedule.parquet", index=False)
    airports_file = tmp_path / "airports_top2.txt"
    airports_file.write_text("ATL\nORD\n", encoding="utf-8")
    monkeypatch.setattr(build_dataset, "load_config", lambda _: replace(
        cfg, paths={**cfg.paths, "interim": interim, "processed": processed, "reports": reports}))
    monkeypatch.setattr(build_dataset, "load_airports", lambda _: pd.DataFrame(
        {"iata": list(_AIRPORTS), "tz": list(_AIRPORTS.values())}))
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--stage", "features", "--checkpoint", "6",
                                      "--checkpoint", "1", "--airports-file", str(airports_file)])
    build_dataset.main()
    return processed, reports


def test_features_stage_writes_tables_and_audit(stubs, raw_case, cfg, tmp_path, monkeypatch):
    processed, reports = _run_features_stage(raw_case, cfg, tmp_path, monkeypatch)
    flights = raw_case[0]
    for name in ["features_T6h.parquet", "features_T1h.parquet"]:
        df = pd.read_parquet(processed / name)
        assert set(df["origin"]) == set(TARGET_AIRPORTS)
        assert feature_groups(df)["G5"]
    # at T-1h the cancelled leg's pushback is visible, at T-6h it is not
    assert _by_flight_num(pd.read_parquet(processed / "features_T1h.parquet"), flights, 102)[
        "g5_prev_departed_by_T"] == 1
    assert _by_flight_num(pd.read_parquet(processed / "features_T6h.parquet"), flights, 102)[
        "g5_prev_departed_by_T"] == 0
    assert (reports / "tables" / "column_audit.md").is_file()


def test_features_stage_fails_without_the_raw_schedule(stubs, raw_case, cfg, tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="schedule.parquet"):
        _run_features_stage(raw_case, cfg, tmp_path, monkeypatch, write_schedule=False)
    assert not (tmp_path / "processed").exists()


