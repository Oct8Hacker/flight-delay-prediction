import sys
import types

import pandas as pd
import pytest

from flightdelay import audit
from flightdelay.audit import (
    AUDIT_TYPES,
    BTS_READ_COLUMNS,
    AuditRow,
    as_rows,
    audit_frame,
    outcome_like,
    unaudited,
    write_audit_table,
)
from tests.fixtures.synthetic import FLIGHTS_SCHEMA, WEATHER_SCHEMA


def _section(name):
    df = audit_frame()
    return df.loc[df["section"] == name]


def test_four_audit_types():
    assert AUDIT_TYPES == ("known-in-advance", "observed-by-T", "static", "outcome-like")


def test_audit_row_rejects_unknown_type_and_blank_justification():
    with pytest.raises(ValueError, match="audit_type"):
        AuditRow("x", "src", "probably-fine", "why")
    with pytest.raises(ValueError, match="justification"):
        AuditRow("x", "src", "static", " ")


def test_g2_tuple_shape_is_accepted():
    rows = as_rows([("g2_rate_carrier", "BTS cleaned departures", "observed-by-T", "why"),
                    AuditRow("g2_other", "src", "static", "why")])
    assert rows == [AuditRow("g2_rate_carrier", "BTS cleaned departures", "observed-by-T", "why"),
                    AuditRow("g2_other", "src", "static", "why")]


def test_bts_section_covers_every_column_read():
    read = _section("BTS raw (read)")["column"].tolist()
    assert read == list(BTS_READ_COLUMNS)
    assert len(read) == 15


def test_bts_read_list_matches_reader_when_available():
    bts = pytest.importorskip("flightdelay.data.bts")  # lands with the BTS download PR
    assert tuple(bts.BTS_COLUMNS) == BTS_READ_COLUMNS


def test_cleaned_section_matches_flights_schema():
    assert _section("Cleaned flights")["column"].tolist() == list(FLIGHTS_SCHEMA)


def test_weather_section_matches_weather_schema():
    assert _section("Weather (clean_asos)")["column"].tolist() == list(WEATHER_SCHEMA)


@pytest.mark.parametrize("col", ["actual_dep_utc", "actual_arr_utc", "dep_delay_min",
                                 "arr_delay_min", "diverted", "late"])
def test_flights_own_outcomes_are_outcome_like(col):
    row = _section("Cleaned flights").set_index("column").loc[col]
    assert row["audit_type"] == "outcome-like"


@pytest.mark.parametrize("col", ["DepTime", "DepDelay", "ArrDelay", "Cancelled", "Diverted",
                                 "TaxiOut", "WheelsOff", "DepDel15", "ArrDel15", "CarrierDelay",
                                 "LateAircraftDelay"])
def test_bts_outcome_columns_are_outcome_like(col):
    df = audit_frame()
    assert df.loc[df["section"].str.startswith("BTS") & (df["column"] == col), "audit_type"].tolist() == [
        "outcome-like"
    ]


def test_schedule_columns_are_known_in_advance():
    df = _section("Cleaned flights").set_index("column")
    for col in ["carrier", "origin", "dest", "flight_num", "sched_dep_utc", "sched_arr_utc",
                "distance", "crs_elapsed_min"]:
        assert df.at[col, "audit_type"] == "known-in-advance", col


def test_no_duplicate_column_within_a_section():
    df = audit_frame()
    assert not df.duplicated(["section", "column"]).any()


def test_group_rows_are_collected_from_feature_modules(monkeypatch):
    fake = types.ModuleType("flightdelay.features.rotation")
    fake.G5_AUDIT_ROWS = [("g5_has_prev_leg", "BTS schedule: tail", "known-in-advance", "why")]
    monkeypatch.setitem(sys.modules, "flightdelay.features.rotation", fake)
    rows = _section(audit.GROUP_SECTIONS["G5"])
    assert rows["column"].tolist() == ["g5_has_prev_leg"]


def test_group_rows_must_carry_the_group_prefix(monkeypatch):
    fake = types.ModuleType("flightdelay.features.rotation")
    fake.G5_AUDIT_ROWS = [("prev_leg", "src", "observed-by-T", "why")]
    monkeypatch.setitem(sys.modules, "flightdelay.features.rotation", fake)
    with pytest.raises(ValueError, match="g5_"):
        audit_frame()


def test_unaudited_and_outcome_like_helpers(monkeypatch):
    fake = types.ModuleType("flightdelay.features.rotation")
    fake.G5_AUDIT_ROWS = [("g5_has_prev_leg", "src", "known-in-advance", "why"),
                          ("g5_bad", "src", "outcome-like", "deliberately bad")]
    monkeypatch.setitem(sys.modules, "flightdelay.features.rotation", fake)
    cols = ["g5_has_prev_leg", "g5_bad", "g5_new"]
    assert unaudited(cols) == ["g5_new"]
    assert outcome_like(cols) == ["g5_bad"]


@pytest.mark.parametrize("missing_group", [None, "G4"], ids=["all-builders", "missing-builder"])
def test_write_audit_table(tmp_path, monkeypatch, missing_group):
    for group, name in audit.GROUP_MODULES.items():
        module = None
        if group != missing_group:
            module = types.ModuleType(name)
            setattr(module, f"{group}_AUDIT_ROWS", [
                (f"{group.lower()}_example", "test source", "observed-by-T", "test justification"),
            ])
        monkeypatch.setitem(sys.modules, name, module)

    csv_path, md_path = write_audit_table(tmp_path / "column_audit")
    df = pd.read_csv(csv_path)
    assert list(df.columns) == ["section", "column", "source", "audit_type", "justification"]
    assert len(df) == len(audit_frame())
    md = md_path.read_text(encoding="utf-8")
    assert "| column | type | justification | source |" in md
    for title in audit.GROUP_SECTIONS.values():
        assert f"## {title}" in md
    placeholders = [line for line in md.splitlines() if "To be filled" in line]
    if missing_group is None:
        assert placeholders == []
    else:
        assert len(placeholders) == 1
        assert placeholders[0].startswith(f"_To be filled by the {missing_group} owner:")


def test_write_audit_table_includes_weather_rows(tmp_path):
    csv_path, md_path = write_audit_table(tmp_path / "column_audit")
    df = pd.read_csv(csv_path)
    md = md_path.read_text(encoding="utf-8")
    g4 = df.loc[df["section"].eq(audit.GROUP_SECTIONS["G4"])]
    assert len(g4) == 12
    assert set(g4["audit_type"]) == {"observed-by-T"}
    assert all(f"`{column}`" in md for column in g4["column"])
