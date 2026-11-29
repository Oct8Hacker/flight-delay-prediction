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


def test_bts_read_list_matches_reader():
    from flightdelay.data import bts

    assert tuple(bts.BTS_COLUMNS) == BTS_READ_COLUMNS


def test_reader_columns_and_audit_rows_must_match():
    rows = audit.as_rows([("A", "BTS", "known-in-advance", "why"), ("B", "BTS", "known-in-advance", "why")])
    assert [r.column for r in audit._in_reader_order(rows, ("B", "A"))] == ["B", "A"]
    with pytest.raises(ValueError, match="no audit row.*C"):
        audit._in_reader_order(rows, ("A", "B", "C"))
    with pytest.raises(ValueError, match="not read.*B"):
        audit._in_reader_order(rows, ("A",))


def test_cleaned_section_matches_flights_schema():
    assert _section("Cleaned flights")["column"].tolist() == list(FLIGHTS_SCHEMA)


def test_diversion_section_matches_reader_fields():
    from flightdelay.data import bts

    assert _section("BTS raw (diversion, schedule only)")["column"].tolist() == list(bts._DIVERSION_DTYPES)


def test_schedule_section_matches_raw_schedule_columns():
    from flightdelay.clean import clean_bts_with_schedule
    from flightdelay.config import load_config

    raw = pd.DataFrame([{
        "FlightDate": "2024-01-15", "Reporting_Airline": "G4", "Tail_Number": "323NV",
        "Flight_Number_Reporting_Airline": "42", "Origin": "LAS", "Dest": "PHX",
        "CRSDepTime": "1010", "DepTime": None, "DepDelay": None, "CRSArrTime": "1120",
        "ArrDelay": None, "CRSElapsedTime": 70.0, "Cancelled": 1.0, "Diverted": 0.0, "Distance": 255.0,
    }])
    airports = pd.DataFrame({"iata": ["LAS", "PHX"], "tz": ["America/Los_Angeles", "America/Phoenix"]})
    _, schedule, _ = clean_bts_with_schedule(raw, airports, load_config())
    section = _section("Raw schedule").set_index("column")
    assert section.index.tolist() == schedule.columns.tolist()
    for col in ["actual_dep_utc", "actual_arr_utc", "cancelled", "diverted"]:
        assert section.at[col, "audit_type"] == "outcome-like", col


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


# ---------------------------------------------------------------- committed tables are current


_REGEN = "run `python -m flightdelay.audit` and commit reports/tables/column_audit.{csv,md}"


def _md_sections(text: str) -> dict[str, str]:
    """``{"": header, title: body}`` from the markdown table, split on ``## `` headings."""
    head, *parts = text.split("\n## ")
    return {"": head, **{p.split("\n", 1)[0]: p for p in parts}}


def _generatable_sections() -> list[str]:
    """Sections this branch can generate: the static ones, and each group whose builder module
    exists here. A group without its module is skipped, so a table generated on a branch that
    has that builder does not fail here."""
    import importlib.util

    missing = {audit.GROUP_SECTIONS[g] for g, m in audit.GROUP_MODULES.items()
               if importlib.util.find_spec(m) is None}
    return [t for t in audit.sections() if t not in missing]


def test_committed_audit_tables_are_current():
    stem = audit.DEFAULT_OUT
    committed_csv = pd.read_csv(stem.with_suffix(".csv"), dtype=str, keep_default_na=False)
    committed_md = _md_sections(stem.with_suffix(".md").read_text(encoding="utf-8"))
    fresh_csv = audit_frame().astype(str)
    fresh_md = _md_sections(audit.to_markdown())

    unknown = set(committed_md) - set(fresh_md)
    assert not unknown, f"column_audit.md has sections the audit no longer has {sorted(unknown)}: {_REGEN}"
    assert committed_md[""] == fresh_md[""], f"column_audit.md header is out of date: {_REGEN}"
    stale = []
    for title in _generatable_sections():
        old = committed_csv.loc[committed_csv["section"] == title].reset_index(drop=True)
        new = fresh_csv.loc[fresh_csv["section"] == title].reset_index(drop=True)
        if not old.equals(new) or committed_md.get(title) != fresh_md[title]:
            stale.append(title)
    assert not stale, f"reports/tables/column_audit is out of date in {stale}: {_REGEN}"
