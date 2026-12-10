"""Phase 1 check: feed deliberately broken tables to validate() and prove it
catches every case.

How these tests are organised:
- `valid_tables()` builds a tiny dataset that honours the contract. It must
  produce zero problems.
- BREAKS lists one small, deliberate breakage per row. Each test copies the
  valid data, applies one breakage, and asserts that EXACTLY the expected
  check fires (no misses, no extra noise).
- `test_every_check_is_exercised` proves every check in schema.CHECKS has at
  least one breakage, so a new check cannot be added without a test.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from akosmd_risk import schema
from akosmd_risk.schema import validate

ROOT = Path(__file__).resolve().parents[1]


def utc(*values: str) -> pd.DatetimeIndex:
    return pd.to_datetime(list(values), utc=True)


def valid_tables() -> dict[str, pd.DataFrame]:
    """Two members with a little of everything. Every row is clean."""
    members = pd.DataFrame({
        "member_id": ["M001", "M002"],
        "birth_date": utc("1985-04-12", "1972-11-30"),
        "sex": ["M", "F"],
        "corporate_client": ["CL01", "CL02"],
        "city": ["Bengaluru", None],
        "fam_hx_diabetes": pd.array([True, None], dtype="boolean"),
        "fam_hx_hypertension": pd.array([False, True], dtype="boolean"),
        "enrolled_at": utc("2022-01-10", "2022-03-01"),
        "left_at": pd.to_datetime([None, "2025-06-30"], utc=True),
    })
    lab_results = pd.DataFrame({
        "member_id": ["M001", "M001", "M001", "M001", "M002"],
        "loinc": ["4548-4", "1558-6", "2160-0", "2093-3", "4548-4"],
        "test": ["HbA1c", "FBS", "S. Creatinine", "Cholesterol, Total", "GLYCOSYLATED HB"],
        "value": [5.9, 104.0, 0.9, 196.0, 6.1],
        "unit": ["%", "mg/dL", "mg/dL", "mg/dL", "%"],
        "event_time": utc(*["2023-02-01 03:00"] * 4, "2023-03-15 04:30"),
        "available_time": utc(*["2023-02-03 10:00"] * 4, "2023-03-16 12:00"),
        "lab_partner": ["LabA", "LabA", "LabA", "LabA", None],
    })
    vitals = pd.DataFrame({
        "member_id": ["M001"] * 5 + ["M002"] * 3,
        "measure": ["sbp", "dbp", "pulse", "weight_kg", "height_cm", "sbp", "dbp", "pulse"],
        "value": [128.0, 82.0, 76.0, 74.5, 172.0, 142.0, 91.0, 70.0],
        "unit": ["mm[Hg]", "mm[Hg]", "/min", "kg", "cm", "mm[Hg]", "mm[Hg]", "/min"],
        "device_type": ["kiosk"] * 5 + ["home_bp"] * 3,
        "entry_mode": pd.Series([None] * 5 + ["device"] * 3, dtype="str"),
        "event_time": utc(*["2023-02-01 04:00"] * 5, *["2023-05-10 01:45"] * 3),
        "available_time": utc(*["2023-02-01 04:03"] * 5, *["2023-05-12 09:00"] * 3),
    })
    # Rows 0-1: one combination order split into its two molecules (same line ID).
    # Row 2: a brand not in the dictionary. Row 3: glucometer strips (no ATC).
    # Row 4: a teleconsult prescription, visible only when the note closed.
    prescriptions = pd.DataFrame({
        "member_id": ["M002", "M002", "M001", "M001", "M002"],
        "rx_source": ["pharmacy_order"] * 4 + ["teleconsult_rx"],
        "rx_line_id": ["O1", "O1", "O2", "O3", "RX1"],
        "brand": ["Telma-AM 40", "Telma-AM 40", "Unknown Tonic", "Accu-Chek Active Strips 50", "Telma 40"],
        "product_type": ["drug", "drug", None, "diabetes_supply", "drug"],
        "molecule": ["telmisartan", "amlodipine", None, None, "telmisartan"],
        "atc": ["C09CA07", "C08CA01", None, None, "C09CA07"],
        "strength_mg": [40.0, 5.0, np.nan, np.nan, 40.0],
        "quantity": [2.0, 2.0, 1.0, 1.0, 1.0],
        "units_per_pack": [15.0, 15.0, np.nan, 50.0, 15.0],
        "event_time": utc("2023-05-12 04:30", "2023-05-12 04:30", "2023-06-01 06:00", "2023-06-01 06:00",
                          "2023-07-02 05:00"),
        "available_time": utc("2023-05-12 04:30", "2023-05-12 04:30", "2023-06-01 06:00", "2023-06-01 06:00",
                              "2023-07-04 08:00"),
    })
    diagnoses = pd.DataFrame({
        "member_id": ["M002", "M002", "M001"],
        "icd10": ["I10", "I10", None],
        "dx_text": ["Essential hypertension", "Stage 1 HTN", "Acute gastritis"],
        "icd_inferred": [False, True, False],
        "event_time": utc("2023-05-11 05:00", "2023-07-02 05:00", "2023-08-20 11:00"),
        "available_time": utc("2023-05-11 05:40", "2023-07-04 08:00", "2023-08-20 11:30"),
    })
    return {
        "members": members,
        "lab_results": lab_results,
        "vitals": vitals,
        "prescriptions": prescriptions,
        "diagnoses": diagnoses,
    }


def checks_fired(tables) -> set[str]:
    return {p.check for p in validate(tables)}


def add_row(tables, table, copy_of=0, **changes):
    """Append a copy of one row (the first, by default) with some fields changed."""
    df = tables[table]
    row = df.iloc[[copy_of]].copy()
    for col, value in changes.items():
        row[col] = value
    tables[table] = pd.concat([df, row], ignore_index=True)


def setv(tables, table, row, col, value):
    """Change one cell."""
    tables[table].loc[row, col] = value


def setcol(tables, table, col, values):
    """Replace a whole column."""
    tables[table] = tables[table].assign(**{col: values})


# ---------------------------------------------------------------------------
# Baseline: the valid data really is valid
# ---------------------------------------------------------------------------

def test_valid_tables_have_no_problems():
    assert validate(valid_tables()) == []


def test_a_missing_sex_is_allowed_but_a_third_value_is_not():
    """Decided 16 Oct 2026: a member recorded as other or not recorded is kept with a null sex. A value
    other than M or F is still refused: the adapter must turn it into null, not pass it through."""
    t = valid_tables()
    setv(t, "members", 0, "sex", None)
    assert validate(t) == []
    setv(t, "members", 0, "sex", "O")
    assert [p.check for p in validate(t)] == ["not_allowed"]


def test_amended_lab_report_is_a_second_version_not_a_duplicate():
    """Guide 6.7: keep both versions; the amendment differs in value and in when it was released."""
    t = valid_tables()
    first = t["lab_results"].iloc[0]
    add_row(t, "lab_results", copy_of=0, value=first["value"] + 0.3,
            available_time=first["available_time"] + pd.Timedelta(days=4))
    assert validate(t) == []


def test_empty_tables_with_correct_types_are_valid():
    empty = {name: df.iloc[0:0] for name, df in valid_tables().items()}
    assert validate(empty) == []


def test_any_spelling_of_utc_is_accepted():
    """An outside review (16 Oct 2026): dateutil's UTC printed as "tzutc()" was refused as not UTC."""
    import datetime
    from dateutil import tz
    for zone in (tz.tzutc(), datetime.timezone.utc):
        t = valid_tables()
        setcol(t, "lab_results", "event_time", t["lab_results"]["event_time"].dt.tz_convert(zone))
        assert validate(t) == [], zone


def test_plain_bool_family_history_is_accepted():
    t = valid_tables()
    setcol(t, "members", "fam_hx_diabetes", [True, False])
    assert validate(t) == []


def test_object_text_columns_are_accepted():
    t = valid_tables()
    setcol(t, "members", "member_id", pd.Series(["M001", "M002"], dtype=object))
    assert validate(t) == []


# ---------------------------------------------------------------------------
# One deliberate breakage per row: (test id, the check that must fire, breaker)
# ---------------------------------------------------------------------------

def _drop(table, *cols):
    def f(t):
        t[table] = t[table].drop(columns=list(cols))
    return f


BREAKS = [
    # --- structure
    ("table_absent", "missing_table", lambda t: t.pop("vitals")),
    ("table_not_dataframe", "wrong_type", lambda t: t.update(diagnoses=[{"member_id": "M001"}])),
    ("lab_unit_column_dropped", "missing_columns", _drop("lab_results", "unit")),
    ("member_id_column_dropped", "missing_columns", _drop("members", "member_id")),
    ("truth_column_leaked", "extra_columns",
     lambda t: t["members"].insert(0, "_true_dm_onset", utc("2024-01-01", "2025-01-01"))),
    # Second-pass outside review (16 Oct 2026): a repeated column name used to crash validate().
    ("sex_column_repeated", "duplicate_columns",
     lambda t: t["members"].insert(1, "sex", t["members"]["sex"], allow_duplicates=True)),
    ("lab_value_column_repeated", "duplicate_columns",
     lambda t: t.update(lab_results=pd.concat([t["lab_results"], t["lab_results"][["value"]]], axis=1))),

    # --- types
    ("member_id_as_numbers", "wrong_type", lambda t: setcol(t, "members", "member_id", [1, 2])),
    ("lab_value_as_text", "wrong_type",
     lambda t: setcol(t, "lab_results", "value", ["5.9", "104", "0.9", "196", "6.1 H"])),
    ("event_time_as_text", "wrong_type",
     lambda t: setcol(t, "diagnoses", "event_time", ["2023-05-11", "2023-07-02", "2023-08-20"])),
    ("family_history_as_y_n", "wrong_type",
     lambda t: setcol(t, "members", "fam_hx_diabetes", ["Y", "N"])),
    ("icd_inferred_as_text", "wrong_type",
     lambda t: setcol(t, "diagnoses", "icd_inferred", ["no", "yes", "no"])),
    ("lab_value_as_bool", "wrong_type",
     lambda t: setcol(t, "lab_results", "value", [True] * 5)),
    ("naive_datetime", "not_utc",
     lambda t: setcol(t, "lab_results", "event_time", t["lab_results"]["event_time"].dt.tz_localize(None))),
    ("ist_datetime_not_converted", "not_utc",
     lambda t: setcol(t, "vitals", "available_time", t["vitals"]["available_time"].dt.tz_convert("Asia/Kolkata"))),
    # Values in Feb and Mar, when London is 0 hours from UTC: only the summer (July) check sees it.
    ("london_winter_values", "not_utc",
     lambda t: setcol(t, "lab_results", "event_time", t["lab_results"]["event_time"].dt.tz_convert("Europe/London"))),
    # 0 hours from UTC in 2000, +01:00 in 2023: only the check of the column's own values sees it.
    ("casablanca_2023_values", "not_utc",
     lambda t: setcol(t, "vitals", "event_time", t["vitals"]["event_time"].dt.tz_convert("Africa/Casablanca"))),

    # --- nulls and blanks
    ("lab_value_null", "null_required", lambda t: setv(t, "lab_results", 1, "value", np.nan)),
    ("birth_date_null", "null_required", lambda t: setv(t, "members", 0, "birth_date", pd.NaT)),
    ("vitals_device_null", "null_required", lambda t: setv(t, "vitals", 0, "device_type", None)),
    ("icd_inferred_null", "null_required",
     lambda t: setcol(t, "diagnoses", "icd_inferred", pd.array([False, True, None], dtype="boolean"))),
    ("city_blank_instead_of_null", "blank_string", lambda t: setv(t, "members", 1, "city", "")),
    ("dx_text_whitespace", "blank_string", lambda t: setv(t, "diagnoses", 2, "dx_text", "   ")),

    # --- allowed values and code formats
    ("sex_not_normalised", "not_allowed", lambda t: setv(t, "members", 0, "sex", "Male")),
    ("vital_measure_unknown", "not_allowed", lambda t: setv(t, "vitals", 2, "measure", "spo2")),
    ("device_type_unknown", "not_allowed", lambda t: setv(t, "vitals", 7, "device_type", "binah")),
    ("entry_mode_unknown", "not_allowed", lambda t: setv(t, "vitals", 7, "entry_mode", "typed")),
    ("rx_source_unknown", "not_allowed", lambda t: setv(t, "prescriptions", 2, "rx_source", "hospital")),
    ("product_type_unknown", "not_allowed", lambda t: setv(t, "prescriptions", 3, "product_type", "otc")),
    ("loinc_is_a_test_name", "bad_format", lambda t: setv(t, "lab_results", 0, "loinc", "HBA1C")),
    ("icd10_wrong_separator", "bad_format", lambda t: setv(t, "diagnoses", 0, "icd10", "E11-9")),
    ("atc_is_a_molecule", "bad_format", lambda t: setv(t, "prescriptions", 0, "atc", "telmisartan")),

    # --- numbers
    ("lab_value_infinite", "non_finite", lambda t: setv(t, "lab_results", 0, "value", np.inf)),
    ("strength_zero", "non_positive", lambda t: setv(t, "prescriptions", 0, "strength_mg", 0.0)),
    ("quantity_negative", "non_positive", lambda t: setv(t, "prescriptions", 2, "quantity", -1.0)),
    ("units_per_pack_zero", "non_positive", lambda t: setv(t, "prescriptions", 3, "units_per_pack", 0.0)),

    # --- keys and the two-timestamp rule
    ("lab_row_exported_twice", "duplicate_key", lambda t: add_row(t, "lab_results")),
    ("member_listed_twice", "duplicate_key", lambda t: add_row(t, "members")),
    ("vital_synced_twice", "duplicate_key", lambda t: add_row(t, "vitals")),
    # An unmapped brand cannot be split, so its line has one row with a null
    # molecule. A second null-molecule row on the same line is a duplicate.
    ("unmapped_line_split_in_two", "duplicate_key",
     lambda t: add_row(t, "prescriptions", copy_of=2, strength_mg=10.0)),
    ("note_closed_before_consult", "available_before_event",
     lambda t: setv(t, "diagnoses", 0, "available_time", pd.Timestamp("2023-05-10 05:00", tz="UTC"))),
    ("lab_reported_before_collected", "available_before_event",
     lambda t: setv(t, "lab_results", 4, "available_time", pd.Timestamp("2023-03-14", tz="UTC"))),

    # --- units and plausibility
    ("loinc_without_limits", "unknown_loinc", lambda t: setv(t, "lab_results", 0, "loinc", "2345-7")),
    ("fpg_left_in_mmol", "unit_mismatch",
     lambda t: (setv(t, "lab_results", 1, "unit", "mmol/L"), setv(t, "lab_results", 1, "value", 5.8))),
    ("weight_in_pounds", "unit_mismatch", lambda t: setv(t, "vitals", 3, "unit", "[lb_av]")),
    ("hba1c_impossible", "out_of_range", lambda t: setv(t, "lab_results", 0, "value", 70.0)),
    ("fpg_mmol_value_labelled_mg", "out_of_range", lambda t: setv(t, "lab_results", 1, "value", 5.8)),
    ("cuff_garbage_zero", "out_of_range",
     lambda t: (setv(t, "vitals", 0, "value", 0.0), setv(t, "vitals", 1, "value", 0.0))),
    ("cuff_garbage_300", "out_of_range", lambda t: setv(t, "vitals", 5, "value", 300.0)),
    ("home_cuff_reports_height", "measure_not_on_device",
     lambda t: add_row(t, "vitals", member_id="M002", measure="height_cm", value=160.0, unit="cm",
                       device_type="home_bp")),
    ("kiosk_reading_typed_in", "entry_mode_on_kiosk", lambda t: setv(t, "vitals", 0, "entry_mode", "manual")),
    ("bp_fields_swapped", "sbp_not_above_dbp",
     lambda t: (setv(t, "vitals", 5, "value", 91.0), setv(t, "vitals", 6, "value", 142.0))),

    # --- table-specific rules
    ("order_time_uses_delivery", "order_time_mismatch",
     lambda t: setv(t, "prescriptions", 2, "available_time", pd.Timestamp("2023-06-03 10:00", tz="UTC"))),
    ("combination_not_split", "unclassified_atc",
     lambda t: (setv(t, "prescriptions", 0, "atc", "C09DB04"), setv(t, "prescriptions", 1, "atc", "C09DB04"))),
    ("atc_without_class", "unclassified_atc", lambda t: setv(t, "prescriptions", 4, "atc", "V03AE02")),
    ("molecule_without_atc", "incomplete_mapping",
     lambda t: setv(t, "prescriptions", 2, "molecule", "tonic extract")),
    ("drug_without_atc", "incomplete_mapping", lambda t: setv(t, "prescriptions", 2, "product_type", "drug")),
    ("combination_rows_disagree_on_quantity", "line_inconsistent",
     lambda t: setv(t, "prescriptions", 1, "quantity", 3.0)),
    ("combination_rows_disagree_on_pack_size", "line_inconsistent",
     lambda t: setv(t, "prescriptions", 1, "units_per_pack", 30.0)),
    ("combination_rows_disagree_on_time", "line_inconsistent",
     lambda t: (setv(t, "prescriptions", 1, "event_time", pd.Timestamp("2023-05-13", tz="UTC")),
                setv(t, "prescriptions", 1, "available_time", pd.Timestamp("2023-05-13", tz="UTC")))),
    ("inferred_flag_without_code", "inferred_without_code",
     lambda t: setv(t, "diagnoses", 2, "icd_inferred", True)),
    ("born_after_enrolment", "bad_birth_date",
     lambda t: setv(t, "members", 0, "birth_date", pd.Timestamp("2023-01-01", tz="UTC"))),
    ("left_before_joining", "left_before_joining",
     lambda t: setv(t, "members", 1, "left_at", pd.Timestamp("2021-12-31", tz="UTC"))),
    # M002 left on 2025-06-30.
    ("lab_taken_after_leaving", "event_after_leaving",
     lambda t: add_row(t, "lab_results", copy_of=4, event_time=pd.Timestamp("2025-07-10", tz="UTC"),
                       available_time=pd.Timestamp("2025-07-12", tz="UTC"))),
    ("left_at_not_utc", "not_utc",
     lambda t: setcol(t, "members", "left_at", t["members"]["left_at"].dt.tz_localize(None))),
    ("born_before_1900", "bad_birth_date",
     lambda t: setv(t, "members", 1, "birth_date", pd.Timestamp("1872-11-30", tz="UTC"))),
    ("born_at_indian_midnight", "birth_date_not_midnight",
     lambda t: setv(t, "members", 0, "birth_date", pd.Timestamp("1980-04-30 18:30", tz="UTC"))),

    # --- cross-table
    ("lab_from_unknown_member", "unknown_member", lambda t: setv(t, "lab_results", 0, "member_id", "M999")),
    ("order_from_unknown_member", "unknown_member", lambda t: setv(t, "prescriptions", 2, "member_id", "X1")),
    ("vital_before_birth", "event_before_birth",
     lambda t: (setv(t, "vitals", 4, "event_time", pd.Timestamp("1980-01-01", tz="UTC")),
                setv(t, "vitals", 4, "available_time", pd.Timestamp("1980-01-01", tz="UTC")))),
]


@pytest.mark.parametrize("expected, breaker", [(b[1], b[2]) for b in BREAKS], ids=[b[0] for b in BREAKS])
def test_break_is_caught_exactly(expected, breaker):
    t = valid_tables()
    breaker(t)
    assert checks_fired(t) == {expected}


def test_every_check_is_exercised():
    exercised = {b[1] for b in BREAKS}
    assert exercised == set(schema.CHECKS)


def test_break_ids_are_unique():
    ids = [b[0] for b in BREAKS]
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Problem records carry the right details
# ---------------------------------------------------------------------------

def test_problem_reports_table_column_and_row_count():
    t = valid_tables()
    setv(t, "lab_results", 0, "value", 70.0)
    setv(t, "lab_results", 4, "value", 1.0)
    [p] = validate(t)
    assert (p.check, p.table, p.column, p.n_rows) == ("out_of_range", "lab_results", "value", 2)
    assert str(p).startswith("lab_results.value:")


def test_many_breaks_at_once_are_all_reported():
    t = valid_tables()
    setv(t, "members", 0, "sex", "Male")
    setv(t, "vitals", 5, "value", 300.0)
    setv(t, "diagnoses", 0, "icd10", "E11-9")
    t.pop("prescriptions")
    assert checks_fired(t) == {"not_allowed", "out_of_range", "bad_format", "missing_table"}


def test_validate_does_not_modify_input():
    t = valid_tables()
    setv(t, "lab_results", 0, "value", 70.0)
    before = {k: v.copy(deep=True) for k, v in t.items()}
    validate(t)
    for name in before:
        pd.testing.assert_frame_equal(t[name], before[name])


# ---------------------------------------------------------------------------
# validate() reports, it never crashes
# ---------------------------------------------------------------------------

def _all_junk(t):
    for name, df in t.items():
        t[name] = pd.DataFrame({c: [object()] * len(df) for c in df.columns})


def _no_columns(t):
    for name in t:
        t[name] = pd.DataFrame()


@pytest.mark.parametrize("breaker", [
    lambda t: t.clear(),
    _all_junk,
    _no_columns,
    lambda t: t.update(members=None),
    _drop("members", "member_id", "birth_date"),
    _drop("vitals", "measure", "unit", "value"),
], ids=["no_tables", "all_columns_junk", "no_columns", "members_is_none",
        "members_without_ids", "vitals_without_measure_columns"])
def test_validate_never_raises(breaker):
    t = valid_tables()
    breaker(t)
    problems = validate(t)
    assert problems, "broken data must produce at least one problem"
    assert all(p.check in schema.CHECKS for p in problems)


# ---------------------------------------------------------------------------
# The schema definitions are internally consistent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("table", list(schema.TABLES.values()), ids=list(schema.TABLES))
def test_table_definition_is_consistent(table):
    names = table.column_names
    assert len(names) == len(set(names)), "duplicate column names"
    assert set(table.key) <= set(names), "key column not defined"
    for col in table.columns:
        assert col.dtype in {"str", "float", "bool", "datetime"}
        if col.allowed or col.pattern:
            assert col.dtype == "str"
        if col.positive:
            assert col.dtype == "float"
    if table.timed:
        assert {"event_time", "available_time"} <= set(names)
        assert all(table.column_names.count(c) == 1 for c in ("event_time", "available_time"))
    else:
        assert "event_time" not in names


def test_reference_values_are_consistent():
    for code, m in schema.LAB_TESTS.items():
        assert pd.Series([code]).str.fullmatch(schema.LOINC_PATTERN).all()
        assert m.low < m.high
    for m in schema.VITAL_MEASURES.values():
        assert m.low < m.high
    assert set(schema.LOINC.values()) <= set(schema.LAB_TESTS)
    for measures in schema.DEVICE_MEASURES.values():
        assert measures <= set(schema.VITAL_MEASURES)


def test_report_released_after_leaving_is_allowed():
    # Sample taken while enrolled (M002 left 2025-06-30), report released after.
    t = valid_tables()
    add_row(t, "lab_results", copy_of=4, event_time=pd.Timestamp("2025-06-29", tz="UTC"),
            available_time=pd.Timestamp("2025-07-02", tz="UTC"))
    assert validate(t) == []


def test_teleconsult_prescription_may_become_available_later():
    t = valid_tables()
    assert t["prescriptions"].loc[4, "available_time"] > t["prescriptions"].loc[4, "event_time"]
    assert validate(t) == []
