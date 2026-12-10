"""Canonical schema: the one shape every source adapter must produce.

Everything downstream (cohorts, labels, features, models) reads ONLY these
tables. Swapping synthetic data for real AkosMD exports means writing a new
adapter that emits these same tables; nothing downstream changes.

Two-timestamp rule: every clinical row carries
  event_time      when it happened in the body (sample drawn, BP measured)
  available_time  when our systems could first see it (report released,
                  reading synced, note closed)
Features built "as of" a prediction time T may only use rows with
available_time <= T.

All datetimes are timezone-aware UTC. Adapters convert from whatever the
source uses (IST strings, +05:30 offsets, epoch milliseconds).

`validate(tables)` checks a set of tables against this contract and returns a
list of Problem records. An empty list means the data honours the contract.
It never raises on bad data; it reports it. docs/data_dictionary.md is
generated from the definitions in this file.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from akosmd_risk import drugs


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Column:
    name: str
    dtype: str                     # "str", "float", "bool" or "datetime" (always UTC)
    required: bool                 # True: no nulls and no blank text allowed
    description: str
    allowed: frozenset[str] = frozenset()   # if non-empty: the only values allowed
    pattern: str = ""              # if set: every non-null value must fully match this regex
    positive: bool = False         # if True: every non-null value must be > 0


@dataclass(frozen=True)
class Table:
    name: str
    description: str
    columns: tuple[Column, ...]
    key: tuple[str, ...] = ()      # these columns together identify one row
    timed: bool = True             # has event_time / available_time

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


@dataclass(frozen=True)
class Measure:
    """Standard unit and plausibility limits for one lab test or vital sign.

    Values outside [low, high] are physiologically impossible or garbage.
    The adapter must drop them (with a reason) before data becomes canonical.
    """
    label: str
    unit: str        # UCUM unit string
    low: float
    high: float
    limits_source: str


def _times(event_means: str, available_means: str) -> tuple[Column, Column]:
    return (
        Column("event_time", "datetime", True, event_means),
        Column("available_time", "datetime", True, available_means),
    )


# ---------------------------------------------------------------------------
# Reference values: codes, units, limits
# ---------------------------------------------------------------------------

# Codes the project cares about. Kept here so features and labels agree.
LOINC = {
    "hba1c": "4548-4",        # %
    "fpg": "1558-6",          # mg/dL
    "creatinine": "2160-0",   # mg/dL
    "total_chol": "2093-3",   # mg/dL
}
ICD_DIABETES_PREFIX = "E11"
ICD_HTN_PREFIX = "I10"

# Every LOINC code allowed in lab_results, with its one standard unit.
LAB_TESTS: dict[str, Measure] = {
    "4548-4": Measure("HbA1c (NGSP)", "%", 2, 25, "guide 6.5"),
    "1558-6": Measure("Fasting plasma glucose", "mg/dL", 10, 2000, "guide 6.5"),
    "2160-0": Measure("Serum creatinine", "mg/dL", 0.05, 30, "guide 6.5"),
    "2093-3": Measure("Total cholesterol", "mg/dL", 20, 1500, "guide 6.5"),
}

VITAL_MEASURES: dict[str, Measure] = {
    "sbp": Measure("Systolic blood pressure", "mm[Hg]", 60, 280, "guide 9.3"),
    "dbp": Measure("Diastolic blood pressure", "mm[Hg]", 30, 180, "guide 9.3"),
    "pulse": Measure("Pulse rate", "/min", 25, 250, "guide 9.3"),
    "weight_kg": Measure("Body weight", "kg", 20, 300, "guide 9.3"),
    "height_cm": Measure("Height", "cm", 100, 250, "project choice, signed off by the user (clinician stand-in) 14 Oct 2026"),
}

# Which measures each device type can produce. A home BP cuff cannot weigh you.
DEVICE_MEASURES: dict[str, frozenset[str]] = {
    "kiosk": frozenset(VITAL_MEASURES),
    "home_bp": frozenset({"sbp", "dbp", "pulse"}),
}

# How a home reading was recorded (guide 9.2: keep entry methods separate). Kiosk readings have none.
ENTRY_MODES = frozenset({"device", "manual"})
RX_SOURCES = frozenset({"pharmacy_order", "teleconsult_rx"})
PRODUCT_TYPES = frozenset({"drug", "supplement", "diabetes_supply"})

LOINC_PATTERN = r"\d{1,7}-\d"
ICD10_PATTERN = r"[A-Z]\d{2}(\.[0-9A-Z]{1,4})?"
ATC_PATTERN = r"[A-Z]\d{2}([A-Z]([A-Z](\d{2})?)?)?"

EARLIEST_BIRTH = pd.Timestamp("1900-01-01", tz="UTC")


# ---------------------------------------------------------------------------
# The five canonical tables
# ---------------------------------------------------------------------------

MEMBERS = Table(
    "members",
    "One row per member of the wellness programme.",
    (
        Column("member_id", "str", True, "Stable pseudonymous member ID. Joins every other table."),
        Column("birth_date", "datetime", True, "Date of birth (midnight UTC)."),
        Column("sex", "str", False, "Sex as recorded at enrolment. Null when recorded as other or not "
               "recorded: the member is kept, and anything that needs sex (eGFR) is missing for them.",
               allowed=frozenset({"M", "F"})),
        Column("corporate_client", "str", True, "Pseudonymous employer code. Used for held-out-client validation."),
        Column("city", "str", False, "City of the member's workplace."),
        Column("fam_hx_diabetes", "bool", False, "Family history of diabetes. Null means not recorded, which is not the same as No."),
        Column("fam_hx_hypertension", "bool", False, "Family history of hypertension. Null means not recorded."),
        Column("enrolled_at", "datetime", True, "When the member joined the programme."),
        Column("left_at", "datetime", False, "When the member left the programme (job change, contract "
               "end). Null while still enrolled. Needed so leaving is not mistaken for staying healthy."),
    ),
    key=("member_id",),
    timed=False,
)

LAB_RESULTS = Table(
    "lab_results",
    "One row per lab result, mapped to LOINC and converted to the standard unit for that code. "
    "Rows sharing member, LOINC and event_time are versions of one sample (an amended report): "
    "as of a time T, use the version with the latest available_time on or before T.",
    (
        Column("member_id", "str", True, "Member the sample came from."),
        Column("loinc", "str", True, "LOINC code of the test. Must be listed in the lab tests table below.", pattern=LOINC_PATTERN),
        Column("test", "str", False, "Test name exactly as the lab wrote it, kept for tracing."),
        Column("value", "float", True, "Numeric result in the standard unit for this LOINC code."),
        Column("unit", "str", True, "UCUM unit. Must equal the standard unit for this LOINC code."),
        *_times(
            "When the sample was collected.",
            "When the lab released the report to AkosMD; for a fasting glucose labelled mg/dL up to 45, "
            "when its lab-month's results were all in (its unit is judged per lab-month).",
        ),
        Column("lab_partner", "str", False, "Lab partner that produced the result. Kept to check lab-level bias."),
    ),
    # available_time is part of the key so an amended report (same sample, corrected
    # value, released later) can sit beside the original: a prediction made before
    # the amendment must see the original (guide 6.7). Identical resends still collide.
    key=("member_id", "loinc", "event_time", "available_time"),
)

VITALS = Table(
    "vitals",
    "One row per vital sign reading, in long format (a BP reading becomes one sbp row and one dbp row).",
    (
        Column("member_id", "str", True, "Member the reading belongs to."),
        Column("measure", "str", True, "What was measured.", allowed=frozenset(VITAL_MEASURES)),
        Column("value", "float", True, "Reading in the standard unit for this measure."),
        Column("unit", "str", True, "UCUM unit. Must equal the standard unit for this measure."),
        Column("device_type", "str", True, "Which kind of device took the reading. Kept separate all the way to features.", allowed=frozenset(DEVICE_MEASURES)),
        Column("entry_mode", "str", False, "How a home reading was recorded: device (sent by the cuff) or manual "
               "(typed in by the member). Null for kiosk readings and when the source does not say.", allowed=ENTRY_MODES),
        *_times(
            "When the reading was taken on the device.",
            "When the reading reached AkosMD (kiosk sync or home app upload).",
        ),
    ),
    key=("member_id", "measure", "device_type", "event_time"),
)

PRESCRIPTIONS = Table(
    "prescriptions",
    "One row per component molecule of a medicine line. A combination brand "
    "(Telma-AM = telmisartan + amlodipine) becomes one row per molecule, sharing one rx_line_id.",
    (
        Column("member_id", "str", True, "Member the medicine is for."),
        Column("rx_source", "str", True, "Where the line comes from: an e-pharmacy order (dispensed) "
               "or a teleconsult prescription (prescribed).", allowed=RX_SOURCES),
        Column("rx_line_id", "str", True, "ID of the order or prescription line in its source. All component "
               "rows of one line share it; count distinct lines, not rows, for pill or order counts."),
        Column("brand", "str", True, "Brand name after cleaning (for example 'Telma-AM 40')."),
        Column("product_type", "str", False, "Kind of product, from the drug dictionary. Null if the brand is not "
               "in the dictionary yet.", allowed=PRODUCT_TYPES),
        Column("molecule", "str", False, "Generic molecule of this component. Null for unmapped brands and "
               "non-drug products."),
        Column("atc", "str", False, "WHO ATC code of this component (not of the combination). Its drug class "
               "comes from configs/atc_classes.csv.", pattern=ATC_PATTERN),
        Column("strength_mg", "float", False, "Strength of this component per unit (tablet), in mg, as labelled "
               "on the pack.", positive=True),
        Column("quantity", "float", False, "Packs on the line, repeated on every component row of that line.",
               positive=True),
        Column("units_per_pack", "float", False, "Tablets (or other units) per pack. Needed later for days of "
               "supply and adherence.", positive=True),
        *_times(
            "Order: when it was delivered (the dispense date). Teleconsult prescription: when the consult took place.",
            "Order: same as event_time (only a delivered order is known to have been dispensed). "
            "Teleconsult prescription: when the doctor closed the note.",
        ),
    ),
    key=("rx_source", "rx_line_id", "molecule"),
)

DIAGNOSES = Table(
    "diagnoses",
    "One row per diagnosis recorded in a teleconsult.",
    (
        Column("member_id", "str", True, "Member who was seen."),
        Column("icd10", "str", False, "ICD-10 code. Null if the doctor gave none and we could not infer one.", pattern=ICD10_PATTERN),
        Column("dx_text", "str", True, "Provisional diagnosis text as the doctor wrote it."),
        Column("icd_inferred", "bool", True, "True if icd10 was filled in by us from dx_text, not entered by the doctor."),
        *_times(
            "When the consult took place.",
            "When the doctor closed the consult note.",
        ),
    ),
    key=("member_id", "dx_text", "event_time"),
)

TABLES: dict[str, Table] = {
    t.name: t for t in (MEMBERS, LAB_RESULTS, VITALS, PRESCRIPTIONS, DIAGNOSES)
}
CLINICAL_TABLES = ("lab_results", "vitals", "prescriptions", "diagnoses")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# Every check validate() can report. Tests prove each one fires on broken data.
CHECKS: dict[str, str] = {
    "missing_table": "A canonical table is absent.",
    "missing_columns": "A table lacks columns the contract defines.",
    "extra_columns": "A table has columns the contract does not define (for example a leaked raw or truth field).",
    "duplicate_columns": "A table has two or more columns with the same name; none of them is checked further.",
    "wrong_type": "A column (or a whole table) has the wrong type.",
    "not_utc": "A datetime column is not timezone-aware UTC.",
    "null_required": "A required column has nulls.",
    "blank_string": "A text column holds empty or whitespace-only text. Missing must be null.",
    "not_allowed": "A value is outside the column's allowed set.",
    "bad_format": "A code does not match its format (LOINC, ICD-10, ATC).",
    "non_finite": "A numeric value is infinite.",
    "non_positive": "A value that must be greater than zero is not.",
    "duplicate_key": "Two or more rows share the same key.",
    "available_before_event": "A row became available before it happened.",
    "unknown_loinc": "A well-formed LOINC code that has no standard unit and limits defined.",
    "unit_mismatch": "A unit differs from the standard unit for that test or measure.",
    "out_of_range": "A value is outside the plausibility limits for that test or measure.",
    "measure_not_on_device": "A device type reports a measure it cannot take.",
    "sbp_not_above_dbp": "A BP reading has systolic not greater than diastolic.",
    "entry_mode_on_kiosk": "A kiosk reading has an entry_mode (only home readings can be typed in).",
    "order_time_mismatch": "A pharmacy order's available_time differs from its event_time.",
    "unclassified_atc": "An ATC code has no drug class in configs/atc_classes.csv (often an unsplit combination).",
    "incomplete_mapping": "molecule and atc are not both set or both null, or a drug has no ATC code.",
    "line_inconsistent": "Component rows of one medicine line disagree on member, brand, times, quantity or pack size.",
    "inferred_without_code": "icd_inferred is True but icd10 is null.",
    "bad_birth_date": "birth_date is before 1900 or after enrolled_at.",
    "birth_date_not_midnight": "birth_date is not midnight UTC (an Indian midnight stored in UTC moves birthdays a day).",
    "left_before_joining": "left_at is before enrolled_at.",
    "event_after_leaving": "A clinical event happened after the member left (a late report is fine: only event_time counts).",
    "event_before_birth": "A clinical event happened before the member was born.",
    "unknown_member": "A clinical row refers to a member_id not in members.",
}


@dataclass(frozen=True)
class Problem:
    check: str        # one of the CHECKS keys
    table: str
    column: str       # "" when the problem is about the whole table
    n_rows: int       # rows affected (0 when not about rows)
    message: str

    def __str__(self) -> str:
        return self.message


def validate(tables: dict[str, pd.DataFrame]) -> list[Problem]:
    """Return every way `tables` breaks the contract. Empty list means valid."""
    problems: list[Problem] = []
    good: dict[str, set[str]] = {}   # table -> columns that exist and have the right type

    for spec in TABLES.values():
        if spec.name not in tables:
            problems.append(Problem("missing_table", spec.name, "", 0, f"{spec.name}: missing table"))
            continue
        df = tables[spec.name]
        if not isinstance(df, pd.DataFrame):
            problems.append(Problem("wrong_type", spec.name, "", 0,
                                    f"{spec.name}: expected a DataFrame, got {type(df).__name__}"))
            continue
        good[spec.name] = _check_table(spec, df, problems)

    _check_cross_table(tables, good, problems)
    return problems


def _check_table(spec: Table, df: pd.DataFrame, problems: list[Problem]) -> set[str]:
    """Column-level and row-level checks for one table. Returns the usable columns."""
    def add(check, column, n, message):
        problems.append(Problem(check, spec.name, column, int(n), f"{spec.name}{'.' + column if column else ''}: {message}"))

    missing = [c for c in spec.column_names if c not in df.columns]
    if missing:
        add("missing_columns", "", 0, f"missing columns {missing}")
    extra = [str(c) for c in df.columns if c not in spec.column_names]
    if extra:
        add("extra_columns", "", 0, f"unexpected columns {extra}")
    # A repeated name makes df[name] a table, not a column: report it and leave those columns out.
    repeated = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
    if repeated:
        add("duplicate_columns", "", 0, f"columns named more than once {repeated}")

    # 1. Types. Only columns that pass are used by later checks, so one broken
    #    column produces one problem, not a cascade (and never a crash).
    ok: set[str] = set()
    for col in spec.columns:
        if col.name not in df.columns or col.name in repeated:
            continue
        s = df[col.name]
        type_problem = _type_problem(col, s)
        if type_problem:
            add(type_problem[0], col.name, 0, type_problem[1])
        else:
            ok.add(col.name)

    # 2. Values, column by column.
    for col in spec.columns:
        if col.name not in ok:
            continue
        s = df[col.name]
        if col.required:
            n = s.isna().sum()
            if n:
                add("null_required", col.name, n, f"{n} nulls in a required column")
        present = s.dropna()
        if col.dtype == "str":
            n = (present.astype(str).str.strip() == "").sum()
            if n:
                add("blank_string", col.name, n, f"{n} blank text values (use null for missing)")
            present = present[present.astype(str).str.strip() != ""]
        if col.allowed:
            bad = present[~present.isin(col.allowed)]
            if len(bad):
                add("not_allowed", col.name, len(bad), f"unexpected values {sorted(map(str, bad.unique()))[:5]}")
        if col.pattern:
            bad = present[~present.astype(str).str.fullmatch(col.pattern)]
            if len(bad):
                add("bad_format", col.name, len(bad), f"badly formatted codes {sorted(map(str, bad.unique()))[:5]}")
        if col.dtype == "float":
            values = present.to_numpy(dtype=float)
            n = np.isinf(values).sum()
            if n:
                add("non_finite", col.name, n, f"{n} infinite values")
            if col.positive:
                n = (values <= 0).sum()
                if n:
                    add("non_positive", col.name, n, f"{n} values not greater than zero")

    # 3. Whole-row checks.
    if spec.key and all(k in ok for k in spec.key):
        n = df.duplicated(list(spec.key)).sum()
        if n:
            add("duplicate_key", "", n, f"{n} duplicate rows on key {spec.key}")
    if spec.timed and {"event_time", "available_time"} <= ok:
        n = (df["available_time"] < df["event_time"]).sum()
        if n:
            add("available_before_event", "", n, f"{n} rows available before they happened")

    rules = {
        "members": _member_rules,
        "lab_results": _lab_rules,
        "vitals": _vital_rules,
        "prescriptions": _prescription_rules,
        "diagnoses": _diagnosis_rules,
    }
    rules[spec.name](df, ok, add)
    return ok


def _type_problem(col: Column, s: pd.Series) -> tuple[str, str] | None:
    """Return (check, message) if the series has the wrong type for this column."""
    dtype = s.dtype
    if col.dtype == "datetime":
        if isinstance(dtype, pd.DatetimeTZDtype):
            # Any spelling of UTC is accepted: the zone must be 0 hours from UTC in winter and summer
            # (2000), and at every value in the column (a zone such as Africa/Casablanca was 0 in 2000
            # but is +01:00 in 2024). Local clock times equal UTC clock times only in UTC.
            local = s.dt.tz_localize(None).to_numpy()
            in_utc = s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
            if pd.Timestamp("2000-01-01", tz=dtype.tz).utcoffset() != pd.Timedelta(0) or \
                    pd.Timestamp("2000-07-01", tz=dtype.tz).utcoffset() != pd.Timedelta(0) or \
                    ((local != in_utc) & ~pd.isna(local)).any():
                return "not_utc", f"timezone is {dtype.tz}, expected UTC"
            return None
        if pd.api.types.is_datetime64_dtype(dtype):
            return "not_utc", "datetime has no timezone, expected UTC"
        return "wrong_type", f"expected datetime, got {dtype}"
    if col.dtype == "float":
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            return None
        return "wrong_type", f"expected numeric, got {dtype}"
    if col.dtype == "bool":
        if dtype == bool or isinstance(dtype, pd.BooleanDtype):
            return None
        return "wrong_type", f"expected bool, got {dtype}"
    if col.dtype == "str":
        if isinstance(dtype, pd.StringDtype):
            return None
        if dtype == object and all(isinstance(v, str) for v in s.dropna()):
            return None
        return "wrong_type", f"expected text, got {dtype}"
    raise ValueError(f"unknown logical type {col.dtype!r} in schema")   # a bug in this file


# ---- table-specific rules. Each runs only on columns that passed type checks.

def _member_rules(df, ok, add):
    if "birth_date" in ok:
        # Ages are counted on the Indian calendar day from the stored date (labels.diabetes.age_years), so a
        # date of birth must be the date itself at midnight UTC (outside review 4, 21 Oct 2026).
        born = df["birth_date"].dropna()
        n = (born != born.dt.normalize()).sum()
        if n:
            add("birth_date_not_midnight", "birth_date", n, f"{n} birth dates not at midnight UTC")
    if {"birth_date", "enrolled_at"} <= ok:
        n = ((df["birth_date"] < EARLIEST_BIRTH) | (df["birth_date"] > df["enrolled_at"])).sum()
        if n:
            add("bad_birth_date", "birth_date", n, f"{n} birth dates before 1900 or after enrolment")
    if {"enrolled_at", "left_at"} <= ok:
        n = (df["left_at"] < df["enrolled_at"]).sum()
        if n:
            add("left_before_joining", "left_at", n, f"{n} members who left before they joined")


def _lab_rules(df, ok, add):
    if "loinc" not in ok:
        return
    loinc = df["loinc"].astype(str)
    well_formed = df["loinc"].notna() & loinc.str.fullmatch(LOINC_PATTERN)
    known = loinc.isin(LAB_TESTS)
    n = (well_formed & ~known).sum()
    if n:
        unknown = sorted(loinc[well_formed & ~known].unique())[:5]
        add("unknown_loinc", "loinc", n, f"no standard unit or limits for codes {unknown}")
    _unit_and_range(df, ok, add, "loinc", LAB_TESTS)


def _vital_rules(df, ok, add):
    plausible = _unit_and_range(df, ok, add, "measure", VITAL_MEASURES)

    if {"measure", "device_type"} <= ok:
        # Unknown measures or devices are already reported as not_allowed.
        wrong = pd.Series(False, index=df.index)
        for device, measures in DEVICE_MEASURES.items():
            wrong |= ((df["device_type"] == device) & df["measure"].isin(VITAL_MEASURES)
                      & ~df["measure"].isin(measures))
        n = wrong.sum()
        if n:
            add("measure_not_on_device", "measure", n, f"{n} readings of a measure the device cannot take")

    if {"device_type", "entry_mode"} <= ok:
        n = ((df["device_type"] == "kiosk") & df["entry_mode"].notna()).sum()
        if n:
            add("entry_mode_on_kiosk", "entry_mode", n, f"{n} kiosk readings with an entry_mode")

    # Compare systolic with diastolic taken in the same reading. Only plausible
    # values are paired, so 0/0 cuff garbage is reported once, as out_of_range.
    pair_key = ["member_id", "device_type", "event_time"]
    if set(pair_key) | {"measure", "value"} <= ok:
        usable = df[plausible]
        sbp = usable.loc[usable["measure"] == "sbp", pair_key + ["value"]].drop_duplicates(pair_key)
        dbp = usable.loc[usable["measure"] == "dbp", pair_key + ["value"]].drop_duplicates(pair_key)
        pairs = sbp.merge(dbp, on=pair_key, suffixes=("_sbp", "_dbp"))
        n = (pairs["value_sbp"] <= pairs["value_dbp"]).sum()
        if n:
            add("sbp_not_above_dbp", "value", n, f"{n} BP readings with systolic not above diastolic")


def _unit_and_range(df, ok, add, code_col, measures: dict[str, Measure]) -> pd.Series:
    """Unit must be the standard one; value must be inside the limits.

    The range check only looks at rows whose unit is correct: a value in the
    wrong unit is a unit problem, not a range problem.
    Returns a mask of rows with a known code, the right unit and a value in range.
    """
    plausible = pd.Series(False, index=df.index)
    if code_col not in ok:
        return plausible
    known = df[code_col].isin(measures)
    standard_unit = df[code_col].map({k: m.unit for k, m in measures.items()})
    unit_ok = pd.Series(True, index=df.index)
    if "unit" in ok:
        unit_ok = df["unit"] == standard_unit
        n = (known & df["unit"].notna() & ~unit_ok).sum()
        if n:
            bad = df.loc[known & df["unit"].notna() & ~unit_ok, [code_col, "unit"]].drop_duplicates()
            examples = [f"{c} in {u}" for c, u in bad.head(5).itertuples(index=False)]
            add("unit_mismatch", "unit", n, f"{n} rows in a non-standard unit, e.g. {examples}")
    if "value" in ok:
        # astype(float): on an empty table pandas 3.1 keeps the code column's
        # str dtype after map, and a float compared with str raises TypeError.
        low = df[code_col].map({k: m.low for k, m in measures.items()}).astype(float)
        high = df[code_col].map({k: m.high for k, m in measures.items()}).astype(float)
        value = df["value"].astype(float)
        check = known & unit_ok & value.notna() & np.isfinite(value)
        outside = check & ((value < low) | (value > high))
        n = outside.sum()
        if n:
            add("out_of_range", "value", n, f"{n} values outside plausibility limits")
        plausible = check & ~outside
    return plausible


def _prescription_rules(df, ok, add):
    if {"rx_source", "event_time", "available_time"} <= ok:
        orders = df["rx_source"] == "pharmacy_order"
        both = df["event_time"].notna() & df["available_time"].notna()
        n = (orders & both & (df["event_time"] != df["available_time"])).sum()
        if n:
            add("order_time_mismatch", "available_time", n, f"{n} orders where available_time differs from event_time")

    if "atc" in ok:
        atc = df["atc"]
        well_formed = atc.notna() & atc.astype(str).str.fullmatch(ATC_PATTERN)
        classes = atc[well_formed].map(drugs.classify)
        unclassified = classes.isna()
        n = unclassified.sum()
        if n:
            codes = sorted(atc[well_formed][unclassified].unique())[:5]
            add("unclassified_atc", "atc", n, f"{n} rows with no drug class for ATC codes {codes}")

    if {"molecule", "atc", "product_type"} <= ok:
        has_molecule, has_atc = df["molecule"].notna(), df["atc"].notna()
        drug_without_atc = (df["product_type"] == "drug") & ~has_atc
        n = ((has_molecule != has_atc) | drug_without_atc).sum()
        if n:
            add("incomplete_mapping", "atc", n, f"{n} rows with molecule and atc not both set (or a drug without ATC)")

    line_key = ["rx_source", "rx_line_id"]
    shared = [c for c in ("member_id", "brand", "quantity", "units_per_pack", "event_time", "available_time")
              if c in ok]
    if set(line_key) <= ok and shared:
        per_line = df.groupby(line_key, dropna=False)[shared].nunique(dropna=False)
        bad_lines = per_line[(per_line > 1).any(axis=1)].index
        n = df.set_index(line_key).index.isin(bad_lines).sum()
        if n:
            add("line_inconsistent", "rx_line_id", n, f"{n} rows in lines whose components disagree on {shared}")


def _diagnosis_rules(df, ok, add):
    if {"icd_inferred", "icd10"} <= ok:
        n = (df["icd_inferred"].fillna(False).astype(bool) & df["icd10"].isna()).sum()
        if n:
            add("inferred_without_code", "icd_inferred", n, f"{n} rows flagged inferred but with no ICD-10 code")


def _check_cross_table(tables, good, problems):
    """Checks that need members alongside a clinical table."""
    members_ok = good.get("members", set())
    if "member_id" not in members_ok:
        return
    members = tables["members"].dropna(subset=["member_id"]).drop_duplicates("member_id")
    ids = set(members["member_id"])
    check_birth = "birth_date" in members_ok
    check_left = "left_at" in members_ok
    if check_left and "enrolled_at" in members_ok:
        # A leaving date before joining is already reported as left_before_joining;
        # don't also flag every record of that member as after leaving.
        members = members.assign(left_at=members["left_at"].where(members["left_at"] >= members["enrolled_at"]))

    for name in CLINICAL_TABLES:
        ok = good.get(name, set())
        if "member_id" not in ok:
            continue
        df = tables[name]
        unknown = df["member_id"].notna() & ~df["member_id"].isin(ids)
        n = unknown.sum()
        if n:
            problems.append(Problem("unknown_member", name, "member_id", int(n),
                                    f"{name}: {n} rows for unknown members"))
        if check_birth and "event_time" in ok:
            # members is de-duplicated above, so this merge never multiplies rows
            joined = df[["member_id", "event_time"]].merge(
                members[["member_id", "birth_date"]], on="member_id", how="inner")
            n = (joined["event_time"] < joined["birth_date"]).sum()
            if n:
                problems.append(Problem("event_before_birth", name, "event_time", int(n),
                                        f"{name}: {n} events before the member was born"))
        if check_left and "event_time" in ok:
            # Only event_time is compared: a report released after leaving, for a
            # sample taken while enrolled, is normal and allowed.
            joined = df[["member_id", "event_time"]].merge(
                members[["member_id", "left_at"]], on="member_id", how="inner")
            n = (joined["event_time"] > joined["left_at"]).sum()
            if n:
                problems.append(Problem("event_after_leaving", name, "event_time", int(n),
                                        f"{name}: {n} events after the member left"))
