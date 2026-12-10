"""Integration test for the Phase 2 generator, grown one step at a time.

Each step's own tests check that step alone. This file checks the hand-overs:
that the generator so far runs end to end, is reproducible, and that its
output fits what the next step and the Phase 1 data contract expect.

Steps covered so far: 2b (population), 2c (body), 2d (care), 2e (raw export).
"""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.drugs import drug_dictionary
from akosmd_risk.schema import LOINC, TABLES, validate
from akosmd_risk.synth.body import simulate_body
from akosmd_risk.synth.care import simulate_care
from akosmd_risk.synth.config import load_config, window
from akosmd_risk.synth.export import RAW_FILES, export_raw
from akosmd_risk.synth.population import make_population

DTYPES = {"str": "str", "float": "float64", "bool": "bool", "datetime": "datetime64[ns, UTC]"}


def run_so_far(n=1_500, seed=21) -> dict:
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = n, seed
    population = make_population(cfg)
    body = simulate_body(cfg, population)
    care = simulate_care(cfg, population, body)
    export = export_raw(cfg, population, body, care)
    return {"cfg": cfg, "population": population, "body": body, "care": care, "export": export}


def empty_canonical() -> dict[str, pd.DataFrame]:
    """Canonical tables with zero rows but the right column types."""
    return {
        name: pd.DataFrame({c.name: pd.Series([], dtype=DTYPES[c.dtype]) for c in spec.columns})
        for name, spec in TABLES.items()
    }


def population_as_canonical_members(pop: pd.DataFrame) -> pd.DataFrame:
    """The truth-level population expressed as the canonical members table.

    This is not the adapter (Phase 3 reads the messy export instead); it
    checks that nothing in the population is impossible to represent in the
    Phase 1 contract.
    """
    return pd.DataFrame({
        "member_id": pop["member_id"],
        "birth_date": pop["birth_date"],
        "sex": pop["sex"],
        "corporate_client": pop["corporate_client"],
        "city": pop["city"],
        "fam_hx_diabetes": pop["fam_hx_diabetes"].astype("boolean"),
        "fam_hx_hypertension": pop["fam_hx_hypertension"].astype("boolean"),
        "enrolled_at": pop["joined_at"],
        "left_at": pop["left_at"],
    })


@pytest.fixture(scope="module")
def out():
    return run_so_far()


def test_runs_and_is_reproducible(out):
    again = run_so_far()
    pd.testing.assert_frame_equal(out["population"], again["population"])
    pd.testing.assert_frame_equal(out["body"].members, again["body"].members)
    for arr in ("glyc_trend", "glyc_fluct", "sbp_trend", "sbp_fluct", "dbp_offset"):
        assert np.array_equal(getattr(out["body"], arr), getattr(again["body"], arr)), arr
    for table in ("labs", "kiosk", "home_bp", "consults", "pharmacy", "truth", "treatment"):
        pd.testing.assert_frame_equal(getattr(out["care"], table), getattr(again["care"], table))
    for name in RAW_FILES:
        pd.testing.assert_frame_equal(out["export"].files[name], again["export"].files[name])
    pd.testing.assert_frame_equal(out["export"].key, again["export"].key)


def test_population_fits_the_canonical_members_contract(out):
    tables = empty_canonical()
    tables["members"] = population_as_canonical_members(out["population"])
    assert validate(tables) == []


# ---------------------------------------------------------------- 2b -> 2c hand-over

def test_body_lines_up_with_the_population(out):
    pop, body = out["population"], out["body"]
    assert (body.members["member_idx"].to_numpy() == pop["member_idx"].to_numpy()).all()
    assert body.glyc_trend.shape[0] == len(pop)


def test_body_covers_every_enrolled_month(out):
    """Every member has finite body values in every month they are enrolled."""
    pop, body = out["population"], out["body"]
    _, end = window(out["cfg"])
    first = body.month_index(pop["joined_at"])
    last = body.month_index(pop["left_at"].fillna(end))
    glyc, sbp = body.glycaemia(), body.sbp()
    for i in range(len(pop)):
        assert np.isfinite(glyc[i, first[i]:last[i] + 1]).all(), i
        assert np.isfinite(sbp[i, first[i]:last[i] + 1]).all(), i
    assert (first >= 0).all() and (last >= first).all()


def test_onset_dates_respect_birth_and_window(out):
    pop, body = out["population"], out["body"]
    _, end = window(out["cfg"])
    for col in ("dm_onset_at", "htn_onset_at"):
        t = body.members[col]
        assert str(t.dt.tz) == "UTC", col
        assert (t.dropna() > pop.loc[t.notna(), "birth_date"]).all(), col
        assert (t.dropna() <= end).all(), col


# ---------------------------------------------------------------- 2c -> 2d -> Phase 1 contract

def care_as_canonical(pop: pd.DataFrame, care) -> dict[str, pd.DataFrame]:
    """The clean care events expressed as the five canonical tables.

    Not the adapter (Phase 3 reads the messy export of step 2e); this checks
    that everything the care layer produces can be represented in the Phase 1
    contract and passes validate().
    """
    ids = pop.set_index("member_idx")["member_id"]
    labs = care.labs
    lab_results = pd.DataFrame({
        "member_id": labs["member_idx"].map(ids).astype("str"),
        "loinc": labs["test"].map({"hba1c": LOINC["hba1c"], "fpg": LOINC["fpg"],
                                   "creatinine": LOINC["creatinine"], "total_chol": LOINC["total_chol"]}).astype("str"),
        "test": labs["test"].astype("str"),
        "value": labs["value"].astype(float),
        "unit": labs["unit"].astype("str"),
        "event_time": labs["collected_at"],
        "available_time": labs["reported_at"],
        "lab_partner": labs["lab_partner"].astype("str"),
    })
    vit = []
    units = {"sbp": "mm[Hg]", "dbp": "mm[Hg]", "pulse": "/min", "weight_kg": "kg", "height_cm": "cm"}
    for df, device, t_event, t_avail, measures in (
            (care.kiosk, "kiosk", "measured_at", "synced_at", ["sbp", "dbp", "pulse", "weight_kg", "height_cm"]),
            (care.home_bp, "home_bp", "reading_at", "uploaded_at", ["sbp", "dbp", "pulse"])):
        for m in measures:
            vit.append(pd.DataFrame({"member_id": df["member_idx"].map(ids), "measure": m, "value": df[m].astype(float),
                                     "unit": units[m], "device_type": device,
                                     # the care layer has no manual entries (the export adds them)
                                     "entry_mode": None if device == "kiosk" else "device", "event_time": df[t_event],
                                     "available_time": df[t_avail]}))
    vitals = pd.concat(vit, ignore_index=True)
    for c in ("member_id", "measure", "unit", "device_type", "entry_mode"):
        vitals[c] = vitals[c].astype("str")
    dd = drug_dictionary()
    rx = care.pharmacy.merge(dd, on="brand", how="left")
    prescriptions = pd.DataFrame({
        "member_id": rx["member_idx"].map(ids).astype("str"),
        "rx_source": pd.Series("pharmacy_order", index=rx.index).astype("str"),
        "rx_line_id": rx["order_line_id"].astype("str"),
        "brand": rx["brand"].astype("str"),
        "product_type": rx["product_type"].astype("str"),
        "molecule": rx["molecule"].astype("str"),
        "atc": rx["atc"].astype("str"),
        "strength_mg": rx["strength_mg"].astype(float),
        "quantity": rx["qty"].astype(float),
        "units_per_pack": pd.Series(np.nan, index=rx.index),
        # Order time here (not delivery): this checks the care layer's output fits the contract;
        # the adapter's timing at delivery is tested in tests/adapters (DECISIONS 14 Oct 2026).
        "event_time": rx["ordered_at"],
        "available_time": rx["ordered_at"],
    })
    c = care.consults
    diagnoses = pd.DataFrame({
        "member_id": c["member_idx"].map(ids).astype("str"),
        "icd10": c["icd10"].astype("str"),
        "dx_text": c["text"].astype("str"),
        "icd_inferred": False,
        "event_time": c["consult_at"],
        "available_time": c["note_closed_at"],
    })
    return {"members": population_as_canonical_members(pop), "lab_results": lab_results, "vitals": vitals,
            "prescriptions": prescriptions, "diagnoses": diagnoses}


def test_care_output_fits_the_canonical_contract(out):
    tables = care_as_canonical(out["population"], out["care"])
    problems = validate(tables)
    assert problems == [], [str(p) for p in problems][:10]


def test_care_lines_up_with_population_and_body(out):
    pop, care = out["population"], out["care"]
    assert (care.truth["member_idx"].to_numpy() == pop["member_idx"].to_numpy()).all()
    for table in ("labs", "kiosk", "home_bp", "consults", "pharmacy"):
        assert set(getattr(care, table)["member_idx"]) <= set(pop["member_idx"]), table


def test_known_diabetes_at_joining_only_for_true_diabetes(out):
    body, care = out["body"], out["care"]
    known = care.truth["dm_known_at_join"].to_numpy()
    truly = (body.members["glyc_state_at_join"] == "diabetes").to_numpy()
    assert not (known & ~truly).any(), "a member cannot be a known diabetic without true diabetes"


def test_diagnosed_diabetes_is_mostly_true_diabetes(out):
    """With confirmation, most new diagnoses should be true diabetes by the diagnosis date."""
    body, care = out["body"], out["care"]
    tr = care.truth
    new = tr["dm_dx_at"].notna() & ~tr["dm_known_at_join"]
    onset = body.members["dm_onset_at"]
    true_by_dx = onset.notna() & (onset <= tr["dm_dx_at"] + pd.Timedelta(days=60))
    assert new.sum() > 10
    assert (true_by_dx[new]).mean() > 0.6


# ---------------------------------------------------------------- 2d -> 2e hand-over

def test_export_accounts_for_every_care_row(out):
    """Every clean care row reaches a raw file, and the key explains every raw row."""
    care, ex = out["care"], out["export"]
    for name, table in (("lab_reports.csv", "labs"), ("vitals_kiosk.csv", "kiosk"), ("vitals_home_bp.csv", "home_bp"),
                        ("teleconsults.csv", "consults"), ("pharmacy_orders.csv", "pharmacy")):
        key = ex.key[ex.key["file"] == name]
        assert len(key) == len(ex.files[name]), name
        assert set(key.loc[key["src_table"] == table, "src_row"]) == set(range(len(getattr(care, table)))), name


def test_kept_rows_can_fill_the_canonical_contract(out):
    """The raw rows the adapter should keep, read back with the answer key, give
    canonical tables that pass validate(). Phase 3's adapter must reach the same
    result from the raw text alone; this checks the export left it possible."""
    care, ex = out["care"], out["export"]
    keep = {}
    for name, table in (("lab_reports.csv", "labs"), ("vitals_kiosk.csv", "kiosk"),
                        ("vitals_home_bp.csv", "home_bp"), ("teleconsults.csv", "consults"),
                        ("pharmacy_orders.csv", "pharmacy")):
        key = ex.key[(ex.key["file"] == name) & (ex.key["src_table"] == table)]
        rows = key.loc[~key["expect"].str.startswith(("drop:", "superseded:")), "src_row"].unique()
        keep[table] = getattr(care, table).iloc[np.sort(rows)].reset_index(drop=True)
    kept = type(care)(**{**care.__dict__, **keep})
    tables = care_as_canonical(out["population"], kept)
    # Amended reports: the corrected version sits beside the original, released later (guide 6.7).
    labs = ex.files["lab_reports.csv"]
    key = ex.key[ex.key["file"] == "lab_reports.csv"].reset_index(drop=True)
    amended = labs[labs["report_status"] == "amended"]
    assert len(amended) > 0
    when = pd.to_datetime(amended["reported_at"], format="%d-%m-%Y %H:%M").dt.tz_localize("Asia/Kolkata")
    rows = key.loc[amended.index, "src_row"].to_numpy()
    lab_rows = care_as_canonical(out["population"], type(care)(**{**care.__dict__, "labs": care.labs.iloc[rows]}))
    versions = lab_rows["lab_results"].assign(available_time=when.dt.tz_convert("UTC").to_numpy())
    tables["lab_results"] = pd.concat([tables["lab_results"], versions], ignore_index=True)
    assert validate(tables) == [], [str(p) for p in validate(tables)][:10]


def test_truth_monthly_covers_every_enrolled_month(out):
    pop, body, ex = out["population"], out["body"], out["export"]
    _, end = window(out["cfg"])
    first = body.month_index(pop["joined_at"])
    last = body.month_index(pop["left_at"].fillna(end))
    monthly = ex.truth["monthly.parquet"]
    assert len(monthly) == int((last - first + 1).sum())
    assert np.isfinite(monthly[["true_glycaemia", "true_fpg", "true_sbp", "true_dbp"]].to_numpy()).all()
