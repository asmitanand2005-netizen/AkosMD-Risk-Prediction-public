"""Step 3g: the whole adapter on a synthetic export (the Phase 3 check, design section 5)."""
import shutil

import pandas as pd
import pytest

from akosmd_risk.adapters.akosmd_v0.run import adapt, summary, write
from akosmd_risk.schema import validate
from akosmd_risk.synth.export import RAW_FILES

from helpers import expected_disposition

DROP_REASONS = {"test_account", "unknown_member", "missing_required", "bad_dates", "duplicate", "unknown_test",
                "specimen_rejected", "censored_value", "unknown_unit", "ambiguous_unit", "implausible_value",
                "implausible_bp", "device_clock", "cancelled", "unknown_status", "unparseable_time", "time_order",
                "conflicting_result", "superseded_before_visible", "after_leaving", "before_birth",
                "conflicting_reading", "not_dispensed", "unreadable_result", "no_usable_measure", "member_dropped"}


@pytest.fixture(scope="module")
def result(synthetic):
    return adapt(synthetic["raw_dir"])


def test_canonical_tables_pass_validate(result):
    assert validate(result.tables) == []


def test_rows_in_equal_rows_used_plus_rows_dropped(result, synthetic):
    s = summary(result)
    assert set(s.index) == set(RAW_FILES)
    for name in RAW_FILES:
        rows_in = len(pd.read_csv(synthetic["raw_dir"] / name, dtype=str, keep_default_na=False))
        assert s.loc[name, "rows_in"] == rows_in == s.loc[name, "used"] + s.loc[name, "dropped"], name
    assert set(result.log.loc[result.log["disposition"] == "dropped", "reason"]) <= DROP_REASONS


def test_every_line_agrees_with_the_answer_key(result, synthetic):
    """The Phase 3 check: keep and fix lines are used, superseded lines are used as earlier
    versions, drop lines are dropped for the same reason."""
    key = synthetic["export"].key
    log = result.log
    for name in RAW_FILES:
        k = key[key["file"] == name].reset_index(drop=True)
        g = log[log["file"] == name].reset_index(drop=True)
        assert (g["line"].to_numpy() == k["line"].to_numpy()).all()
        got = g["reason"].replace("", "used")
        disagree = got.to_numpy() != expected_disposition(k).to_numpy()
        assert not disagree.any(), (name, pd.concat([k[disagree], got[disagree]], axis=1).head())


def test_ifcc_amended_originals_below_the_floor_agree_with_the_answer_key(tmp_path):
    """Rare at the configured rates, so the export is run with every HbA1c in mmol/mol and many
    amended reports: a swap that prints 12 to 19 mmol/mol (41 as 14) must be dropped as
    ambiguous_unit by the adapter and expected so by the key. Only the HbA1c rows are compared: so
    many amended glucose results unsettle the mislabelled lab-months' unit vote, which this is not about."""
    from akosmd_risk.synth.body import simulate_body
    from akosmd_risk.synth.care import simulate_care
    from akosmd_risk.synth.config import load_config
    from akosmd_risk.synth.export import export_raw, write_export
    from akosmd_risk.synth.population import make_population
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = 400, 5
    cfg["export"]["hba1c_ifcc"], cfg["export"]["lab_amended"] = 1.0, 0.5
    members = make_population(cfg)
    body = simulate_body(cfg, members)
    export = export_raw(cfg, members, body, simulate_care(cfg, members, body))
    write_export(export, tmp_path)
    log = adapt(tmp_path).log
    name = "lab_reports.csv"
    k = export.key[export.key["file"] == name].reset_index(drop=True)
    g = log[log["file"] == name].reset_index(drop=True)
    raw = pd.read_csv(tmp_path / name, dtype=str, keep_default_na=False)
    ifcc = (raw["unit"] == "mmol/mol").to_numpy()
    got, want = g["reason"].replace("", "used").to_numpy(), expected_disposition(k).to_numpy()
    bad = ifcc & (got != want)
    assert not bad.any(), pd.concat([raw[bad], k[bad], g[bad]], axis=1).head()
    low = (pd.to_numeric(raw["result"].str.replace(r" [HL]$", "", regex=True), errors="coerce") < 20).to_numpy()
    assert (ifcc & low & (want == "ambiguous_unit")).any(), "the case occurs"


def test_nothing_was_left_unmapped(result, synthetic):
    """Every planted spelling is in the reference tables. The only unmapped values are the genders the
    export writes for members whose sex is not recorded ("Other", "Not specified", "Prefer not to say"; a blank is not counted)."""
    others = {k: v for k, v in result.unknown.items() if k != "member sex"}
    assert all(not v for v in others.values()), others
    raw = pd.read_csv(synthetic["raw_dir"] / "members.csv", dtype=str, keep_default_na=False)
    key = synthetic["export"].key
    planted = raw["gender"][key.loc[key["file"] == "members.csv", "mess"].str.contains("gender_not_recorded").to_numpy()]
    assert result.unknown["member sex"] == planted[planted != ""].value_counts().to_dict()


def test_the_adapter_never_reads_the_hidden_truth(result, synthetic, tmp_path):
    """Same output from a folder holding only the raw files."""
    for name in RAW_FILES:
        shutil.copy(synthetic["raw_dir"] / name, tmp_path / name)
    again = adapt(tmp_path)
    for name, df in result.tables.items():
        pd.testing.assert_frame_equal(df, again.tables[name], obj=name)


def test_every_member_and_event_is_accounted_for(result, synthetic):
    members = synthetic["members"]
    assert len(result.tables["members"]) == len(members)
    care = synthetic["care"]
    assert result.tables["diagnoses"].shape[0] == len(care.consults), "no consult is lost"


def test_write_produces_the_tables_log_and_summary(result, tmp_path):
    write(result, tmp_path)
    for name in result.tables:
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"{name}.parquet"), result.tables[name],
                                      check_dtype=False, obj=name)
    assert len(pd.read_csv(tmp_path / "_row_log.csv")) == len(result.log)
    assert (tmp_path / "_summary.csv").exists()


def test_test_accounts_in_event_files_and_events_of_dropped_members_get_their_own_reasons(synthetic, tmp_path):
    """An outside review (16 Oct 2026): a test account seen only in an event file was called unknown_member, and
    events of a member dropped for their own row (here a blank date of birth) looked like an ID mismatch."""
    for name in RAW_FILES:
        shutil.copy(synthetic["raw_dir"] / name, tmp_path / name)
    members = pd.read_csv(tmp_path / "members.csv", dtype=str, keep_default_na=False)
    labs = pd.read_csv(tmp_path / "lab_reports.csv", dtype=str, keep_default_na=False)
    real = labs[~labs["mem_ref"].str.startswith("TEST")].iloc[0]
    members.loc[members["mem_ref"] == real["mem_ref"], "dob"] = ""
    extra = [real.to_dict() | {"mem_ref": "TEST0042", "report_id": "LRTEST"}]
    pd.concat([labs, pd.DataFrame(extra)], ignore_index=True).to_csv(tmp_path / "lab_reports.csv", index=False)
    members.to_csv(tmp_path / "members.csv", index=False)
    log = adapt(tmp_path).log
    lab = log[log["file"] == "lab_reports.csv"].reset_index(drop=True)
    assert lab["reason"].iloc[-1] == "test_account"
    ref = pd.read_csv(tmp_path / "lab_reports.csv", dtype=str, keep_default_na=False)["mem_ref"]
    theirs = lab[(ref == real["mem_ref"]).to_numpy()]
    assert len(theirs) and set(theirs["reason"]) == {"member_dropped"}


def test_empty_event_files_give_empty_valid_tables(synthetic, tmp_path):
    """A file with only its header (no consults this month, say) must not crash the run."""
    for name in RAW_FILES:
        df = pd.read_csv(synthetic["raw_dir"] / name, dtype=str, keep_default_na=False)
        (df if name == "members.csv" else df.iloc[:0]).to_csv(tmp_path / name, index=False)
    result = adapt(tmp_path)
    assert validate(result.tables) == []
    assert all(len(result.tables[t]) == 0 for t in ("lab_results", "vitals", "prescriptions", "diagnoses"))


def test_an_event_with_a_blank_reference_stays_unknown_member(synthetic, tmp_path):
    """A blank reference names no member, even when the members file also has a blank-reference row."""
    for name in RAW_FILES:
        shutil.copy(synthetic["raw_dir"] / name, tmp_path / name)
    members = pd.read_csv(tmp_path / "members.csv", dtype=str, keep_default_na=False)
    labs = pd.read_csv(tmp_path / "lab_reports.csv", dtype=str, keep_default_na=False)
    pd.concat([members, members.iloc[[0]].assign(mem_ref="")], ignore_index=True).to_csv(
        tmp_path / "members.csv", index=False)
    pd.concat([labs, labs.iloc[[0]].assign(mem_ref="", report_id="LRBLANK")], ignore_index=True).to_csv(
        tmp_path / "lab_reports.csv", index=False)
    log = adapt(tmp_path).log
    assert log.loc[log["file"] == "members.csv", "reason"].iloc[-1] == "missing_required"
    assert log.loc[log["file"] == "lab_reports.csv", "reason"].iloc[-1] == "unknown_member"


def test_every_used_row_produced_its_canonical_rows(result, synthetic):
    """An independent reconciliation (second-pass outside review, 16 Oct 2026): rows_in = used + dropped
    holds by construction of the row log, so this counts canonical rows from the used raw rows instead.
    A lab report or a consult gives one row, an order line one row per component molecule (one if the
    brand is unmapped), and a kiosk visit or home reading one or more measures at its own moment."""
    from akosmd_risk.adapters.akosmd_v0.pharmacy import brand_key
    from akosmd_risk.adapters.akosmd_v0.reference import load_drugs
    log, t = result.log, result.tables

    def used(name):
        raw = pd.read_csv(synthetic["raw_dir"] / name, dtype=str, keep_default_na=False)
        return raw[(log.loc[log["file"] == name, "disposition"] == "used").to_numpy()]

    assert len(used("lab_reports.csv")) == len(t["lab_results"])
    assert len(used("teleconsults.csv")) == len(t["diagnoses"])
    components = load_drugs().groupby("brand_key").size()
    per_line = used("pharmacy_orders.csv")["product_name"].map(brand_key).map(components).fillna(1)
    assert per_line.sum() == len(t["prescriptions"])
    vitals = t["vitals"]
    for name, device in (("vitals_kiosk.csv", "kiosk"), ("vitals_home_bp.csv", "home_bp")):
        moments = vitals.loc[vitals["device_type"] == device, ["member_id", "event_time"]].drop_duplicates()
        assert len(used(name)) == len(moments), name


def test_members_with_sex_recorded_as_other_keep_their_history_end_to_end(synthetic, result, tmp_path):
    """Decided 16 Oct 2026: a member whose sex is recorded as other (or not at all) is kept with a null sex.
    On a copy of the export, 20 members with a creatinine result become "Other": they and every one of their
    events are kept, the tables pass validate(), the value is counted for a person, labels do not change
    (no label reads sex), and their eGFR and `demo_male` are missing while every other feature is unchanged."""
    from akosmd_risk.features.catalogue import build_features
    from akosmd_risk.labels.cohort import final_cohort
    from akosmd_risk.labels.diabetes import diabetes_labels
    from akosmd_risk.labels.hypertension import hypertension_labels

    for name in RAW_FILES:
        shutil.copy(synthetic["raw_dir"] / name, tmp_path / name)
    members = pd.read_csv(tmp_path / "members.csv", dtype=str, keep_default_na=False)
    labs = result.tables["lab_results"]
    recorded = set(result.tables["members"].dropna(subset=["sex"])["member_id"])
    chosen = sorted(set(labs.loc[labs["loinc"] == "2160-0", "member_id"]) & recorded)[:20]
    members.loc[members["mem_ref"].isin(chosen), "gender"] = "Other"
    members.to_csv(tmp_path / "members.csv", index=False)
    other = adapt(tmp_path)

    assert validate(other.tables) == []
    assert (other.log["disposition"].to_numpy() == result.log["disposition"].to_numpy()).all()
    m = other.tables["members"].set_index("member_id")
    before = result.tables["members"].set_index("member_id")["sex"]
    assert m["sex"].isna().to_dict() == (before.isna() | before.index.isin(chosen)).to_dict()
    expected = dict(result.unknown["member sex"])
    expected["Other"] = expected.get("Other", 0) + len(chosen)        # counted once per kept member
    assert other.unknown["member sex"] == expected
    for name in ("lab_results", "vitals", "prescriptions", "diagnoses"):
        pd.testing.assert_frame_equal(other.tables[name], result.tables[name])

    for task, labels in (("diabetes", diabetes_labels), ("hypertension", hypertension_labels)):
        before, after = labels(result.tables).index_dates, labels(other.tables).index_dates
        pd.testing.assert_frame_equal(before, after)
        C = final_cohort(after, task)
        cohort = C.loc[C["sampled"], ["member_id", "index_time"]].reset_index(drop=True)
        f_before, f_after = build_features(result.tables, cohort, task), build_features(other.tables, cohort, task)
        hit = f_after["member_id"].isin(chosen)
        assert hit.any() and f_after.loc[hit, "lab_egfr_last"].isna().all()
        assert (f_after.loc[hit, "lab_egfr_last_missing"] == 1).all()       # the indicator says "no eGFR"
        pd.testing.assert_frame_equal(f_after[~hit], f_before[~hit])
        assert f_after.loc[hit, "demo_male"].isna().all() and (f_after.loc[hit, "demo_male_missing"] == 1).all()
        reads_sex = ["lab_egfr_last", "lab_egfr_last_missing", "demo_male", "demo_male_missing"]
        pd.testing.assert_frame_equal(f_after.drop(columns=reads_sex), f_before.drop(columns=reads_sex))
