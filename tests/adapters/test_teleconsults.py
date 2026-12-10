"""Step 3f: teleconsults.csv to the canonical diagnoses table, with ICD inference (design section 3)."""
import pandas as pd
import pytest

from akosmd_risk.adapters.akosmd_v0.members import adapt_members
from akosmd_risk.adapters.akosmd_v0.reference import load_cities, load_dx_rules, load_settings
from akosmd_risk.adapters.akosmd_v0.teleconsults import adapt_teleconsults, infer_icd
from akosmd_risk.schema import validate
from akosmd_risk.synth import care as care_module

from helpers import canonical_with, expected_disposition, key_for, raw_table, read

IST = "Asia/Kolkata"
RULES = load_dx_rules()
MEMBERS = pd.DataFrame({
    "member_id": pd.Series(["AK1"], dtype="str"), "birth_date": [pd.Timestamp("1990-01-01", tz="UTC")],
    "sex": pd.Series(["M"], dtype="str"), "corporate_client": pd.Series(["CL01"], dtype="str"),
    "city": pd.Series(["Pune"], dtype="str"), "fam_hx_diabetes": pd.Series([True], dtype="boolean"),
    "fam_hx_hypertension": pd.Series([False], dtype="boolean"),
    "enrolled_at": [pd.Timestamp("2022-01-01", tz=IST).tz_convert("UTC")],
    "left_at": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]")})


def row(**changes):
    base = {"consult_id": "TC1", "mem_ref": "AK1", "consult_at": "2025-07-11 15:28", "doctor_specialty": "GP",
            "provisional_dx": "Type 2 DM", "icd_code": "E11.9", "note_closed_at": "2025-07-11 16:49"}
    return {**base, **changes}


def adapt(rows, tests=frozenset()):
    return adapt_teleconsults(raw_table(rows), RULES, MEMBERS, set(tests))


# ---------------------------------------------------------------- ICD inference

@pytest.mark.parametrize("text, code", [
    ("Raised sugars - repeat test advised", "R73.9"), ("Sugars borderline - repeat at next check-up", "R73.9"),
    ("PCOS / prediabetes - metformin advised", "E28.2"), ("Prediabetes", "R73.9"),
    ("Sugars uncontrolled - second drug added", "E11.65"), ("k/c/o T2DM on OHA", "E11.9"), ("DM II - newly detected", "E11.9"),
    ("BP raised - repeat readings advised", "R03.0"), ("BP borderline - lifestyle advice, recheck later", "R03.0"),
    ("BP still raised - treatment started", "I10"), ("BP uncontrolled - second drug added", "I10"),
    ("Known hypertensive on meds", "I10"), ("Stage 1 HTN", "I10"), ("Viral fever", "R50.9"), ("URTI", "J06.9")])
def test_inference_codes_each_kind_of_text(text, code):
    assert infer_icd(text, RULES) == code


@pytest.mark.parametrize("text", ["Raised sugars - repeat test advised", "Sugars borderline", "Prediabetes",
                                  "PCOS / prediabetes - metformin advised", "Impaired fasting glucose"])
def test_raised_or_borderline_sugar_never_becomes_diabetes(text):
    """A false E11 code would become a false diabetes label in Phase 4."""
    assert not infer_icd(text, RULES).startswith("E11")


def test_words_must_be_whole():
    assert infer_icd("Fevergrass allergy", RULES) is None, "'fever' inside another word does not count"


def test_every_text_the_care_layer_writes_is_coded_as_the_doctor_would():
    texts = {}
    for attr in ("DM_NEW_TEXT", "DM_KNOWN_TEXT", "HTN_NEW_TEXT", "HTN_KNOWN_TEXT", "HTN_KNOWN_TREATED_TEXT"):
        code = "E11.9" if attr.startswith("DM") else "I10"
        texts.update({t: code for t in getattr(care_module, attr)})
    texts.update({t: c for t, c, _ in care_module.ACUTE})
    for text, code in texts.items():
        assert infer_icd(text, RULES) == code, text


# ---------------------------------------------------------------- one test per rule

def test_a_clean_consult():
    dx, log, _ = adapt([row()])
    r = dx.iloc[0]
    assert log.kept.all() and r["icd10"] == "E11.9" and not r["icd_inferred"] and r["dx_text"] == "Type 2 DM"
    assert r["event_time"] == pd.Timestamp("2025-07-11 15:28", tz=IST).tz_convert("UTC")
    assert r["available_time"] == pd.Timestamp("2025-07-11 16:49", tz=IST).tz_convert("UTC")
    assert validate(canonical_with(members=MEMBERS, diagnoses=dx)) == []


def test_a_missing_code_is_inferred_and_marked():
    dx, log, _ = adapt([row(icd_code="")])
    assert dx.iloc[0]["icd10"] == "E11.9" and bool(dx.iloc[0]["icd_inferred"]) and log.notes.tolist() == ["inferred_icd"]


def test_a_code_without_its_dot_is_repaired():
    dx, log, _ = adapt([row(icd_code="E119"), row(icd_code="I10", provisional_dx="HTN", consult_at="2025-07-12 10:00",
                                                  note_closed_at="2025-07-12 11:00")])
    assert dx["icd10"].tolist() == ["E11.9", "I10"] and log.notes.tolist() == ["icd_format", ""]


def test_uncodable_text_keeps_a_null_code_and_is_reported():
    dx, log, unknown = adapt([row(icd_code="", provisional_dx="Follow-up")])
    assert pd.isna(dx.iloc[0]["icd10"]) and not dx.iloc[0]["icd_inferred"] and unknown == {"Follow-up": 1}
    assert validate(canonical_with(members=MEMBERS, diagnoses=dx)) == []


def test_the_same_diagnosis_twice_at_one_consult_keeps_the_first_closed_note():
    dx, log, _ = adapt([row(note_closed_at="2025-07-12 09:00"), row()])
    assert log.reason.tolist() == ["duplicate", ""] and len(dx) == 1


def test_a_note_closed_before_its_consult_is_dropped():
    _, log, _ = adapt([row(note_closed_at="2025-07-11 15:00")])
    assert log.reason.tolist() == ["time_order"]


def test_unreadable_time_test_accounts_and_unknown_members_are_dropped():
    _, log, _ = adapt([row(consult_at="11/07/2025 15:28"), row(mem_ref="TEST0001"), row(mem_ref="AK9")],
                      tests={"TEST0001"})
    assert log.reason.tolist() == ["unparseable_time", "test_account", "unknown_member"]


# ---------------------------------------------------------------- against the synthetic export

@pytest.fixture(scope="module")
def adapted(synthetic):
    raw_m = read(synthetic, "members.csv")
    members, m_log, _ = adapt_members(raw_m, load_settings(), load_cities())
    tests = set(raw_m.loc[m_log.reason == "test_account", "mem_ref"])
    raw = read(synthetic, "teleconsults.csv")
    dx, log, unknown = adapt_teleconsults(raw, RULES, members, tests)
    return members, dx, log, unknown, raw


def test_teleconsults_reconcile_with_the_answer_key(synthetic, adapted):
    members, dx, log, unknown, raw = adapted
    key = key_for(synthetic, "teleconsults.csv")
    got = pd.Series(log.reason).replace("", "used")
    assert (got.to_numpy() == expected_disposition(key).to_numpy()).all()
    notes = pd.Series(log.notes)
    assert (notes.str.contains("inferred_icd").to_numpy() == key["mess"].str.contains("icd_missing").to_numpy()).all()
    assert (notes.str.contains("icd_format").to_numpy() == key["mess"].str.contains("icd_no_dot").to_numpy()).all()
    assert unknown == {}
    assert validate(canonical_with(members=members, diagnoses=dx)) == []


def test_every_code_equals_the_one_the_doctor_entered(synthetic, adapted):
    """Inferred and repaired codes agree with the code in the clean care data."""
    _, dx, log, _, raw = adapted
    key = key_for(synthetic, "teleconsults.csv")
    clean = synthetic["care"].consults.iloc[key.loc[log.kept, "src_row"].to_numpy()]
    assert (dx["icd10"].to_numpy() == clean["icd10"].to_numpy()).all()
    assert dx["icd_inferred"].sum() > 100


# ---------------------------------------------------------------- review fixes (steps 3d to 3g)

@pytest.mark.parametrize("text", [
    "No HTN", "r/o HTN", "?HTN", "Not a k/c/o DM/HTN", "Rule out T2DM", "Suspected T2DM", "F/h/o T2DM",
    "Father - T2DM", "Family history of hypertension", "Uncontrolled BP, non-diabetic", "Weight uncontrolled, no DM",
    "Uncontrolled asthma; non diabetic", "T2DM ruled out"])
def test_negation_doubt_and_family_history_are_left_uncoded(text):
    """A false E11 or I10 would become a false label; these are left for a person to read."""
    assert infer_icd(text, RULES) is None


@pytest.mark.parametrize("text", [
    "Pulmonary hypertension", "Ocular hypertension", "White coat hypertension", "Pre-hypertension",
    "Prehypertension", "Gestational diabetes - sugars uncontrolled", "Uncontrolled type 1 DM", "T1DM",
    "Diabetes insipidus", "Pregnancy induced hypertension", "Steroid-induced diabetes",
    # D4b excludes secondary hypertension (I15): the user's decision of 16 Oct 2026 after an outside review
    "Secondary hypertension", "Renovascular hypertension", "Hypertension secondary to CKD", "Renal hypertension",
    "Secondary HTN", "HTN - secondary to CKD", "HTN, secondary to CKD", "Hypertension, secondary",
    "Hypertension (secondary)", "Secondary  hypertension", "Hypertension: secondary", "Renal HTN",
    "Renal parenchymal hypertension", "HTN due to renal artery stenosis", "Renal artery stenosis with HTN"])
def test_look_alike_conditions_are_left_uncoded(text):
    assert infer_icd(text, RULES) is None


@pytest.mark.parametrize("text, code", [
    ("PCOS with uncontrolled sugars", "E28.2"),                  # PCOS before any sugar wording
    ("Prediabetes, sugar uncontrolled on diet", "R73.9"),        # prediabetes before diabetes wording
    ("Raised sugars in k/c/o T2DM", "R73.9"),                    # a false negative on the safe side
    ("Sugars poorly controlled", "E11.65")])
def test_rule_order_is_pinned(text, code):
    assert infer_icd(text, RULES) == code


def test_a_code_the_doctor_entered_is_never_replaced():
    dx, log, _ = adapt([row(provisional_dx="T2DM", icd_code="I10")])
    assert dx.iloc[0]["icd10"] == "I10" and not dx.iloc[0]["icd_inferred"]


@pytest.mark.parametrize("raw, code, note", [("E11.", "E11", "icd_format"), ("E11 9", "E11.9", "icd_format"),
                                             ("e11.9", "E11.9", ""), ("E11.9, I10", "E11.9", "icd_unreadable;inferred_icd")])
def test_icd_format_repairs_and_unreadable_codes(raw, code, note):
    dx, log, _ = adapt([row(icd_code=raw)])
    assert dx.iloc[0]["icd10"] == code and log.notes.tolist() == [note]
    assert validate(canonical_with(members=MEMBERS, diagnoses=dx)) == []


def test_a_blank_diagnosis_text_is_dropped():
    _, log, _ = adapt([row(provisional_dx=" ")])
    assert log.reason.tolist() == ["missing_required"]


def test_a_consult_after_the_member_left_is_dropped():
    left = MEMBERS.assign(left_at=pd.Series([pd.Timestamp("2025-01-01", tz="UTC")], dtype="datetime64[ns, UTC]"))
    _, log, _ = adapt_teleconsults(raw_table([row()]), RULES, left, set())
    assert log.reason.tolist() == ["after_leaving"]


def test_consult_times_match_the_clean_data(synthetic, adapted):
    _, dx, log, _, _ = adapted
    key = key_for(synthetic, "teleconsults.csv")
    clean = synthetic["care"].consults.iloc[key.loc[log.kept, "src_row"].to_numpy()]
    assert (dx["event_time"].to_numpy() == clean["consult_at"].dt.floor("min").to_numpy()).all()
    assert (dx["available_time"].to_numpy() == clean["note_closed_at"].dt.floor("min").to_numpy()).all()


@pytest.mark.parametrize("text", ["Uncontrolled asthma, sugars normal", "Uncontrolled cough in a diabetic household"])
def test_uncontrolled_must_describe_the_sugars(text):
    assert infer_icd(text, RULES) != "E11.65"


@pytest.mark.parametrize("text, code", [
    ("k/c/o T2DM, secondary infection of foot ulcer", "E11.9"), ("Renal stones with HTN", "I10"),
    ("HTN, renal colic", "I10"), ("Secondary hyperparathyroidism, HTN", "I10"), ("HTN with secondary polycythaemia", "I10"),
    ("HTN. Secondary infection", "I10"), ("HTN; secondary infection of foot ulcer", "I10")])
def test_secondary_elsewhere_in_a_note_does_not_block_its_diagnosis(text, code):
    """Only "secondary" joined to the hypertension word (by spaces, a comma, a colon, a dash or a bracket)
    blocks; a full stop or semicolon starts another statement. Known cost: "HTN, secondary infection"
    cannot be told from "HTN, secondary" and is left uncoded (it is listed in the summary for a person)."""
    assert infer_icd(text, RULES) == code


def test_secondary_after_a_comma_is_read_as_secondary_hypertension():
    assert infer_icd("HTN, secondary infection", RULES) is None


# ---------------------------------------------------------------- second-pass outside review (16 Oct 2026)

def test_an_impossible_note_copy_does_not_cost_the_good_copy():
    """A copy closed before its consult used to be kept as the earliest and fall to time_order."""
    out, log, _ = adapt([row(note_closed_at="2025-07-11 15:00"), row()])
    assert log.reason.tolist() == ["duplicate", ""] and len(out) == 1
