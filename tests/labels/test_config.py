"""configs/labels.yaml holds exactly the lists and settings signed off in design 2.1 and section 11."""
import pandas as pd

from akosmd_risk.labels.lists import atc_in, code_in, settings


def test_settings_are_the_signed_off_values():
    s = settings()
    d = s["diabetes"]
    assert (d["window_days"], d["diabetic_lookback_days"], d["pair_max_gap_days"]) == (395, 455, 90)     # D2, D3, D12
    assert (d["rule1_min_gap_days"], d["rule4_min_gap_days"]) == (14, 30)
    assert (d["known_at_join_days"], d["other_diabetes_recent_days"], s["min_age_years"]) == (182, 365, 21)  # D13, D14, D10
    assert (d["hba1c_diabetic_pct"], d["fpg_diabetic_mg_dl"], d["checkup_min_tests"]) == (6.5, 126, 3)
    assert s["extract"] == pd.Timestamp("2026-09-30 18:29:59", tz="UTC")           # 23:59:59 Indian time
    assert s["start"] == pd.Timestamp("2021-12-31 18:30:00", tz="UTC")


def test_the_lists_are_design_2_1():
    s = settings()
    codes = {k: (v.get("prefix", []), v.get("exact", [])) for k, v in s["diagnosis_codes"].items()}
    assert codes == {
        "diabetes_exclude": (["E11", "E12", "E13", "E14", "O24.0", "O24.1", "O24.2", "O24.3"], []),
        "diabetes_rule3": (["E11", "E14"], []),
        "diabetes_type1": (["E10"], []),
        "diabetes_gestational": (["O24.4", "O24.9"], ["O24"]),
        "diabetes_any": (["E10", "E11", "E12", "E13", "E14", "O24"], []),
        "prediabetes": (["R73"], []),
        "pcos": (["E28.2"], []),
        "pregnancy": (["O"], []),
        "hypertension_include": (["I10", "I11", "I12", "I13"], []),
        "hypertension_not_included": (["I15", "O10", "O11", "O12", "O13", "O14", "O15", "O16", "I27", "R03.0"], []),
    }
    assert s["drugs"] == {
        "diabetes_exclude_atc": ["A10"], "diabetes_exclude_product_types": ["diabetes_supply"],
        "rule3_confirm_atc": ["A10"],
        "rule4_atc": ["A10BB", "A10BH", "A10BG", "A10BF", "A10A", "A10BX02", "A10BX03"],
        "hypertension_treatment_atc": ["C02", "C03", "C07", "C08", "C09"],
        "hypertension_core_atc": ["C09A", "C09C", "C08C", "C03AA", "C03BA"],
        "hypertension_multi_use_atc": ["C07", "C08D", "C03CA", "C03DA", "C02CA", "C02A", "C09DX04"],
    }


def test_codes_match_by_prefix_and_bare_o24_exactly():
    gest = settings()["diagnosis_codes"]["diabetes_gestational"]
    icd = pd.Series(["O24.4", "O24.9", "O24", "O24.1", "E11.9", None])
    assert code_in(icd, gest).tolist() == [True, True, True, False, False, False]


def test_drug_classes_match_by_atc_prefix():
    rule4 = settings()["drugs"]["rule4_atc"]
    atc = pd.Series(["A10BB12", "A10BA02", "A10BK01", "A10AE04", "A10BX02", None])   # glimepiride, metformin, dapagliflozin, insulin, repaglinide
    assert atc_in(atc, rule4).tolist() == [True, False, False, True, True, False]
