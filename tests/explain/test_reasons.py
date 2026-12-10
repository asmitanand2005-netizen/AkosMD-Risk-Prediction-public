"""Step 8b: reason texts (docs/design/phase8_explanations.md section 5; K5, approved with four fixes on 3 Nov 2026):
the member's own values; "not measured" or "not recorded" only for main values; missing secondary details left out;
a group with nothing measured described in words; female shown for women; wording that never implies cause."""
import numpy as np
import pandas as pd

from akosmd_risk.explain.groups import settings
from akosmd_risk.explain.reasons import describe, reason_text

S = settings()
T, NONE = S["reason_texts"], S["when_none"]
GROUPS = [g for _, g in S["groups"]]


def test_every_group_has_a_template_and_every_part_is_well_formed():
    assert set(GROUPS) <= set(T) and set(NONE) <= set(T)
    for parts in T.values():
        for feature, words, fmt, *rest in parts:
            assert feature and (fmt in ("flag",) or fmt.startswith("choice:") or "{" in fmt) and len(rest) <= 1


def test_the_members_own_values_in_order():
    v = pd.Series({"lab_hba1c_last": 6.12, "lab_fpg_last": 112.4, "lab_hba1c_slope_year": 0.21,
                   "lab_prediabetic_last": 1})
    assert reason_text("Blood sugar", "raises", v, T, set(v.index), NONE) == (
        "Blood sugar (latest HbA1c 6.1%; latest fasting glucose 112 mg/dL; HbA1c change +0.21% per year; "
        "last result in the prediabetes range): associated with a higher predicted risk.")


def test_fix1_missing_main_values_say_not_measured_and_missing_details_are_left_out():
    v = pd.Series({"lab_hba1c_last": np.nan, "lab_fpg_last": 95.0, "lab_hba1c_slope_year": np.nan,
                   "lab_fpg_slope_year": np.nan, "lab_prediabetic_last": 0})
    assert describe("Blood sugar", v, T, set(v.index), NONE) == "latest HbA1c not measured; latest fasting glucose 95 mg/dL"


def test_fix2_family_history_is_not_recorded_or_yes_or_no():
    in_model = {"demo_fam_hx_diabetes"}
    assert describe("Family history", pd.Series({"demo_fam_hx_diabetes": np.nan}), T, in_model) ==         "family history of diabetes not recorded"
    assert describe("Family history", pd.Series({"demo_fam_hx_diabetes": 0.0}), T, in_model) ==         "no family history of diabetes"
    assert describe("Family history", pd.Series({"demo_fam_hx_diabetes": 1.0}), T, in_model) ==         "family history of diabetes"


def test_fix3_a_group_with_nothing_measured_is_described_in_words():
    v = pd.Series({"home_sbp_mean_30": np.nan, "home_dbp_mean_30": np.nan, "home_share_high_30": np.nan})
    text = reason_text("Home BP levels", "raises", v, T, set(v.index), NONE)
    assert text == "Home BP levels (no home readings in the last 30 days): associated with a higher predicted risk."
    some = pd.Series({"home_sbp_mean_30": 128.0, "home_dbp_mean_30": 80.0, "home_share_high_30": np.nan})
    assert describe("Home BP levels", some, T, set(some.index), NONE) == "average home BP in 30 days 128/80 mmHg"


def test_fix4_sex_is_shown_for_everyone():
    for value, word in ((1.0, "male"), (0.0, "female"), (np.nan, "sex not recorded")):
        assert describe("Sex", pd.Series({"demo_male": value}), T, {"demo_male"}) == word


def test_bp_joins_with_a_slash_and_parts_outside_the_model_are_left_out():
    v = pd.Series({"kiosk_sbp_index": 128.0, "kiosk_dbp_index": 82.0, "kiosk_sbp_mean_90": 131.4})
    assert describe("Kiosk BP", v, T, {"kiosk_sbp_index", "kiosk_dbp_index"}) == "BP at this kiosk reading 128/82 mmHg"


def test_the_wording_never_implies_cause():
    low = reason_text("Age", "lowers", pd.Series({"demo_age": 52.0}), T, {"demo_age"})
    assert low == "Age (age 52): associated with a lower predicted risk."
    for word in ("because", "due to", "caused", "causes"):
        assert word not in low


def test_a_missing_text_starting_with_no_replaces_the_part():
    v = pd.Series({"home_sessions_n_30": 0.0, "home_days_since_last": np.nan})
    assert describe("Home BP monitoring", v, T, set(v.index), NONE) == "no home readings"   # 0 sessions adds nothing (3 Nov)


def test_a_change_that_rounds_to_zero_shows_no_negative_zero():
    v = pd.Series({"lab_fpg_last": 110.0, "lab_fpg_slope_year": -0.3, "lab_hba1c_slope_year": -0.001})
    text = describe("Blood sugar", v, T, set(v.index), NONE)
    assert text == "latest fasting glucose 110 mg/dL; HbA1c change +0.00% per year; fasting glucose change +0 mg/dL per year"
    assert "-0" not in text
    assert describe("Blood sugar", pd.Series({"lab_fpg_slope_year": -4.0, "lab_fpg_last": 99.0}), T,
                    {"lab_fpg_slope_year", "lab_fpg_last"}, NONE).endswith("fasting glucose change -4 mg/dL per year")


def test_every_declared_feature_has_a_part_or_is_listed_as_left_out():
    """A model feature can never drop out of the reason texts silently (step 8b review)."""
    parts = {p[0] for parts in T.values() for p in parts}
    for task, declared in S["declarations"].items():
        left_out = set(S["left_out_of_reason_texts"][task])
        assert not (left_out & parts), task                      # listed as left out, yet it has a part
        assert set(declared) <= parts | left_out, sorted(set(declared) - parts - left_out)


def test_the_user_decisions_of_3_nov_on_template_parts():
    v = pd.Series({"kiosk_sbp_mean_90": 128.4, "kiosk_dbp_mean_90": 81.6})
    assert describe("Kiosk BP", v, T, set(v.index), NONE) == "average kiosk BP in 90 days 128/82 mmHg"
    none_home = pd.Series({"home_sessions_n_30": 0.0, "home_days_measured_30": 0.0, "home_days_since_last": np.nan})
    assert describe("Home BP monitoring", none_home, T, set(none_home.index), NONE) == "no home readings"
    assert describe("Raised-sugars consult", pd.Series({"dx_prediabetes": 0.0}), T, {"dx_prediabetes"}) == \
        "no doctor's note of raised sugars"
    assert describe("Other diagnoses", pd.Series({"dx_diabetes": 1.0}), T, {"dx_diabetes"}) == "diabetes recorded"


def test_egfr_says_why_it_is_missing_when_sex_is_not_recorded():
    """The user's decision of 3 Nov 2026 (step 8c review): CKD-EPI needs sex."""
    because = S["missing_because"]
    in_model = {"lab_egfr_last"}
    no_sex = pd.Series({"lab_egfr_last": np.nan, "demo_male": np.nan})
    assert describe("Kidney function", no_sex, T, in_model, NONE, None, because) == (
        "latest eGFR not computed (sex not recorded)")
    female = pd.Series({"lab_egfr_last": np.nan, "demo_male": 0.0})
    assert describe("Kidney function", female, T, in_model, NONE, None, because) == "latest eGFR not measured"
    measured = pd.Series({"lab_egfr_last": 91.0, "demo_male": np.nan})
    assert describe("Kidney function", measured, T, in_model, NONE, None, because) == "latest eGFR 91 mL/min/1.73 m2"
