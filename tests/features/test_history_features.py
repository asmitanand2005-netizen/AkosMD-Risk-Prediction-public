"""Step 5f: the demographics and diagnosis-history features on hand-built members (design sections 4 and 5),
and the missing indicators of sex and eGFR together (the user's decision of 21 Oct 2026)."""
import math

import pandas as pd
import pytest

from akosmd_risk.features.asof import pairs_from
from akosmd_risk.features.catalogue import CALCULATORS, build_features, load_catalogue, register_families
from akosmd_risk.labels.lists import settings

from label_builders import DAYS, at, consult, lab, member, tables

T = at("2024-03-01 10:00")
SECOND = pd.Timedelta(seconds=1)
NAN = float("nan")
CAT = {e["name"]: e for e in load_catalogue()["features"]}
register_families()
HISTORY = sorted(n for n, e in CAT.items() if e["family"] in ("demo", "dx"))


def feature(name, consults=(), members=None, index_times=(T,), gap_days=0):
    p = pairs_from(pd.DataFrame({"member_id": ["M1"] * len(index_times), "index_time": list(index_times)}), gap_days)
    t = tables(members=members, diagnoses=list(consults))
    t["members"] = t["members"].drop(columns=["left_at"])
    return CALCULATORS[name](t, p[["member_id", "as_of"]], CAT[name]).tolist()


def seen(days_before, icd10, text, closed_hours=2):
    """A consult `days_before` days before T (exactly), its note closed `closed_hours` later."""
    row = consult("2024-01-01 00:00", icd10, text, closed_hours=closed_hours)
    row["event_time"] = T - days_before * DAYS
    row["available_time"] = row["event_time"] + pd.Timedelta(hours=closed_hours)
    return row


def same(a, b):
    return all((math.isnan(x) and math.isnan(y)) if isinstance(x, float) and isinstance(y, float)
               and (math.isnan(x) or math.isnan(y)) else x == pytest.approx(y) for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------- demographics

def test_age_in_whole_years_on_the_indian_day():
    assert feature("demo_age", members=[member(born="1980-05-01")]) == [43]
    # the birthday counts from the Indian day: 1 May 2024 00:30 in India is still 30 April in UTC
    assert feature("demo_age", members=[member(born="1980-05-01")], index_times=[at("2024-05-01 00:30")]) == [44]
    assert feature("demo_age", members=[member(born="1980-05-01")], index_times=[at("2024-04-30 23:30")]) == [43]


def test_age_is_measured_to_the_as_of_time_under_a_gap():
    birthday = at("2024-05-01 10:00")
    assert feature("demo_age", members=[member(born="1980-05-01")], index_times=[birthday], gap_days=1) == [43]


def test_male_flag_and_missing_sex():
    assert feature("demo_male", members=[member(sex="M")]) == [1]
    assert feature("demo_male", members=[member(sex="F")]) == [0]
    assert same(feature("demo_male", members=[member(sex=None)]), [NAN])


def test_family_history_null_is_missing_not_no():
    """The adapter writes a nullable boolean (pandas "boolean"), as here; the test builder's plain bool cannot
    hold a null."""
    p = pairs_from(pd.DataFrame({"member_id": ["M1"], "index_time": [T]}))[["member_id", "as_of"]]
    for value, expected in ((True, [1]), (False, [0]), (None, [NAN])):
        t = tables()
        for column in ("fam_hx_diabetes", "fam_hx_hypertension"):
            t["members"][column] = pd.array([value], dtype="boolean")
        for name in ("demo_fam_hx_diabetes", "demo_fam_hx_hypertension"):
            assert same(CALCULATORS[name](t, p, CAT[name]).tolist(), expected), (name, value)


def test_observable_days_from_joining_or_the_data_start():
    assert feature("demo_observable_days", members=[member(enrolled="2023-03-01 10:00")]) == [pytest.approx(366)]
    start = settings()["start"]                                 # joined before the export starts
    expected = (T - start) / DAYS
    assert feature("demo_observable_days", members=[member(enrolled="2021-06-01 10:00")]) == [pytest.approx(expected)]
    assert feature("demo_observable_days", members=[member(enrolled="2023-03-01 10:00")], gap_days=30) == [pytest.approx(336)]


def test_sex_and_egfr_missing_indicators_together_tell_the_cause():
    """`lab_egfr_last` is missing both when sex is not recorded and when there is no creatinine; with
    `demo_male_missing` beside it a model can tell the two apart (the user's decision of 21 Oct 2026)."""
    creat = [lab("2160-0", 0.9, "2024-02-20 08:00", member_id=m) for m in ("NOSEX", "WITHSEX")]
    people = [member("NOSEX", sex=None), member("WITHSEX", sex="F"), member("NOCREAT", sex="M")]
    cohort = pd.DataFrame({"member_id": ["NOSEX", "WITHSEX", "NOCREAT"], "index_time": [T] * 3})
    out = build_features(tables(members=people, labs=creat), cohort, "hypertension").set_index("member_id")
    got = out[["lab_egfr_last_missing", "demo_male_missing"]].to_dict("index")
    assert got == {"NOSEX": {"lab_egfr_last_missing": 1, "demo_male_missing": 1},
                   "WITHSEX": {"lab_egfr_last_missing": 0, "demo_male_missing": 0},
                   "NOCREAT": {"lab_egfr_last_missing": 1, "demo_male_missing": 0}}


# ---------------------------------------------------------------- diagnoses

def test_prediabetes_code_in_its_window_and_only_once_visible():
    assert feature("dx_prediabetes", [seen(100, "R73.9", "Raised sugars")]) == [1]
    assert feature("dx_prediabetes", [seen(731, "R73.9", "Raised sugars")]) == [0]           # outside 730 days
    assert feature("dx_prediabetes", [seen(730, "R73.9", "Raised sugars")]) == [1]           # exactly 730 days: inside
    assert feature("dx_prediabetes", [seen(0.01, "R73.9", "Raised sugars", closed_hours=1)]) == [0]   # note closes after T
    assert feature("dx_prediabetes", [seen(100, None, "Prediabetes")]) == [0]                 # codes only; the adapter infers R73.9


def test_hypertension_uses_the_step_4c_codes_and_texts():
    assert feature("dx_hypertension", [seen(900, "I10", "Essential hypertension")]) == [1]   # all history
    assert feature("dx_hypertension", [seen(10, None, "k/c/o HTN")]) == [1]
    for code, text in ((None, "No HTN"), (None, "Pulmonary hypertension"), ("I15.9", "Secondary hypertension"),
                       (None, "F/H HTN, mother")):
        assert feature("dx_hypertension", [seen(10, code, text)]) == [0], text


def test_pcos_code():
    assert feature("dx_pcos", [seen(900, "E28.2", "PCOS")]) == [1]
    assert feature("dx_pcos", [seen(10, "E28.8", "Ovarian dysfunction")]) == [0]


def test_gdm_history_is_the_complement_of_d14s_exclusion():
    """D14 excludes a gestational mention with event_time in [T - 365 days, T]; the history feature takes
    exactly the older ones (with no gap)."""
    assert feature("dx_gdm_history", [seen(366, None, "H/o GDM")]) == [1]
    assert feature("dx_gdm_history", [seen(365, None, "H/o GDM")]) == [0]             # inside D14's window
    assert feature("dx_gdm_history", [seen(500, "O24.4", "Gestational diabetes")]) == [1]
    assert feature("dx_gdm_history", [seen(500, None, "H/o gestational hypertension")]) == [0]   # F14
    assert feature("dx_gdm_history", [seen(500, None, "No GDM")]) == [0]
    recent = settings()["diabetes"]["other_diabetes_recent_days"]
    for name in ("dx_gdm_history", "dx_steroid_dm_history"):
        assert CAT[name]["thresholds"]["recent_days"] == recent, name


def test_steroid_dm_history_needs_a_glucose_word():
    assert feature("dx_steroid_dm_history", [seen(400, None, "Steroid induced diabetes")]) == [1]
    assert feature("dx_steroid_dm_history", [seen(400, None, "Steroid induced glaucoma")]) == [0]
    assert feature("dx_steroid_dm_history", [seen(100, None, "Steroid induced diabetes")]) == [0]


def test_diabetes_comorbidity_for_hypertension():
    """"Any diabetes" in both codes and text (the user's decision of 22 Oct 2026): type 1, gestational and
    steroid-induced wording counts as a code of that type does."""
    for code, text, expected in (("E11.9", "T2DM", 1), (None, "k/c/o T2DM on OHA", 1), ("E10.9", "Type 1 DM", 1),
                                 (None, "Type 1 DM", 1), (None, "H/o GDM", 1), (None, "Steroid induced diabetes", 1),
                                 (None, "No DM", 0), (None, "Prediabetes", 0), (None, "F/H DM", 0), (None, "No GDM", 0)):
        assert feature("dx_diabetes", [seen(800, code, text)]) == [expected], text


def test_consults_count_distinct_consult_times():
    two_diagnoses = [seen(10, "I10", "HTN"), seen(10, "E78.5", "Dyslipidaemia")]
    later = [seen(100, "J06.9", "URTI"), seen(365, "J06.9", "URTI"), seen(366, "J06.9", "URTI")]
    assert feature("dx_consults_n", two_diagnoses + later) == [3]                      # 365 days in, 366 out
    assert feature("dx_consults_n") == [0]


def test_a_concept_must_name_a_code_list_or_a_text_group():
    from akosmd_risk.features.history import _mentions
    with pytest.raises(ValueError, match="not a code list or text group"):
        _mentions(pd.DataFrame({"icd10": [], "dx_text": []}), ["E11"])


def test_history_feature_tasks_follow_the_design():
    tasks = {n: set(CAT[n]["tasks"]) for n in HISTORY}
    both = {"diabetes", "hypertension"}
    assert tasks == {"demo_age": both, "demo_male": both, "demo_observable_days": both, "dx_consults_n": both,
                     "demo_fam_hx_diabetes": {"diabetes"}, "demo_fam_hx_hypertension": {"hypertension"},
                     "dx_prediabetes": {"diabetes"}, "dx_hypertension": {"diabetes"}, "dx_pcos": {"diabetes"},
                     "dx_gdm_history": {"diabetes"}, "dx_steroid_dm_history": {"diabetes"},
                     "dx_diabetes": {"hypertension"}}


def test_many_pairs_give_each_pair_its_own_values():
    rows = [seen(10, "I10", "HTN"), seen(400, None, "H/o GDM"), seen(100, "R73.9", "Raised sugars"),
            dict(seen(20, "E11.9", "T2DM"), member_id="M2")]
    t = tables(members=[member("M1", sex="F"), member("M2", sex=None, born="1990-02-01")], diagnoses=rows)
    t["members"] = t["members"].drop(columns=["left_at"])
    order = pd.DataFrame({"member_id": ["M1", "M2", "M1"], "index_time": [T - 100 * DAYS, T, T]})
    p = pairs_from(order)[["member_id", "as_of"]]
    for name in HISTORY:
        together = CALCULATORS[name](t, p, CAT[name]).tolist()
        alone = [CALCULATORS[name](t, p.iloc[[i]].reset_index(drop=True), CAT[name]).tolist()[0] for i in range(3)]
        assert same(together, alone), name
