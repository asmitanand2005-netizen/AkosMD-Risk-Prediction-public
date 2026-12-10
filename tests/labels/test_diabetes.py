"""Step 4b: the diabetes rules on hand-built members (design 3.1 to 3.3, 5, 6; section 8 tests 5 to 7).

Unless a test says otherwise, member M1 was born in 1980, joined on 10 January 2022 and has an annual
check-up on 1 February each year at 08:30 Indian time, released 30 hours later (so T is 2 February 14:30).
"""
import pandas as pd
import pytest

from akosmd_risk.labels.diabetes import (DROP_CUT_OFF, DROP_EXTRACT, DROP_JOINING, DROP_LATE_ONSET, DROP_LEFT,
                                         EXCLUSIONS, checkups as find_checkups, diabetes_labels, exclusions,
                                         lab_versions)
from akosmd_risk.labels.lists import diagnosis_flags, dispensing_lines, settings

from label_builders import DAYS, at, checkup, consult, dispensing, fpg, hba1c, member, tables

YEARS = ["2022-02-01", "2023-02-01", "2024-02-01", "2025-02-01", "2026-02-01"]


def checkups(years=YEARS, **values):
    """Normal check-ups on the given days; values maps a day to (HbA1c, fasting glucose)."""
    rows = []
    for day in years:
        h, f = values.get(day, (5.4, 92.0))
        rows += checkup(day, h, f)
    return rows


def run(labs=(), diagnoses=(), prescriptions=(), members=None, **kw):
    return diabetes_labels(tables(members=members, labs=labs, diagnoses=diagnoses, prescriptions=prescriptions), **kw)


def at_day(res, day: str) -> pd.Series:
    """The index date of the check-up collected on `day`."""
    X = res.index_dates
    hit = X[X["collected_at"] == at(f"{day} 08:30")]
    assert len(hit) == 1, f"no single index date on {day}"
    return hit.iloc[0]


def onset(res, member_id="M1"):
    ph = res.phenotype
    row = ph[ph["member_id"] == member_id]
    return None if row.empty else row.iloc[0]


# ---------------------------------------------------------------- index dates (3.1, D1)

def test_a_checkup_is_an_index_date_and_a_two_test_repeat_is_not():
    labs = checkups() + [hba1c(6.0, "2023-06-01 09:00"), fpg(110, "2023-06-01 09:00")]
    X = run(labs).index_dates
    assert len(X) == 5 and (X["n_tests"] == 4).all()


def test_three_tests_with_a_glucose_and_another_make_a_checkup():
    c = checkup("2024-02-01")
    X = run(c[:2] + c[2:3]).index_dates                    # HbA1c, glucose, creatinine
    assert len(X) == 1
    assert run([c[0], c[2]]).index_dates.empty               # HbA1c and creatinine: only 2 tests
    assert run(c[2:]).index_dates.empty                     # creatinine and cholesterol only: no glucose test


def test_the_index_time_is_the_latest_release_on_the_day_amendments_included():
    labs = checkups(["2024-02-01"]) + [hba1c(5.6, "2024-02-01 08:30", released="2024-02-20 10:00")]
    assert at_day(run(labs), "2024-02-01")["index_time"] == at("2024-02-20 10:00")


def test_the_day_is_the_indian_calendar_day():
    """23:30 on 31 January and 00:30 on 1 February (Indian time) are two days, though both are 31 January UTC."""
    c = checkup("2024-02-01")
    late = [{**r, "event_time": at("2024-01-31 23:30")} for r in c[:2]]
    early = [{**r, "event_time": at("2024-02-01 00:30")} for r in c[2:]]
    assert run(late + early).index_dates.empty


# ---------------------------------------------------------------- inclusion and the follow-up rule

def test_a_healthy_member_is_labelled_0_until_the_window_runs_past_the_extract():
    res = run(checkups())
    X = res.index_dates.set_index(res.index_dates["collected_at"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d"))
    assert X.loc[YEARS[:4], "label"].tolist() == [0, 0, 0, 0]
    # 2025-02-02 + 395 days = 2026-03-04, inside the extract; 2026-02-02 + 395 days is after it.
    assert X.loc["2026-02-01", "reason"] == DROP_EXTRACT and res.phenotype.empty


def test_under_21_and_not_enrolled_are_not_included():
    young = member(born="2004-03-01")
    X = run(checkups(["2025-02-01"]), members=[young]).index_dates
    assert X.iloc[0]["reason"] == "under 21 at the index"
    X = run(checkups(["2025-02-01"]), members=[member(born="2004-01-15")]).index_dates
    assert X.iloc[0]["status"] == "labelled"                # turned 21 before the check-up
    X = run(checkups(["2022-01-05"])).index_dates
    assert X.iloc[0]["reason"] == "not enrolled at the index"


def test_a_leaver_without_an_outcome_is_dropped():
    m = member(left="2024-06-01 00:00")
    X = run(checkups(YEARS[:3]), members=[m]).index_dates
    assert X["reason"].tolist()[-1] == DROP_LEFT and X["label"].tolist()[:2] == [0, 0]


# ---------------------------------------------------------------- the outcome rules (3.3, D12)

@pytest.mark.parametrize("gap_days, pairs", [(13, False), (14, True), (90, True), (91, False)])
def test_rule_1_two_hba1c_14_to_90_days_apart(gap_days, pairs):
    first = at("2024-05-01 09:00")
    labs = checkups(YEARS[:3]) + [hba1c(6.8, first), hba1c(6.9, first + gap_days * DAYS)]
    o = onset(run(labs))
    assert (o is not None and o["rule"] == 1 and o["onset_time"] == first) == pairs


def test_rule_1_is_broken_by_a_normal_hba1c_between():
    """Section 8 test 7 (ii)."""
    t = at("2024-05-01 09:00")
    labs = checkups(YEARS[:3]) + [hba1c(6.8, t), hba1c(6.0, t + 20 * DAYS), hba1c(6.9, t + 40 * DAYS)]
    assert onset(run(labs)) is None
    labs[-2] = fpg(95, t + 20 * DAYS)                       # a normal fasting glucose does not break it
    assert onset(run(labs))["rule"] == 1


@pytest.mark.parametrize("gap_days, pairs", [(0, True), (-90, True), (90, True), (91, False)])
def test_rule_2_hba1c_and_fasting_glucose_within_90_days_either_order(gap_days, pairs):
    t = at("2024-05-01 09:00")
    labs = checkups(YEARS[:3]) + [hba1c(6.6, t), fpg(130, t + gap_days * DAYS)]
    o = onset(run(labs))
    assert (o is not None and o["rule"] == 2 and o["onset_time"] == min(t, t + gap_days * DAYS)) == pairs


@pytest.mark.parametrize("icd, inferred, lab_days, pairs", [
    ("E11.9", False, -80, True), ("E11.9", False, 85, True), ("E11.9", False, -91, False),
    ("E14.9", False, -10, True),           # D4a: unspecified diabetes may start a label
    ("E11.9", True, -10, True),            # D5: an inferred code may start a label
    ("R73.9", False, -10, False)])         # raised glucose is not a diagnosis of diabetes
def test_rule_3_a_type_2_diagnosis_with_a_result_within_90_days(icd, inferred, lab_days, pairs):
    t = at("2024-05-01 10:00")
    labs = checkups(YEARS[:3]) + [hba1c(6.7, t + lab_days * DAYS)]
    o = onset(run(labs, diagnoses=[consult("2024-05-01 10:00", icd, "Diabetes review", inferred=inferred)]))
    assert (o is not None and o["rule"] == 3) == pairs


@pytest.mark.parametrize("atc, gap_days, pairs", [("A10BB12", 30, True), ("A10BB12", 29, False), ("A10BB12", 91, False),
                                                  ("A10BA02", 30, False),     # metformin never alone (D6)
                                                  ("A10BK01", 30, False)])    # nor an SGLT2 inhibitor
def test_rule_4_two_dispensings_30_to_90_days_apart(atc, gap_days, pairs):
    first = at("2024-05-01 18:00")
    rx = [dispensing("2024-05-01 18:00", atc, "O1"), dispensing("2024-05-01 18:00", atc, "O2")]
    rx[1]["event_time"] = rx[1]["available_time"] = first + gap_days * DAYS
    o = onset(run(checkups(YEARS[:3]), prescriptions=rx))
    assert (o is not None and o["rule"] == 4) == pairs


def test_a_positive_window_and_the_next_index_date_excluded():
    """Normal in 2024, diabetic HbA1c and glucose in the 2025 check-up (one sample: rule 2)."""
    res = run(checkups(**{"2025-02-01": (7.0, 140.0)}))
    assert at_day(res, "2024-02-01")["label"] == 1 and at_day(res, "2023-02-01")["label"] == 0
    assert onset(res)["onset_time"] == at("2025-02-01 08:30")
    assert at_day(res, "2025-02-01")["reason"] == EXCLUSIONS["excl_phenotype_met"]


# ---------------------------------------------------------------- exclusions at T (3.2)

def test_item_1_known_diabetes_by_code_or_text_but_not_family_history():
    dx = [consult("2023-06-01 10:00", None, "Known case of DM II, no complications")]
    assert at_day(run(checkups(), diagnoses=dx), "2024-02-01")["reason"] == EXCLUSIONS["excl_known_diabetes"]
    dx = [consult("2023-06-01 10:00", "Z83.3", "Father - T2DM")]
    assert at_day(run(checkups(), diagnoses=dx), "2024-02-01")["status"] == "labelled"


def test_an_exclusion_counts_from_when_it_became_available_not_when_it_happened():
    """Two-timestamp rule (section 8 test 9's planted bug): a consult before T whose note closed after T
    cannot exclude at T."""
    dx = [consult("2024-02-02 10:00", "E11.9", "T2DM", closed_hours=72)]
    assert at_day(run(checkups(), diagnoses=dx), "2024-02-01")["status"] == "labelled"
    dx = [consult("2024-02-02 10:00", "E11.9", "T2DM", closed_hours=2)]
    assert at_day(run(checkups(), diagnoses=dx), "2024-02-01")["reason"] == EXCLUSIONS["excl_known_diabetes"]


@pytest.mark.parametrize("atc, product_type", [("A10BA02", "drug"), (None, "diabetes_supply")])
def test_item_2_metformin_or_strips_exclude(atc, product_type):
    rx = [dispensing("2023-06-01 18:00", atc, "O1", molecule="metformin", product_type=product_type)]
    assert at_day(run(checkups(), prescriptions=rx), "2024-02-01")["reason"] == EXCLUSIONS["excl_glucose_lowering"]


@pytest.mark.parametrize("days_before, excluded", [(455, True), (456, False)])
def test_item_4_looks_back_455_days(days_before, excluded):
    T = at("2024-02-02 14:30")
    labs = checkups() + [hba1c(6.6, T - days_before * DAYS, released=T - (days_before - 2) * DAYS)]
    assert (at_day(run(labs), "2024-02-01")["reason"] == EXCLUSIONS["excl_diabetic_result"]) == excluded


def test_item_5_gestational_mention_excludes_only_while_recent():
    """Section 8 test 5 (D14): a gestational mention 6 months before the index excludes, 18 months does not."""
    w = member(sex="F")
    six = run(checkups(), members=[w], diagnoses=[consult("2023-08-01 10:00", "O24.4", "GDM")])
    assert at_day(six, "2024-02-01")["reason"] == EXCLUSIONS["excl_other_diabetes"]
    eighteen = run(checkups(), members=[w], diagnoses=[consult("2022-08-01 10:00", "O24.4", "GDM")])
    assert at_day(eighteen, "2024-02-01")["label"] == 0


def test_type_1_excludes_at_any_time():
    res = run(checkups(), diagnoses=[consult("2022-03-01 10:00", "E10.9", "Type 1 DM")])
    assert at_day(res, "2025-02-01")["reason"] == EXCLUSIONS["excl_other_diabetes"]


def test_a_temporary_rise_is_not_diabetes():
    """Section 8 test 5: a week of high glucose during a steroid course, with no confirming pair."""
    labs = checkups() + [fpg(190, "2024-06-03 08:00"), fpg(170, "2024-06-08 08:00")]
    res = run(labs, diagnoses=[consult("2024-06-02 10:00", None, "Steroid-induced hyperglycaemia")])
    assert onset(res) is None and at_day(res, "2024-02-01")["label"] == 0


def test_every_reason_is_recorded_and_the_first_is_counted():
    labs = checkups(**{"2024-02-01": (7.2, 150.0)})
    X = at_day(run(labs, diagnoses=[consult("2023-06-01 10:00", "E11.9", "T2DM")]), "2025-02-01")
    assert X["reason"] == EXCLUSIONS["excl_known_diabetes"]
    assert X[["excl_known_diabetes", "excl_phenotype_met", "excl_diabetic_result"]].all()


# ---------------------------------------------------------------- section 8 test 7

def test_7_i_an_old_result_never_pairs_across_the_index_time():
    labs = checkups() + [hba1c(6.8, "2022-06-01 09:00"),                  # older than the gap and the lookback
                         hba1c(6.9, "2024-04-01 09:00"), hba1c(7.0, "2024-05-01 09:00")]
    res = run(labs)
    assert at_day(res, "2024-02-01")["label"] == 1
    assert onset(res)["onset_time"] == at("2024-04-01 09:00")


def test_7_iii_onset_before_the_index_reported_after_it():
    """A repeat collected before T, reported late (after T): T could not see it, the phenotype can."""
    labs = checkups() + [hba1c(7.1, "2024-01-25 09:00", released="2024-02-10 10:00"),
                         fpg(140, "2024-01-25 09:00", released="2024-02-10 10:00")]
    res = run(labs)
    assert at_day(res, "2024-02-01")["reason"] == DROP_LATE_ONSET


def test_7_iv_a_confirmation_cut_off_by_leaving_is_dropped_not_labelled_0():
    """Index 2 Feb 2024; window ends 2 March 2025 14:30. An abnormal HbA1c 20 days before that end."""
    end = at("2024-02-02 14:30") + 395 * DAYS
    leaves = member(left=(end + 30 * DAYS).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d %H:%M"))
    starter = hba1c(6.9, end - 20 * DAYS)
    res = run(checkups(YEARS[:3]) + [starter], members=[leaves])
    assert at_day(res, "2024-02-01")["reason"] == DROP_CUT_OFF
    confirmed = hba1c(7.0, end + 25 * DAYS)                 # 25 days after the window, before leaving
    res = run(checkups(YEARS[:3]) + [starter, confirmed], members=[leaves])
    assert at_day(res, "2024-02-01")["label"] == 1
    # A confirmation after leaving cannot be in the canonical tables (validate: event_after_leaving),
    # so "confirmed only after leaving" is the first case: dropped.


def test_7_iv_the_extract_cuts_off_a_confirmation_too():
    """Index 1 Aug 2025 + 395 days = 31 Aug 2026; a starter on 20 Aug 2026 cannot be confirmed by 30 Sept."""
    labs = checkups(["2025-08-01"]) + [hba1c(6.9, "2026-08-20 09:00")]
    assert at_day(run(labs), "2025-08-01")["reason"] == DROP_CUT_OFF


def test_7_v_a_known_diabetic_at_joining_is_dropped_at_every_index_date():
    res = run(checkups(**{"2022-02-01": (6.2, 118.0)}), diagnoses=[consult("2022-03-01 10:00", "E11.9", "k/c/o T2DM on OHA")])
    assert at_day(res, "2022-02-01")["reason"] == DROP_JOINING
    assert onset(res)["onset_at_joining"] and onset(res)["onset_time"] == at("2022-01-10 09:00")
    assert at_day(res, "2023-02-01")["reason"] == EXCLUSIONS["excl_known_diabetes"]


@pytest.mark.parametrize("order", [0, 1])
def test_a_known_case_text_wins_a_tie_at_the_first_consult(order):
    """Two rows of one consult share their times; D13 must not depend on which arrives first (outside review 3,
    finding 2; decided 16 Oct 2026)."""
    rows = [consult("2022-03-01 10:00", "E11.9", "DM with dyslipidemia"), consult("2022-03-01 10:00", "E11.9", "k/c/o DM on OHA")]
    res = run(checkups(**{"2022-02-01": (6.2, 118.0)}), diagnoses=rows if order == 0 else rows[::-1])
    assert onset(res)["onset_at_joining"] and at_day(res, "2022-02-01")["reason"] == DROP_JOINING


def test_a_known_case_mention_after_182_days_starts_a_flagged_label():
    """D13: outside the first 182 days the mention is kept but flagged for the Phase 7 sensitivity check."""
    res = run(checkups(**{"2022-02-01": (6.2, 118.0)}) + [hba1c(6.8, "2022-11-20 09:00")],
              diagnoses=[consult("2022-12-01 10:00", "E11.9", "k/c/o T2DM on OHA")])
    row = at_day(res, "2022-02-01")
    assert row["label"] == 1 and row["flagged"] and not onset(res)["onset_at_joining"]


def test_a_rule_3_label_from_a_plain_note_is_not_flagged():
    res = run(checkups(YEARS[:3]) + [hba1c(6.8, "2024-11-20 09:00")],
              diagnoses=[consult("2024-12-01 10:00", "E11.9", "Type 2 diabetes")])
    row = at_day(res, "2024-02-01")
    assert row["label"] == 1 and not row["flagged"] and onset(res)["rule"] == 3


def test_7_vii_an_old_untreated_uncoded_pair_is_excluded_by_item_3_alone():
    labs = checkups() + [hba1c(6.8, "2022-06-01 09:00"), hba1c(6.9, "2022-07-01 09:00")]
    row = at_day(run(labs), "2024-02-01")
    assert row["reason"] == EXCLUSIONS["excl_phenotype_met"]
    assert not row[["excl_known_diabetes", "excl_glucose_lowering", "excl_diabetic_result", "excl_other_diabetes"]].any()


# ---------------------------------------------------------------- section 8 test 6: amendments

def test_the_label_uses_the_final_version():
    labs = checkups() + [hba1c(7.0, "2024-05-01 09:00", released="2024-05-02 12:00"),
                         hba1c(5.8, "2024-05-01 09:00", released="2024-05-09 12:00"),
                         hba1c(7.1, "2024-06-15 09:00")]
    assert onset(run(labs)) is None


def test_an_index_time_between_two_versions_sees_only_the_original():
    labs = checkups() + [hba1c(6.9, "2023-06-01 09:00", released="2023-06-02 12:00"),
                         hba1c(5.8, "2023-06-01 09:00", released="2024-03-01 12:00")]
    res = run(labs)
    assert at_day(res, "2024-02-01")["reason"] == EXCLUSIONS["excl_diabetic_result"]   # T sees 6.9
    assert at_day(res, "2025-02-01")["status"] == "labelled"                           # corrected by then


def test_item_4_reads_the_version_visible_at_t():
    """A diabetic first version inside the lookback, corrected before T: not excluded."""
    labs = checkups() + [hba1c(6.9, "2024-06-01 09:00", released="2024-06-02 12:00"),
                         hba1c(5.8, "2024-06-01 09:00", released="2024-09-01 12:00")]
    assert at_day(run(labs), "2025-02-01")["status"] == "labelled"


# ---------------------------------------------------------------- the label table's sensitivity column

def test_glucose_tested_in_window():
    res = run(checkups(["2022-02-01", "2024-02-01", "2025-02-01"]))
    assert at_day(res, "2022-02-01")["glucose_tested_in_window"] == False    # noqa: E712  (no check-up in 2023)
    assert at_day(res, "2024-02-01")["glucose_tested_in_window"] == True     # noqa: E712


# ---------------------------------------------------------------- boundaries (review of step 4b)

def ist(t) -> str:
    return t.tz_convert("Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")


@pytest.mark.parametrize("days, joined", [(182, True), (183, False)])
def test_d13_counts_182_days_from_observable_joining(days, joined):
    mention = ist(at("2022-01-10 09:00") + days * DAYS)
    o = onset(run(checkups(), diagnoses=[consult(mention, "E11.9", "k/c/o T2DM on OHA", closed_hours=0)]))
    assert (o is not None and bool(o["onset_at_joining"])) == joined


def test_d13_needs_the_known_case_mention_to_be_the_first():
    dx = [consult("2022-02-20 10:00", "E11.9", "Type 2 diabetes"), consult("2022-03-01 10:00", "E11.9", "k/c/o T2DM on OHA")]
    o = onset(run(checkups() + [hba1c(6.8, "2022-02-15 09:00")], diagnoses=dx))
    assert o is not None and not o["onset_at_joining"]


def test_d13_observable_membership_starts_at_the_data_start():
    """Enrolled in 2020, before the data begin (1 Jan 2022): a known-case note in March 2022 is within 182 days."""
    res = run(checkups(), members=[member(enrolled="2020-03-01 09:00")],
              diagnoses=[consult("2022-03-01 10:00", "E11.9", "k/c/o T2DM on OHA")])
    assert onset(res)["onset_at_joining"] and onset(res)["onset_time"] == at("2022-01-01 00:00")


@pytest.mark.parametrize("days_before, excluded", [(365, True), (366, False)])
def test_item_5_gestational_365_day_boundary(days_before, excluded):
    when = ist(at("2024-02-02 14:30") - days_before * DAYS)
    res = run(checkups(), members=[member(sex="F")], diagnoses=[consult(when, "O24.4", "GDM", closed_hours=0)])
    assert (at_day(res, "2024-02-01")["reason"] == EXCLUSIONS["excl_other_diabetes"]) == excluded


def test_item_5_steroid_induced_text_excludes():
    res = run(checkups(), diagnoses=[consult("2023-11-01 10:00", None, "Steroid-induced hyperglycaemia")])
    assert at_day(res, "2024-02-01")["reason"] == EXCLUSIONS["excl_other_diabetes"]


@pytest.mark.parametrize("lab_days", [-90, 90])
def test_rule_3_at_exactly_90_days(lab_days):
    t = at("2024-05-01 10:00")
    o = onset(run(checkups(YEARS[:3]) + [hba1c(6.7, t + lab_days * DAYS)],
                  diagnoses=[consult("2024-05-01 10:00", "E11.9", "T2DM")]))
    assert o is not None and o["rule"] == 3


def test_rule_4_at_exactly_90_days():
    rx = [dispensing("2024-05-01 18:00", "A10BB12", "O1"), dispensing("2024-07-30 18:00", "A10BB12", "O2")]
    assert onset(run(checkups(YEARS[:3]), prescriptions=rx))["rule"] == 4


def test_a_teleconsult_prescription_excludes_but_is_never_a_dispensing():
    rx = [dispensing("2023-06-01 10:00", "A10BB12", "RX1"), dispensing("2023-07-15 10:00", "A10BB12", "RX2")]
    for r in rx:
        r["rx_source"] = "teleconsult_rx"
    res = run(checkups(), prescriptions=rx)
    assert at_day(res, "2024-02-01")["reason"] == EXCLUSIONS["excl_glucose_lowering"] and onset(res) is None


def test_a_combination_brand_is_one_dispensing():
    """Two component rows on one order line are one dispensing, so they never make a rule-4 pair."""
    rx = [dispensing("2024-05-01 18:00", "A10BB12", "O1"),
          dispensing("2024-05-01 18:00", "A10BH01", "O1", molecule="sitagliptin")]
    assert onset(run(checkups(YEARS[:3]), prescriptions=rx)) is None
    assert len(dispensing_lines(tables(prescriptions=rx)["prescriptions"])) == 1


def test_a_leaver_confirmed_before_leaving_is_labelled_1():
    res = run(checkups(YEARS[:3]) + [hba1c(6.9, "2024-06-01 09:00"), hba1c(7.0, "2024-07-01 09:00")],
              members=[member(left="2024-09-01 00:00")])
    assert at_day(res, "2024-02-01")["label"] == 1


def test_leaving_at_the_index_time_is_not_enrolled():
    res = run(checkups(YEARS[:3]), members=[member(left="2024-02-02 14:30")])
    assert at_day(res, "2024-02-01")["reason"] == "not enrolled at the index"


@pytest.mark.parametrize("extra_days, reason", [(0, ""), (1, DROP_CUT_OFF)])
def test_the_cut_off_boundary_is_strict(extra_days, reason):
    """A starter whose 90-day confirmation period ends exactly at leaving is not cut off; one day later it is."""
    T = at("2024-02-02 14:30")
    starter = T + 360 * DAYS                      # in the window (395 days)
    leaves = ist(starter + (90 - extra_days) * DAYS)
    res = run(checkups(YEARS[:3]) + [hba1c(6.9, starter)], members=[member(left=leaves)])
    row = at_day(res, "2024-02-01")
    assert (row["reason"] if row["status"] == "dropped" else "") == reason


def test_exclusions_work_on_any_subset_of_index_dates():
    """Steps 4d and 4e pass subsets; results follow index labels, not positions."""
    t = tables(labs=checkups(**{"2023-02-01": (7.1, 140.0)}))
    s = settings()
    L = lab_versions(t["lab_results"], s)
    dx, rx = diagnosis_flags(t["diagnoses"]), t["prescriptions"]
    X = find_checkups(L, s)
    full = exclusions(X, L, dx, rx, dispensing_lines(rx), s)
    part = exclusions(X.iloc[[3, 4]], L, dx, rx, dispensing_lines(rx), s)
    assert part.equals(full.loc[[3, 4]]) and full.loc[[3, 4]].any(axis=None)


def test_d13_skips_a_member_whose_own_pair_was_confirmed_before_the_note():
    """Decided 15 Oct 2026: a known-case note after the programme's own confirmed diagnosis only restates it."""
    labs = checkups(**{"2022-02-01": (6.8, 132.0)})                # a rule-2 pair on the first check-up
    res = run(labs, diagnoses=[consult("2022-03-01 10:00", "E11.9", "k/c/o T2DM on OHA")])
    assert not onset(res)["onset_at_joining"] and onset(res)["rule"] == 2


def test_d13_still_applies_when_only_an_unconfirmed_result_came_first():
    labs = checkups(**{"2022-02-01": (6.8, 110.0)})
    res = run(labs, diagnoses=[consult("2022-03-01 10:00", "E11.9", "k/c/o T2DM on OHA")])
    assert onset(res)["onset_at_joining"]



# ---------------------------------------------------------------- the extract and availability (review of step 4e)

AFTER_EXTRACT = "2026-10-05 12:00"


def test_a_confirming_hba1c_released_after_the_extract_does_not_make_a_label_1():
    labs = checkups(YEARS[:4]) + [hba1c(6.9, "2025-05-01 09:00"), hba1c(7.0, "2025-06-15 09:00", released=AFTER_EXTRACT)]
    assert at_day(run(labs), "2025-02-01")["label"] == 0


def test_a_rule_3_consult_closed_after_the_extract_does_not_count():
    labs = checkups(YEARS[:4]) + [hba1c(6.9, "2025-05-01 09:00")]
    dx = [consult("2025-05-10 10:00", "E11.9", "Type 2 diabetes", closed_hours=24 * 520)]   # closed in October 2026
    assert at_day(run(labs, diagnoses=dx), "2025-02-01")["label"] == 0


@pytest.mark.parametrize("icd, text", [("E10.9", "Type 1 DM"), ("O24.4", "GDM")])
def test_type_1_and_gestational_count_from_when_the_note_closed(icd, text):
    who = [member(sex="F")]
    dx = [consult("2024-02-02 10:00", icd, text, closed_hours=72)]
    assert at_day(run(checkups(), diagnoses=dx, members=who), "2024-02-01")["status"] == "labelled"
    dx = [consult("2024-02-02 10:00", icd, text, closed_hours=2)]
    assert at_day(run(checkups(), diagnoses=dx, members=who), "2024-02-01")["reason"] == EXCLUSIONS["excl_other_diabetes"]


def test_7_vi_waits_for_post_prandial_glucose_to_be_mapped():
    """Section 8 test 7 (vi), an FBS, PPBS and HbA1c day that is not an index date, needs post-prandial
    glucose in the schema (D1); until then the glucose list holds only HbA1c and fasting glucose."""
    from akosmd_risk.labels.lists import settings
    assert settings()["diabetes"]["glucose_loinc"] == ["4548-4", "1558-6"]
