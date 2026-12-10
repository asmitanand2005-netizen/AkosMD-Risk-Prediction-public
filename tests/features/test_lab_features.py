"""Step 5c: the lab features on hand-built members (design sections 4 and 5), eGFR on worked examples, the
catalogue against the code and the design, and the features of both cohorts of the adapted export."""
import math
import re
from pathlib import Path

import pandas as pd
import pytest

from akosmd_risk.features.asof import pairs_from
from akosmd_risk.features.catalogue import CALCULATORS, build_features, completeness, load_catalogue, register_families
from akosmd_risk.features.labs import ckd_epi_2021

from label_builders import DAYS, at, fpg, hba1c, lab, member, tables

ROOT = Path(__file__).resolve().parents[2]
T = at("2024-03-01 10:00")
SECOND = pd.Timedelta(seconds=1)
CAT = {e["name"]: e for e in load_catalogue()["features"]}
register_families()


def feature(name, rows=(), members=None, index_times=(T,), gap_days=0):
    """One catalogue feature for member M1 at the given index times."""
    p = pairs_from(pd.DataFrame({"member_id": ["M1"] * len(index_times), "index_time": list(index_times)}), gap_days)
    t = tables(members=members, labs=list(rows))
    t["members"] = t["members"].drop(columns=["left_at"])
    return CALCULATORS[name](t, p[["member_id", "as_of"]], CAT[name]).tolist()


def creatinine(value, collected, released=None):
    return lab("2160-0", value, collected, released)


def chol(value, collected, released=None):
    return lab("2093-3", value, collected, released)


def same(a, b):
    return all((math.isnan(x) and math.isnan(y)) if isinstance(x, float) and isinstance(y, float) and (math.isnan(x) or math.isnan(y))
               else x == pytest.approx(y) for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------- one test, one aggregation

def test_last_max_and_their_window():
    rows = [hba1c(6.4, T - 800 * DAYS), hba1c(6.2, T - 400 * DAYS), hba1c(5.9, T - 10 * DAYS)]
    assert feature("lab_hba1c_last", rows) == [5.9]
    assert feature("lab_hba1c_max", rows) == [6.2]                         # 6.4 is outside the 730-day window
    assert same(feature("lab_hba1c_last"), [float("nan")])


def test_a_result_released_after_t_is_not_seen_and_an_amendment_is_seen_at_its_version():
    c = T - 30 * DAYS
    rows = [fpg(98, c, released=c + DAYS), fpg(118, c, released=T + SECOND), fpg(104, T - 5 * DAYS, released=T + SECOND)]
    assert feature("lab_fpg_last", rows) == [98] and feature("lab_fpg_max", rows) == [98]
    assert feature("lab_fpg_last", rows, index_times=(T + SECOND,)) == [104]
    assert feature("lab_glucose_tests_n", rows) == [0]                     # its one sample is on the index day


def test_once_both_versions_are_visible_only_the_later_one_counts():
    c = T - 30 * DAYS
    rows = [fpg(118, c, released=c + DAYS), fpg(98, c, released=c + 2 * DAYS)]     # 118 corrected to 98
    assert feature("lab_fpg_max", rows) == [98] and feature("lab_fpg_last", rows) == [98]
    assert feature("lab_glucose_tests_n", rows) == [0]                     # the index day's own sample
    assert feature("lab_fpg_max", rows, index_times=(c + DAYS,)) == [118]          # before the correction


def test_chol_last():
    assert feature("lab_chol_last", [chol(180, T - 100 * DAYS), chol(210, T - 20 * DAYS)]) == [210]


def test_slopes_need_two_points_180_days_apart_and_are_per_year():
    two_close = [hba1c(5.5, T - 100 * DAYS), hba1c(5.9, T - 10 * DAYS)]
    assert same(feature("lab_hba1c_slope_year", two_close), [float("nan")])
    year = pd.Timedelta(days=365.25)
    rows = [hba1c(5.5, T - year), hba1c(5.9, T - year / 2), hba1c(6.1, T, released=T)]
    assert feature("lab_hba1c_slope_year", rows) == [pytest.approx(0.6)]   # least squares through 5.5, 5.9, 6.1
    assert feature("lab_fpg_slope_year", [fpg(95, T - year), fpg(105, T, released=T)]) == [pytest.approx(10)]


def test_fpg_sd_needs_three_samples_over_180_days():
    rows = [fpg(90, T - 400 * DAYS), fpg(100, T - 200 * DAYS)]
    assert same(feature("lab_fpg_sd", rows), [float("nan")])
    rows.append(fpg(110, T - 10 * DAYS))
    assert feature("lab_fpg_sd", rows) == [pytest.approx(10.0)]           # sample sd (n - 1) of 90, 100, 110
    assert same(feature("lab_fpg_sd", [fpg(90, T - 30 * DAYS), fpg(100, T - 20 * DAYS), fpg(110, T - 10 * DAYS)]),
                [float("nan")])                                           # three points, 20 days apart


# ---------------------------------------------------------------- glucose tests together

def test_glucose_tests_count_both_tests_before_the_index_day_and_are_zero_when_none():
    """C2 (22 Oct 2026): the index check-up's own tests are left out. Worked by hand, T = 1 Mar 2024 10:00 IST:
    the index day is 28 Feb (HbA1c and FPG, not counted); 200 days earlier an HbA1c and an FPG (2 tests, the
    FPG with two versions, counted once); 400 days earlier an FPG (1); 800 days earlier an FPG, outside the
    730-day window (0). Cholesterol is not a glucose test. Total 3."""
    day = "2024-02-28 08:00"
    assert feature("lab_glucose_tests_n", [hba1c(5.6, day), fpg(99, day), chol(190, day)]) == [0]
    assert feature("lab_glucose_tests_n") == [0]
    early = T - 200 * DAYS
    rows = [hba1c(5.6, day), fpg(99, day), hba1c(5.5, early), fpg(118, early, released=early + DAYS),
            fpg(98, early, released=early + 2 * DAYS), fpg(95, T - 400 * DAYS), fpg(92, T - 800 * DAYS),
            chol(190, early)]
    assert feature("lab_glucose_tests_n", rows) == [3]


def test_glucose_tests_and_days_between_share_the_index_day():
    """Both look back from the same index sampling day: an HbA1c on the evening of 27 Feb (Indian time) is the
    day before an FPG on 28 Feb, so it is one earlier test, one day before."""
    rows = [hba1c(5.6, "2024-02-27 20:00"), fpg(99, "2024-02-28 08:00")]
    assert feature("lab_glucose_tests_n", rows) == [1]
    assert feature("lab_days_between_glucose_tests", rows) == [1.0]


@pytest.mark.parametrize("h, f, expected", [
    (5.6, 99, 0.0), (5.7, 99, 1.0), (6.4, 99, 1.0), (5.6, 100, 1.0), (5.6, 125, 1.0), (5.6, 125.9, 1.0),
    (6.5, 99, 0.0), (5.6, 126, 0.0), (6.5, 110, 1.0)])
def test_prediabetic_range_on_the_last_sampling_day(h, f, expected):
    """HbA1c 5.7 up to 6.5 (not included) or FPG 100 up to 126 (not included); either counts."""
    day = "2024-02-28 08:00"
    assert feature("lab_prediabetic_last", [hba1c(h, day), fpg(f, day)]) == [expected]


def test_prediabetic_reads_only_the_last_sampling_day_on_the_indian_calendar():
    rows = [hba1c(6.0, "2023-09-01 08:00"), fpg(95, "2024-02-28 08:00")]
    assert feature("lab_prediabetic_last", rows) == [0.0]                  # the older 6.0 is another day
    early = [hba1c(6.0, "2024-02-29 03:00", released=T), fpg(95, "2024-02-29 06:00", released=T)]
    assert feature("lab_prediabetic_last", early) == [1.0]     # one Indian day; in UTC 28 Feb 21:30 and 29 Feb 00:30
    assert same(feature("lab_prediabetic_last", [chol(200, "2024-02-28 08:00")]), [float("nan")])


def test_diabetic_ever_looks_at_all_visible_history():
    old = [hba1c(6.7, T - 1500 * DAYS), hba1c(5.6, T - 10 * DAYS)]
    assert feature("lab_diabetic_ever", old) == [1]
    assert feature("lab_diabetic_ever", [fpg(126, T - 900 * DAYS)]) == [1]
    assert feature("lab_diabetic_ever", [fpg(125.9, T - 900 * DAYS)]) == [0]
    assert feature("lab_diabetic_ever", [hba1c(6.9, T - 10 * DAYS, released=T + SECOND)]) == [0]
    assert feature("lab_diabetic_ever") == [0]


def test_days_between_glucose_tests_is_counted_to_the_index_sampling_day():
    rows = [hba1c(5.6, "2023-02-20 09:00"), fpg(95, "2024-02-28 08:00"), hba1c(5.7, "2024-02-28 08:00")]
    assert feature("lab_days_between_glucose_tests", rows) == [373.0]      # 20 Feb 2023 to 28 Feb 2024 (a leap year)
    assert same(feature("lab_days_between_glucose_tests", rows[1:]), [float("nan")])   # nothing before the index day
    late = rows + [hba1c(5.8, "2023-08-01 09:00", released=T + SECOND)]
    assert feature("lab_days_between_glucose_tests", late) == [373.0]      # released after T, not seen


def test_days_between_uses_indian_calendar_days():
    """04:00 on 27 Feb and 06:00 on 28 Feb, Indian time, are one Indian day apart, but two UTC days apart
    (26 Feb 22:30 and 28 Feb 00:30 UTC)."""
    rows = [fpg(95, "2024-02-27 04:00"), hba1c(5.6, "2024-02-28 06:00")]
    assert feature("lab_days_between_glucose_tests", rows) == [1.0]


# ---------------------------------------------------------------- kidney function

@pytest.mark.parametrize("scr, age, female, expected", [
    (1.0, 50, False, 91.691), (0.6, 60, True, 102.693), (1.2, 70, True, 48.697), (0.7, 40, False, 119.456)])
def test_ckd_epi_2021_on_worked_examples(scr, age, female, expected):
    """Worked by hand from the published equation (Inker et al., NEJM 2021): for example, a man of 50 with
    creatinine 1.0 mg/dL: 142 x 1 x (1.0/0.9)^-1.2 x 0.9938^50 = 142 x 0.8812335 x 0.7327395 = 91.691."""
    got = ckd_epi_2021(pd.Series([scr]), pd.Series([age]), pd.Series([female])).iloc[0]
    assert got == pytest.approx(expected, abs=0.001)


def test_egfr_uses_the_age_on_the_samples_day_and_the_members_sex():
    """Born 1 May 1980: 43 on 30 Apr 2024 Indian time (the birthday is the next day), 44 on 1 May."""
    m = [member(born="1980-05-01", sex="F")]
    before = feature("lab_egfr_last", [creatinine(0.6, "2024-04-30 08:00")], m, index_times=(at("2024-05-10 10:00"),))
    on = feature("lab_egfr_last", [creatinine(0.6, "2024-05-01 08:00")], m, index_times=(at("2024-05-10 10:00"),))
    expected = ckd_epi_2021(pd.Series([0.6, 0.6]), pd.Series([43, 44]), pd.Series([True, True])).tolist()
    assert before + on == pytest.approx(expected)
    assert same(feature("lab_egfr_last", [], m), [float("nan")])


def test_egfr_is_missing_when_sex_is_not_recorded():
    """CKD-EPI needs sex; a member with a null sex (decided 16 Oct 2026) gets no eGFR rather than a guess,
    though the same creatinine gives one for a man or a woman."""
    rows = [creatinine(0.9, "2024-04-30 08:00")]
    unknown = feature("lab_egfr_last", rows, [member(sex=None)], index_times=(at("2024-05-10 10:00"),))
    assert math.isnan(unknown[0])
    for sex in ("M", "F"):
        assert not math.isnan(feature("lab_egfr_last", rows, [member(sex=sex)], index_times=(at("2024-05-10 10:00"),))[0])


# ---------------------------------------------------------------- the catalogue, the code and the design

def test_every_catalogue_feature_has_a_calculator_and_every_calculator_an_entry():
    assert set(CAT) == set(CALCULATORS)


def test_every_catalogue_feature_is_in_the_design():
    design = (ROOT / "docs" / "design" / "phase5_features.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`([a-z0-9_]+)`", design))
    assert set(CAT) <= named, sorted(set(CAT) - named)


GLUCOSE_FEATURES = ("lab_glucose_tests_n", "lab_prediabetic_last", "lab_diabetic_ever", "lab_days_between_glucose_tests")


def test_glucose_features_read_the_codes_their_catalogue_entry_names():
    """These four read the HbA1c and fasting glucose codes from configs/labels.yaml (one source with the
    labels), so their catalogue `concept` is documentation; it must name the same codes (outside review 4)."""
    from akosmd_risk.labels.lists import settings
    d = settings()["diabetes"]
    for name in GLUCOSE_FEATURES:
        assert CAT[name]["concept"] == [d["hba1c_loinc"], d["fpg_loinc"]], name


def test_lab_feature_tasks_follow_the_design():
    hypertension = {n for n, e in CAT.items() if "hypertension" in e["tasks"] and e["family"] == "labs"}
    assert hypertension == {"lab_hba1c_last", "lab_egfr_last", "lab_chol_last"}


# ---------------------------------------------------------------- the adapted export (integration)

@pytest.mark.parametrize("task", ["diabetes", "hypertension"])
def test_features_of_the_adapted_export(adapted, task):
    from akosmd_risk.labels.cohort import final_cohort
    from akosmd_risk.labels.diabetes import diabetes_labels
    from akosmd_risk.labels.hypertension import hypertension_labels
    labels = diabetes_labels if task == "diabetes" else hypertension_labels
    C = final_cohort(labels(adapted["tables"]).index_dates, task)
    cohort = C.loc[C["sampled"], ["member_id", "index_time"]].reset_index(drop=True)     # the cohort file's rows
    out = build_features(adapted["tables"], cohort, task)
    assert len(out) == len(cohort) and out[["member_id", "index_time"]].equals(cohort[["member_id", "index_time"]].reset_index(drop=True))
    report = completeness(out).set_index("feature")
    assert (report["share_missing"] < 1).all()                            # every feature has some values
    assert report.loc["lab_hba1c_last", "max"] < 15 and report.loc["lab_egfr_last", "min"] > 0
    if task == "diabetes":
        assert report.loc["lab_hba1c_last", "share_missing"] < 0.05       # the index check-up has a glucose test
        # C2: the count leaves out the index check-up's own tests, so a first check-up counts 0; with no earlier
        # test at all (days between missing, no window) the count (730-day window) must be 0 too
        no_earlier = out["lab_days_between_glucose_tests"].isna()
        assert no_earlier.any() and (out.loc[no_earlier, "lab_glucose_tests_n"] == 0).all()
        # an earlier test well inside the window is counted (30-day margin: T can fall days after the sampling day)
        assert (out.loc[out["lab_days_between_glucose_tests"] <= 700, "lab_glucose_tests_n"] >= 1).all()
        assert report.loc["lab_days_between_glucose_tests", "min"] > 0
        assert report.loc["lab_hba1c_last", "max"] < 6.5 and report.loc["lab_fpg_last", "max"] < 126   # D3 excludes these
        assert report.loc["lab_prediabetic_last", "share_missing"] == 0


# ---------------------------------------------------------------- added after the independent review

def test_egfr_reads_the_last_creatinine_in_the_window():
    """The last of two creatinines in the window counts; one older than 730 days is not seen at all."""
    rows = [creatinine(2.0, T - 800 * DAYS), creatinine(0.8, T - 300 * DAYS), creatinine(1.1, T - 20 * DAYS)]
    expected = ckd_epi_2021(pd.Series([1.1]), pd.Series([43]), pd.Series([False])).tolist()   # born 1 May 1980
    assert feature("lab_egfr_last", rows) == pytest.approx(expected)
    assert same(feature("lab_egfr_last", rows[:1]), [float("nan")])


def test_days_between_looks_back_past_730_days():
    """The design's window for this feature is all history: a previous test three years back still counts."""
    rows = [hba1c(5.6, "2021-01-15 09:00"), fpg(95, "2024-02-28 08:00")]
    assert feature("lab_days_between_glucose_tests", rows) == [1139.0]   # 3 x 365 to 15 Jan 2024, then 44 days


def test_prediabetic_last_day_is_by_collection_not_by_release():
    """The HbA1c of 10 Jan is released last, but 20 Feb is the last day a sample was collected."""
    rows = [hba1c(6.0, "2024-01-10 08:00", released="2024-02-29 09:00"),
            fpg(95, "2024-02-20 08:00", released="2024-02-21 09:00")]
    assert feature("lab_prediabetic_last", rows) == [0.0]


def test_prediabetic_ignores_the_day_before_the_last():
    rows = [hba1c(6.0, "2024-02-27 08:00"), fpg(95, "2024-02-28 08:00")]
    assert feature("lab_prediabetic_last", rows) == [0.0]


@pytest.mark.parametrize("name, rows, expected", [
    ("lab_prediabetic_last", [hba1c(6.4, "2024-02-20 08:00", released="2024-02-21 09:00"),
                              hba1c(6.6, "2024-02-20 08:00", released="2024-02-23 09:00")], [0.0]),
    ("lab_diabetic_ever", [hba1c(6.6, "2021-02-20 08:00", released="2021-02-21 09:00"),
                           hba1c(6.2, "2021-02-20 08:00", released="2021-02-23 09:00")], [0]),
    ("lab_egfr_last", [creatinine(0.9, "2024-02-20 08:00", released="2024-02-21 09:00"),
                       creatinine(1.4, "2024-02-20 08:00", released="2024-02-23 09:00")],
     ckd_epi_2021(pd.Series([1.4]), pd.Series([43]), pd.Series([False])).tolist()),
])
def test_an_amended_result_counts_only_at_its_latest_visible_version(name, rows, expected):
    assert feature(name, rows) == pytest.approx(expected)


def test_many_pairs_give_each_pair_its_own_values():
    """Members with and without labs, one with two index times, in an order where positions and members
    differ: every lab feature of a pair equals its value when computed alone."""
    members = [member("M1"), member("M2", sex="F", born="1975-08-15"), member("M3", born="1990-01-20")]
    m1 = [hba1c(5.9, T - 900 * DAYS, member_id="M1"), fpg(104, T - 500 * DAYS, member_id="M1"),
          hba1c(6.1, T - 450 * DAYS, member_id="M1"), lab("2160-0", 0.9, T - 500 * DAYS, member_id="M1"),
          lab("2093-3", 190, T - 500 * DAYS, member_id="M1"), hba1c(5.6, T - 30 * DAYS, member_id="M1"),
          fpg(99, T - 30 * DAYS, member_id="M1"), lab("2160-0", 1.1, T - 30 * DAYS, member_id="M1")]
    m3 = [lab("2093-3", 220, T - 100 * DAYS, member_id="M3"), lab("2160-0", 0.8, T - 100 * DAYS, member_id="M3")]
    t = tables(members=members, labs=m1 + m3)
    t["members"] = t["members"].drop(columns=["left_at"])
    order = [("M2", T), ("M1", T - 400 * DAYS), ("M3", T), ("M1", T)]

    def values(name, chosen):
        p = pairs_from(pd.DataFrame(chosen, columns=["member_id", "index_time"]))
        return CALCULATORS[name](t, p[["member_id", "as_of"]], CAT[name]).tolist()

    for name in [n for n, e in CAT.items() if e["family"] == "labs"]:
        assert same(values(name, order), [values(name, [one])[0] for one in order]), name
    assert same(values("lab_prediabetic_last", order), [float("nan"), 1.0, float("nan"), 0.0])
