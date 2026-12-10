"""Step 4c: the hypertension rules on hand-built members (design 4.1 to 4.3, section 6; section 8 test 8).

Unless a test says otherwise, member M1 (born 1980, joined 10 January 2022) has a hypertension
consult on 1 March 2022 (I10), telmisartan delivered every month, and an index kiosk reading at
10:00 on 1 March 2024 (Indian time), synced 2 minutes later: T is 1 March 2024 10:02.
"""
import pandas as pd
import pytest

from akosmd_risk.labels.bp import bp_readings, home_sessions
from akosmd_risk.labels.hypertension import (AT_RISK, DROP_EXTRACT, DROP_LEFT, NOT_DIAGNOSED, NOT_TREATED,
                                             hypertension_labels)

from label_builders import DAYS, DX, at, consult, dispensing, home, kiosk, member, monthly, tables

INDEX = "2024-03-01 10:00"
T = at(INDEX) + pd.Timedelta(minutes=2)
def ist(t) -> str:
    return t.tz_convert("Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")


def run(vitals, diagnoses=DX, prescriptions=None, members=None, **kw):
    t = tables(members=members, diagnoses=diagnoses, vitals=vitals,
               prescriptions=monthly() if prescriptions is None else prescriptions)
    return hypertension_labels(t, **kw).index_dates


def index_row(X, when=INDEX):
    hit = X[X["reading_time"] == at(when)]
    assert len(hit) == 1
    return hit.iloc[0]


def after(days, hours=0) -> pd.Timestamp:
    return T + days * DAYS + pd.Timedelta(hours=hours)


# ---------------------------------------------------------------- index dates and at-risk checks (4.1, 4.2)

def test_a_controlled_treated_hypertensive_is_at_risk_and_t_is_the_sync_time():
    row = index_row(run(kiosk(INDEX, 128, 82)))
    assert row["status"] == "labelled" and row["label"] == 0 and row["index_time"] == T


def test_diagnosis_is_needed():
    row = index_row(run(kiosk(INDEX, 128, 82), diagnoses=[]))
    assert row["status"] == "labelled"                     # two telmisartan dispensings 30 days apart diagnose
    rx = monthly("C07AB02", "metoprolol")                  # multi-use class alone does not (D4c)
    assert index_row(run(kiosk(INDEX, 128, 82), diagnoses=[], prescriptions=rx))["reason"] == NOT_DIAGNOSED
    dx = [consult("2022-03-01 10:00", "I15.0", "Secondary hypertension")]   # I15 is not included (D4b)
    assert index_row(run(kiosk(INDEX, 128, 82), diagnoses=dx, prescriptions=rx))["reason"] == NOT_DIAGNOSED
    dx = [consult("2022-03-01 10:00", None, "Known hypertensive on meds")]  # hypertension text counts
    assert index_row(run(kiosk(INDEX, 128, 82), diagnoses=dx, prescriptions=rx))["status"] == "labelled"


@pytest.mark.parametrize("days_before, treated", [(180, True), (181, False)])
def test_treatment_means_a_bp_dispensing_in_the_180_days_before_t(days_before, treated):
    rx = monthly(end="2023-06-01") + [dispensing(ist(T - days_before * DAYS), "C09CA07", "LAST", molecule="telmisartan")]
    row = index_row(run(kiosk(INDEX, 128, 82), prescriptions=rx))
    assert (row["reason"] != NOT_TREATED) == treated


def test_8_i_a_high_index_reading_is_not_at_risk():
    assert index_row(run(kiosk(INDEX, 150, 95)))["reason"] == AT_RISK["index_high"]


def test_8_ii_a_high_90_day_kiosk_mean_is_not_at_risk():
    """The design's numbers: an index reading of 130/80 with a visible 90-day kiosk mean of 145/92."""
    v = kiosk(ist(T - 30 * DAYS), 152, 98) + kiosk(ist(T - 20 * DAYS), 153, 98) + kiosk(INDEX, 130, 80)
    assert index_row(run(v))["reason"] == AT_RISK["mean_high"]


def test_a_rule_completed_in_the_90_days_before_t_is_not_at_risk():
    v = kiosk(INDEX, 124, 80)
    for d in range(20, 12, -1):                            # 8 high home sessions on 8 days
        v += home(ist(T - d * DAYS), 142, 88)
    assert index_row(run(v))["reason"] == AT_RISK["rule_met_before"]


def test_a_reading_synced_after_t_is_not_in_the_90_day_mean():
    late = kiosk(ist(T - 5 * DAYS), 170, 110, synced_minutes=8 * 24 * 60)   # synced 3 days after T
    assert index_row(run(late + kiosk(INDEX, 128, 82)))["status"] == "labelled"


# ---------------------------------------------------------------- the outcome rule (4.3)

@pytest.mark.parametrize("gap_days, label", [(7, 1), (6, 0)])
def test_kiosk_route_two_high_readings_at_least_7_days_apart(gap_days, label):
    v = kiosk(INDEX, 128, 82) + kiosk(ist(after(10)), 150, 95) + kiosk(ist(after(10 + gap_days)), 150, 95)
    assert index_row(run(v))["label"] == label


@pytest.mark.parametrize("second, label", [(after(182), 1), (after(182) + pd.Timedelta(minutes=1), 0)])
def test_the_window_is_182_days(second, label):
    v = kiosk(INDEX, 128, 82) + kiosk(ist(after(100)), 150, 95) + kiosk(ist(second), 150, 95)
    assert index_row(run(v))["label"] == label


def test_8_iii_a_reading_before_t_cannot_help_complete_the_pair():
    v = kiosk(ist(T - 20 * DAYS), 142, 88) + kiosk(INDEX, 118, 76) + kiosk(ist(after(10)), 150, 95)
    row = index_row(run(v))
    assert row["status"] == "labelled" and row["label"] == 0


def eight_home_sessions(start_day=1, n=8, sbp=140, dbp=86, mode="device"):
    v = []
    for d in range(start_day, start_day + n):
        v += home(ist(after(d)), sbp, dbp, mode=mode)
    return v


@pytest.mark.parametrize("n, label", [(8, 1), (7, 0)])
def test_home_route_8_sessions_in_14_days_at_135_85(n, label):
    row = index_row(run(kiosk(INDEX, 128, 82) + eight_home_sessions(n=n)))
    assert row["label"] == label and (row["route"] == "home") == bool(label)


def test_home_route_threshold_is_lower_than_the_clinic_one():
    assert index_row(run(kiosk(INDEX, 128, 82) + eight_home_sessions(sbp=134, dbp=86)))["label"] == 1   # diastolic 85+
    assert index_row(run(kiosk(INDEX, 128, 82) + eight_home_sessions(sbp=134, dbp=84)))["label"] == 0


def test_8_iv_home_sessions_before_t_do_not_count():
    v = kiosk(INDEX, 128, 82)
    for d in range(7, 1, -1):
        v += home(ist(T - d * DAYS), 142, 88)              # 6 high sessions in the 7 days before T
    for d in (1, 3, 5):
        v += home(ist(after(d)), 142, 88)                  # 3 after
    assert index_row(run(v))["label"] == 0


def test_manual_entries_are_left_out_unless_asked_and_a_missing_mode_counts():
    v = kiosk(INDEX, 128, 82) + eight_home_sessions(mode="manual")
    assert index_row(run(v))["label"] == 0
    assert index_row(run(v, include_manual=True))["label"] == 1
    assert index_row(run(kiosk(INDEX, 128, 82) + eight_home_sessions(mode=None)))["label"] == 1


def test_the_kiosk_only_label_ignores_home_sessions():
    assert index_row(run(kiosk(INDEX, 128, 82) + eight_home_sessions(), kiosk_only=True))["label"] == 0


def test_8_v_sessions_are_anchored_to_their_first_reading():
    def sessions(offsets):
        v = []
        for s in offsets:
            v += home(ist(after(1) + pd.Timedelta(seconds=s)), 130, 80)
        return home_sessions(bp_readings(tables(vitals=v)["vitals"], "home_bp"))
    assert sessions([0, 90, 180])["n_readings"].tolist() == [2, 1]
    assert sessions([0, 120])["n_readings"].tolist() == [2]
    assert sessions([0, 121])["n_readings"].tolist() == [1, 1]
    s = sessions([0, 60])
    assert s.iloc[0]["event_time"] == after(1) + pd.Timedelta(seconds=60)      # timed at its last reading


# ---------------------------------------------------------------- follow-up (D20) and inclusion

def test_a_window_past_the_extract_is_dropped():
    X = run(kiosk("2026-05-01 10:00", 128, 82))
    assert index_row(X, "2026-05-01 10:00")["reason"] == DROP_EXTRACT


def test_a_leaver_without_an_outcome_is_dropped_and_with_one_is_labelled_1():
    left, rx = member(left="2024-06-01 00:00"), monthly(end="2024-05-01")
    assert index_row(run(kiosk(INDEX, 128, 82), members=[left], prescriptions=rx))["reason"] == DROP_LEFT
    v = kiosk(INDEX, 128, 82) + kiosk(ist(after(10)), 150, 95) + kiosk(ist(after(20)), 150, 95)
    assert index_row(run(v, members=[left], prescriptions=rx))["label"] == 1


def test_under_21_is_not_included():
    assert index_row(run(kiosk(INDEX, 128, 82), members=[member(born="2004-01-01")]))["reason"] == "under 21 at the index"


def test_the_first_draft_rule_keeps_a_high_index_reading():
    """The step 4c report puts the first draft's at-risk rule beside the chosen one (D16)."""
    row = index_row(run(kiosk(INDEX, 150, 95), at_risk=("rule_met_before",)))
    assert row["status"] == "labelled"



# ---------------------------------------------------------------- boundaries (review of step 4c)

def test_home_sessions_synced_after_t_do_not_complete_the_rule_before_t():
    v = kiosk(INDEX, 124, 80)
    for d in range(20, 12, -1):
        v += home(ist(T - d * DAYS), 142, 88, uploaded_minutes=21 * 24 * 60)
    assert index_row(run(v))["status"] == "labelled"


def test_a_completing_reading_synced_after_the_extract_gives_label_0():
    index = "2026-03-01 10:00"
    t = at(index) + pd.Timedelta(minutes=2)
    v = kiosk(index, 128, 82) + kiosk(t + 100 * DAYS, 150, 95) + kiosk(t + 175 * DAYS, 150, 95, synced_minutes=60 * 24 * 60)
    row = index_row(run(v), index)
    assert row["status"] == "labelled" and row["label"] == 0


@pytest.mark.parametrize("extra, reason", [(pd.Timedelta(0), AT_RISK["mean_high"]), (pd.Timedelta(minutes=1), "")])
def test_the_90_day_mean_includes_a_reading_exactly_90_days_before_t(extra, reason):
    v = kiosk(T - 90 * DAYS - extra, 160, 100) + kiosk(INDEX, 130, 80)
    assert index_row(run(v))["reason"] == reason


@pytest.mark.parametrize("span_minutes, label", [(14 * 24 * 60, 0), (14 * 24 * 60 - 1, 1)])
def test_the_home_window_is_14_days_open_at_its_start(span_minutes, label):
    first = after(1)
    times = [first] + [first + pd.Timedelta(days=d) for d in range(1, 7)] + [first + pd.Timedelta(minutes=span_minutes)]
    v = kiosk(INDEX, 128, 82)
    for t in times:
        v += home(t, 140, 86)
    assert index_row(run(v))["label"] == label


@pytest.mark.parametrize("gap, diagnosed", [(30, True), (29, False)])
def test_two_core_dispensings_must_be_30_days_apart(gap, diagnosed):
    rx = [dispensing(ist(T - 60 * DAYS), "C09CA07", "A", molecule="telmisartan"),
          dispensing(ist(T - (60 - gap) * DAYS), "C09CA07", "B", molecule="telmisartan")]
    row = index_row(run(kiosk(INDEX, 128, 82), diagnoses=[], prescriptions=rx))
    assert (row["reason"] != NOT_DIAGNOSED) == diagnosed


@pytest.mark.parametrize("s, d, high", [(140, 80, True), (120, 90, True), (139, 89, False)])
def test_the_clinic_threshold_is_140_or_90_inclusive(s, d, high):
    assert (index_row(run(kiosk(INDEX, s, d)))["reason"] == AT_RISK["index_high"]) == high
    v = kiosk(INDEX, 128, 82) + kiosk(ist(after(10)), s, d) + kiosk(ist(after(20)), s, d)
    assert index_row(run(v))["label"] == int(high)


def test_home_diastolic_exactly_85_counts():
    assert index_row(run(kiosk(INDEX, 128, 82) + eight_home_sessions(sbp=134, dbp=85)))["label"] == 1


def test_a_consult_closed_after_t_does_not_diagnose():
    dx = [consult(ist(T - pd.Timedelta(hours=1)), "I10", "HTN", closed_hours=2)]
    row = index_row(run(kiosk(INDEX, 128, 82), diagnoses=dx, prescriptions=monthly("C07AB02", "metoprolol")))
    assert row["reason"] == NOT_DIAGNOSED


@pytest.mark.parametrize("code", ["I11.9", "I12.9", "I13.0"])
def test_i11_to_i13_diagnose(code):
    dx = [consult("2022-03-01 10:00", code, "Hypertensive heart disease")]
    assert index_row(run(kiosk(INDEX, 128, 82), diagnoses=dx, prescriptions=monthly("C07AB02", "metoprolol")))["status"] == "labelled"


def test_a_kiosk_pair_before_t_is_not_at_risk():
    v = (kiosk(ist(T - 60 * DAYS), 110, 70) + kiosk(ist(T - 50 * DAYS), 110, 70) + kiosk(ist(T - 40 * DAYS), 142, 80)
         + kiosk(ist(T - 30 * DAYS), 142, 80) + kiosk(INDEX, 120, 75))
    assert index_row(run(v))["reason"] == AT_RISK["rule_met_before"]


def test_completion_exactly_at_leaving_is_dropped():
    second = after(20)
    v = kiosk(INDEX, 128, 82) + kiosk(ist(after(10)), 150, 95) + kiosk(second, 150, 95)
    row = index_row(run(v, members=[member(left=ist(second))], prescriptions=monthly(end="2024-03-01")))
    assert row["reason"] == DROP_LEFT


@pytest.mark.parametrize("extra, dropped", [(pd.Timedelta(0), False), (pd.Timedelta(seconds=1), True)])
def test_the_window_may_end_exactly_at_the_extract(extra, dropped):
    t = at("2026-09-30 23:59:59") - 182 * DAYS + extra
    row = run(kiosk(t - pd.Timedelta(minutes=2), 128, 82)).iloc[0]
    assert (row["reason"] == DROP_EXTRACT) == dropped


def test_enrolled_after_t_is_not_included():
    assert index_row(run(kiosk(INDEX, 128, 82), members=[member(enrolled="2024-03-01 10:05")]))["reason"] == "not enrolled at the index"


def test_cuff_before_t():
    assert index_row(run(kiosk(INDEX, 128, 82) + home(ist(T - 5 * DAYS), 120, 75)))["cuff_before"]
    assert not index_row(run(kiosk(INDEX, 128, 82) + home(ist(after(5)), 120, 75)))["cuff_before"]


def test_a_session_is_available_when_its_last_upload_arrives_and_averages_its_readings():
    t0 = after(1)
    v = home(t0, 130, 80, uploaded_minutes=10) + home(t0 + pd.Timedelta(seconds=60), 140, 90, uploaded_minutes=1)
    s = home_sessions(bp_readings(tables(vitals=v)["vitals"], "home_bp")).iloc[0]
    assert s["available_time"] == t0 + pd.Timedelta(minutes=10) and (s["sbp"], s["dbp"]) == (135, 85)



def test_a_kiosk_reading_synced_after_the_extract_does_not_complete_the_rule():
    v = kiosk(INDEX, 128, 82) + kiosk(ist(after(10)), 150, 95) + kiosk(ist(after(20)), 150, 95, synced_minutes=60 * 24 * 1000)
    assert index_row(run(v))["label"] == 0
