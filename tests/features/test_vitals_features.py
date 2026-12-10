"""Step 5d: the vitals features on hand-built members (design sections 4 and 5): kiosk BP, pulse and
anthropometry, and home BP from device sessions; several members together; both cohorts of the adapted export."""
import math

import pandas as pd
import pytest

from akosmd_risk.features.asof import pairs_from
from akosmd_risk.features.catalogue import CALCULATORS, build_features, completeness, load_catalogue, register_families
from akosmd_risk.labels.bp import latest_synced

from label_builders import DAYS, at, home, kiosk, member, tables

T = at("2024-03-01 10:00")
SECOND = pd.Timedelta(seconds=1)
MINUTE = pd.Timedelta(minutes=1)
NAN = float("nan")
CAT = {e["name"]: e for e in load_catalogue()["features"]}
register_families()


def measure(name, value, when, member_id="M1", synced_minutes=2):
    """One kiosk row of a measure other than BP (weight_kg, height_cm, pulse)."""
    t = at(when) if isinstance(when, str) else when
    unit = {"weight_kg": "kg", "height_cm": "cm", "pulse": "/min"}[name]
    return [{"member_id": member_id, "measure": name, "value": float(value), "unit": unit, "device_type": "kiosk",
             "entry_mode": None, "event_time": t, "available_time": t + pd.Timedelta(minutes=synced_minutes)}]


def feature(name, vitals=(), members=None, index_times=(T,), gap_days=0):
    """One catalogue feature for member M1 at the given index times."""
    p = pairs_from(pd.DataFrame({"member_id": ["M1"] * len(index_times), "index_time": list(index_times)}), gap_days)
    t = tables(members=members, vitals=list(vitals))
    t["members"] = t["members"].drop(columns=["left_at"])
    return CALCULATORS[name](t, p[["member_id", "as_of"]], CAT[name]).tolist()


def same(a, b):
    assert len(a) == len(b), (a, b)
    return all((math.isnan(x) and math.isnan(y)) if (isinstance(x, float) and math.isnan(x)) or (isinstance(y, float) and math.isnan(y))
               else x == pytest.approx(y) for x, y in zip(a, b))


def sessions(days_before, sbp, dbp, hour="08:00", mode="device"):
    """One home reading per day, `days_before` days before T, at the given Indian time, uploaded at once."""
    out = []
    for d in days_before:
        day = (T - d * DAYS).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d")
        out += home(f"{day} {hour}", sbp, dbp, mode=mode, uploaded_minutes=0)
    return out


# ---------------------------------------------------------------- kiosk BP

def test_kiosk_last_is_by_event_time_and_late_syncs_are_invisible():
    v = kiosk(T - 100 * DAYS, 150, 95) + kiosk(T - 10 * DAYS, 132, 84, synced_minutes=10 * 24 * 60 + 1)
    assert feature("kiosk_sbp_last", v) == [150] and feature("kiosk_dbp_last", v) == [95]
    later = T + 2 * MINUTE
    assert feature("kiosk_sbp_last", v, index_times=(later,)) == [132]
    assert same(feature("kiosk_sbp_last", kiosk(T - 400 * DAYS, 150, 95)), [NAN])          # outside 365 days


def test_the_index_reading_is_the_latest_synced_with_the_cohort_tie_rule():
    """F11: a reading taken earlier but synced later is the index reading at its sync time; two readings synced
    together give the later-taken one."""
    v = kiosk(T - 3 * DAYS, 150, 95, synced_minutes=3 * 24 * 60) + kiosk(T - DAYS, 125, 80)
    assert feature("kiosk_sbp_index", v) == [150] and feature("kiosk_dbp_index", v) == [95]
    together = kiosk(T - 30 * MINUTE, 150, 95, synced_minutes=30) + kiosk(T - 10 * MINUTE, 128, 82, synced_minutes=10)
    assert feature("kiosk_sbp_index", together) == [128]
    # bp_readings hands rows over sorted by event_time, so check the tie rule itself on rows in the other order
    unsorted = pd.DataFrame({"q": [0, 0], "event_time": [T - 10 * MINUTE, T - 30 * MINUTE], "available_time": [T, T],
                             "sbp": [128, 150]})
    assert latest_synced(unsorted, "q")["sbp"].tolist() == [128]
    assert feature("kiosk_sbp_index", kiosk(T - 800 * DAYS, 140, 90)) == [140]               # no window
    assert same(feature("kiosk_sbp_index"), [NAN])


def test_kiosk_mean_max_sd_and_slope():
    v = kiosk(T - 200 * DAYS, 120, 80) + kiosk(T - 80 * DAYS, 130, 82) + kiosk(T - 20 * DAYS, 140, 90)
    assert feature("kiosk_sbp_mean_90", v) == [135] and feature("kiosk_dbp_mean_90", v) == [86]
    assert feature("kiosk_sbp_max_365", v + kiosk(T - 400 * DAYS, 170, 100)) == [140]
    assert feature("kiosk_sbp_sd_365", v) == [pytest.approx(10.0)]
    assert same(feature("kiosk_sbp_sd_365", v[2:]), [NAN])                                  # two readings
    old = kiosk(T - 400 * DAYS, 250, 100)                                                   # outside 365 days
    assert feature("kiosk_sbp_sd_365", v + old) == [pytest.approx(10.0)]
    year = pd.Timedelta(days=365.25)
    trend = kiosk(T - year / 2, 120, 80) + kiosk(T - year / 4, 125, 80) + kiosk(T - MINUTE * 5, 130, 80, synced_minutes=1)
    assert feature("kiosk_sbp_slope_year", trend) == [pytest.approx(20.0, rel=1e-3)]
    assert feature("kiosk_sbp_slope_year", trend + old) == [pytest.approx(20.0, rel=1e-3)]
    close = kiosk(T - 60 * DAYS, 120, 80) + kiosk(T - 40 * DAYS, 125, 80) + kiosk(T - 20 * DAYS, 130, 80)
    assert same(feature("kiosk_sbp_slope_year", close), [NAN])                              # spans 40 days


def test_pulse_last():
    assert feature("kiosk_pulse_last", measure("pulse", 72, T - 30 * DAYS) + measure("pulse", 80, T - 5 * DAYS)) == [80]
    assert same(feature("kiosk_pulse_last", measure("pulse", 72, T - 366 * DAYS)), [NAN])   # outside 365 days


def test_the_slope_runs_through_visit_means():
    """The user's decision (22 Oct 2026). Visits 180, 90 and 1 days before T: 120, then 124, then a high 160 with
    a recheck of 128 three minutes later (one visit, mean 144). Worked by hand: x = 0, 90 and 179 days in years
    (0, 0.24641, 0.49008), y = 120, 124, 144; the least-squares slope is 48.91 mmHg a year. Fitted through the
    four single readings instead (the old rule), the recheck pair gives 51.92."""
    first = T - 180 * DAYS
    v = (kiosk(first, 120, 80) + kiosk(T - 90 * DAYS, 124, 80) + kiosk(T - DAYS, 160, 95)
         + kiosk(T - DAYS + 3 * MINUTE, 128, 84))
    assert feature("kiosk_sbp_slope_year", v) == [pytest.approx(48.91076, abs=1e-4)]   # 48.91032 if timed at the recheck
    assert abs(feature("kiosk_sbp_slope_year", v)[0] - 51.92) > 2          # not the reading-based slope


def test_the_slope_needs_three_visits_not_three_readings():
    """Three readings 100 days apart in all, but two are one visit (3 minutes apart): two visits, so missing."""
    v = kiosk(T - 100 * DAYS, 120, 80) + kiosk(T - DAYS, 150, 95) + kiosk(T - DAYS + 3 * MINUTE, 118, 80)
    assert same(feature("kiosk_sbp_slope_year", v), [NAN])


# ---------------------------------------------------------------- kiosk visits

def test_visits_count_distinct_kiosk_moments_of_any_measure():
    visit = kiosk(T - 10 * DAYS, 130, 85) + measure("weight_kg", 70, T - 10 * DAYS) + measure("pulse", 72, T - 10 * DAYS)
    v = visit + measure("height_cm", 170, T - 50 * DAYS) + kiosk(T - 400 * DAYS, 130, 85)
    assert feature("kiosk_visits_n", v) == [2] and feature("kiosk_visits_n") == [0]
    assert feature("kiosk_visits_n", v + home(T - DAYS, 130, 85)) == [2]                     # home is not a visit


def test_days_since_previous_visit_is_counted_to_the_index_reading():
    v = (measure("weight_kg", 70, T - 40 * DAYS) + kiosk(T - 400 * DAYS, 130, 85)
         + kiosk(T - 2 * DAYS, 128, 82, synced_minutes=2 * 24 * 60 - 1))
    assert feature("kiosk_days_since_prev", v) == [38.0]          # a weight-only visit counts
    assert same(feature("kiosk_days_since_prev", kiosk(T - 2 * DAYS, 128, 82)), [NAN])
    late = v + measure("weight_kg", 71, T - 20 * DAYS, synced_minutes=30 * 24 * 60)        # synced after T
    assert feature("kiosk_days_since_prev", late) == [38.0]
    # F11's tie rule: a reading taken 5 days before T but synced 10 minutes before T is the index reading,
    # though another was taken later (1 day before T); its previous visit is 40 days before T.
    tie = (kiosk(T - 5 * DAYS, 150, 95, synced_minutes=5 * 24 * 60 - 10) + kiosk(T - DAYS, 120, 80)
           + kiosk(T - 40 * DAYS, 130, 85))
    assert feature("kiosk_sbp_index", tie) == [150] and feature("kiosk_days_since_prev", tie) == [35.0]


def test_readings_within_10_minutes_of_a_visits_first_reading_are_one_visit():
    """The user's decision (22 Oct 2026): a recheck minutes later is the same visit. Anchored at the first
    reading, as home sessions are: readings at 0, 6 and 12 minutes are two visits (12 is more than 10 minutes
    after 0), not one chain; at 0 and 10 minutes exactly, one visit; at 0 and 11, two."""
    day = T - 10 * DAYS
    at_min = lambda *m: sum((kiosk(day + k * MINUTE, 130, 85) for k in m), [])     # noqa: E731
    assert feature("kiosk_visits_n", at_min(0, 3)) == [1]
    assert feature("kiosk_visits_n", at_min(0, 10)) == [1]
    assert feature("kiosk_visits_n", at_min(0, 11)) == [2]
    assert feature("kiosk_visits_n", at_min(0, 6, 12)) == [2]
    assert feature("kiosk_visits_n", at_min(0, 3) + measure("weight_kg", 70, day + 5 * MINUTE)) == [1]


def test_a_recheck_minutes_before_the_index_reading_is_not_the_previous_visit():
    """Before, a recheck 4 minutes before the index reading made days since the previous visit 0.003; now the
    index reading's own visit is skipped and the previous visit is 30 days before T, so 28 days before the index reading, counted from its first
    reading (a recheck of that visit 5 minutes later does not move it)."""
    v = (kiosk(T - 30 * DAYS, 130, 85) + kiosk(T - 30 * DAYS + 5 * MINUTE, 128, 84)
         + kiosk(T - 2 * DAYS - 4 * MINUTE, 150, 95) + kiosk(T - 2 * DAYS, 136, 86))
    assert feature("kiosk_days_since_prev", v) == [pytest.approx(28.0)]
    assert same(feature("kiosk_days_since_prev", kiosk(T - 2 * DAYS - 4 * MINUTE, 150, 95) + kiosk(T - 2 * DAYS, 136, 86)),
                [NAN])


# ---------------------------------------------------------------- anthropometry

def test_bmi_uses_the_median_of_all_visible_heights():
    v = (measure("height_cm", 170, T - 900 * DAYS) + measure("height_cm", 168, T - 400 * DAYS)
         + measure("height_cm", 200, T - 100 * DAYS) + measure("weight_kg", 80, T - 50 * DAYS)
         + measure("weight_kg", 75, T - 10 * DAYS))
    assert feature("kiosk_bmi_last", v) == [pytest.approx(75 / 1.70 ** 2)]
    assert same(feature("kiosk_bmi_last", v[:3]), [NAN])                                    # no weight
    assert same(feature("kiosk_bmi_last", v[3:]), [NAN])                                    # no height
    assert same(feature("kiosk_bmi_last", measure("height_cm", 170, T - 100 * DAYS) + measure("weight_kg", 70, T - 400 * DAYS)),
                [NAN])                                                                      # weight outside 365


def test_weight_change_needs_180_days_between_first_and_last():
    v = measure("weight_kg", 70, T - 300 * DAYS) + measure("weight_kg", 74, T - 200 * DAYS) + measure("weight_kg", 73, T - 5 * DAYS)
    assert feature("kiosk_weight_change_365", v) == [pytest.approx(3.0)]
    assert feature("kiosk_weight_change_365", v[1:]) == [pytest.approx(-1.0)]               # 195 days apart
    assert same(feature("kiosk_weight_change_365", measure("weight_kg", 70, T - 100 * DAYS) + v[2:]), [NAN])   # 95 days
    exact = measure("weight_kg", 70, T - 185 * DAYS) + measure("weight_kg", 72, T - 5 * DAYS)
    assert feature("kiosk_weight_change_365", exact) == [pytest.approx(2.0)]                # exactly 180 days
    # first and last by when weighed, not by when synced: the older weight synced last still comes first
    synced_late = measure("weight_kg", 70, T - 300 * DAYS, synced_minutes=299 * 24 * 60) + measure("weight_kg", 73, T - 5 * DAYS)
    assert feature("kiosk_weight_change_365", synced_late) == [pytest.approx(3.0)]


# ---------------------------------------------------------------- home BP: device sessions only

def test_home_presence_count_and_days():
    v = sessions([1, 2, 40], 130, 80) + home(at((T - 2 * DAYS).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d") + " 08:00:09"),
                                             132, 82, uploaded_minutes=0)
    assert feature("home_has_data_90", v) == [1] and feature("home_has_data_90") == [0]
    assert feature("home_has_data_90", sessions([120], 130, 80)) == [0]                   # outside 90 days
    assert feature("home_sessions_n_30", v) == [2]          # two readings 9 seconds apart are one session
    assert feature("home_days_measured_30", v) == [2]
    assert feature("home_sessions_n_30", sessions([1, 3], 130, 80, mode="manual")) == [0]
    assert feature("home_has_data_90", sessions([1], 130, 80, mode="manual")) == [0]


def test_a_session_never_spans_t():
    """A reading 30 seconds before T and one 30 seconds after are one sitting, but only the first is visible."""
    v = home(T - 30 * SECOND, 130, 80, uploaded_minutes=0) + home(T + 30 * SECOND, 170, 100, uploaded_minutes=0)
    v += sessions([2, 3], 130, 80)
    assert feature("home_sbp_mean_30", v) == [130]
    assert feature("home_sessions_n_30", v) == [3]        # built after filtering, the sitting at T keeps its visible half


def test_a_session_straddling_the_window_start_is_built_from_its_readings_inside():
    """Sessions are built after the window cut, as the labels' sessions are (labels design 4.3; outside review 4).
    Readings 10 seconds before the 30-day window and 60 and 130 seconds into it: over all history they are two
    sessions (the first two, then the third more than 2 minutes after the first); inside the window the two
    visible readings start one session of their own."""
    start = T - 30 * DAYS
    v = (home(start - 10 * SECOND, 160, 90, uploaded_minutes=0) + home(start + 60 * SECOND, 120, 80, uploaded_minutes=0)
         + home(start + 130 * SECOND, 130, 80, uploaded_minutes=0))
    assert feature("home_sessions_n_30", v) == [1]        # one session either way; only the mean below tells the two orders apart
    # with two more sessions of 120 the 3-session mean pins the order: the straddling session's value is
    # (120 + 130) / 2 = 125 here, where sessions built over all history and then cut by their start would give 130
    v += sessions([5, 6], 120, 80)
    assert feature("home_sbp_mean_30", v) == [pytest.approx((125 + 120 + 120) / 3)]


def test_home_days_are_indian_calendar_days():
    """02:00 and 22:00 Indian time on one day are one Indian day, though 02:00 falls on the previous UTC day."""
    day = (T - 3 * DAYS).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d")
    v = home(f"{day} 02:00", 130, 80, uploaded_minutes=0) + home(f"{day} 22:00", 130, 80, uploaded_minutes=0)
    assert feature("home_days_measured_30", v) == [1]
    # a session from 23:59:30 to 00:00:40 belongs to the day it began; with a morning session on the next
    # day that makes two days
    nxt = (T - 2 * DAYS).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d")
    late = (home(f"{day} 23:59:30", 130, 80, uploaded_minutes=0) + home(f"{nxt} 00:00:40", 130, 80, uploaded_minutes=0)
            + home(f"{nxt} 08:00", 130, 80, uploaded_minutes=0))
    assert feature("home_sessions_n_30", late) == [2] and feature("home_days_measured_30", late) == [2]


def test_home_means_sd_and_share_need_three_sessions():
    v = sessions([1], 120, 78) + sessions([2], 130, 84) + sessions([3], 140, 90)
    assert feature("home_sbp_mean_30", v) == [130] and feature("home_dbp_mean_30", v) == [84]
    assert feature("home_sbp_sd_30", v) == [pytest.approx(10.0)]
    assert feature("home_share_high_30", v) == [pytest.approx(1 / 3)]
    for name in ("home_sbp_mean_30", "home_dbp_mean_30", "home_sbp_sd_30", "home_share_high_30"):
        assert same(feature(name, v[:4]), [NAN]), name                                       # two sessions
    # the 30-day window is closed: a session exactly 30 days before T is in, one a second earlier is out
    edge, outside = home(T - 30 * DAYS, 140, 90, uploaded_minutes=0), home(T - 30 * DAYS - SECOND, 200, 120, uploaded_minutes=0)
    for name, value in (("home_sbp_mean_30", 130), ("home_dbp_mean_30", 84), ("home_sbp_sd_30", 10.0), ("home_share_high_30", 1 / 3)):
        assert feature(name, v[:4] + edge) == [pytest.approx(value)], name
        assert same(feature(name, v[:4] + outside), [NAN]), name
        assert feature(name, v + outside) == [pytest.approx(value)], name


@pytest.mark.parametrize("sbp, dbp, high", [(134, 84, 0.0), (135, 70, 1.0), (120, 85, 1.0)])
def test_home_high_threshold_is_135_or_85(sbp, dbp, high):
    assert feature("home_share_high_30", sessions([1, 2, 3], sbp, dbp)) == [high]


def test_a_session_mean_is_the_mean_of_its_readings():
    day = (T - DAYS).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d")
    v = home(f"{day} 08:00:00", 120, 80, uploaded_minutes=0) + home(f"{day} 08:01:00", 140, 80, uploaded_minutes=0)
    v += sessions([2, 3], 100, 80)
    assert feature("home_sbp_mean_30", v) == [pytest.approx((130 + 100 + 100) / 3)]


def test_morning_minus_evening_by_the_first_readings_indian_hour():
    v = (sessions([1, 2], 140, 85, hour="07:00") + sessions([3, 4], 130, 85, hour="19:00")
         + sessions([5], 200, 100, hour="13:00"))                                           # afternoon: neither
    assert feature("home_morning_evening_sbp_90", v) == [10.0]
    assert feature("home_morning_evening_sbp_90", v + sessions([91, 92], 250, 85, hour="07:00")) == [10.0]   # outside 90 days
    assert feature("home_morning_evening_sbp_90", v[:4] + sessions([3, 4], 130, 85, hour="23:30")) == [10.0]  # 23:30 is evening
    assert same(feature("home_morning_evening_sbp_90", v[:6]), [NAN])                       # one evening session
    edge = sessions([1, 2], 140, 85, hour="10:59:30") + sessions([3, 4], 130, 85, hour="17:00")
    edge += home((T - 1 * DAYS).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d") + " 11:00:20", 140, 85, uploaded_minutes=0)
    assert feature("home_morning_evening_sbp_90", edge) == [10.0]                           # 10:59:30 to 11:00:20 is morning
    assert same(feature("home_morning_evening_sbp_90", sessions([1, 2], 140, 85, hour="03:59") + sessions([3, 4], 130, 85, hour="23:59")),
                [NAN])


def test_days_since_the_last_session():
    assert feature("home_days_since_last", sessions([4, 100], 130, 80, hour="10:00")) == [pytest.approx(4.0)]
    assert same(feature("home_days_since_last"), [NAN])
    assert feature("home_days_since_last", sessions([100], 130, 80, hour="10:00")) == [pytest.approx(100.0)]   # no window
    # a 90-second session ending 4 days before T: counted from its last reading
    sitting = home(T - 4 * DAYS - 90 * SECOND, 130, 80, uploaded_minutes=0) + home(T - 4 * DAYS, 130, 80, uploaded_minutes=0)
    assert feature("home_days_since_last", sitting) == [pytest.approx(4.0, abs=1e-9)]


def test_manual_share_counts_readings_and_is_missing_without_any():
    v = sessions([1, 2, 3], 130, 80) + sessions([4], 130, 80, mode="manual") + sessions([100], 130, 80, mode="manual")
    assert feature("home_manual_share_90", v) == [0.25]
    # a null entry_mode (the source did not say) counts as a device reading (D8 leaves out only manual)
    unsaid = sessions([1, 2], 130, 80) + sessions([3], 130, 80, mode=None) + sessions([4], 130, 80, mode="manual")
    assert feature("home_manual_share_90", unsaid) == [0.25] and feature("home_sessions_n_30", unsaid) == [3]
    assert same(feature("home_manual_share_90", kiosk(T - DAYS, 130, 80)), [NAN])


# ---------------------------------------------------------------- several members together

def test_many_pairs_give_each_pair_its_own_values():
    """Members with and without vitals, one with two index times, in an order where positions and members
    differ: every vitals feature of a pair equals its value when computed alone."""
    members = [member("M1"), member("M2", sex="F"), member("M3")]
    v = []
    for m, shift in (("M1", 0), ("M3", 7)):
        v += kiosk(T - (300 + shift) * DAYS, 125 + shift, 80, member_id=m) + kiosk(T - (60 + shift) * DAYS, 135, 86 + shift, member_id=m)
        v += kiosk(T - (20 + shift) * DAYS, 128 + shift, 84, member_id=m)
        v += measure("weight_kg", 70 + shift, T - (250 + shift) * DAYS, member_id=m) + measure("weight_kg", 72, T - (20 + shift) * DAYS, member_id=m)
        v += measure("height_cm", 165 + shift, T - 500 * DAYS, member_id=m) + measure("pulse", 70 + shift, T - 20 * DAYS, member_id=m)
        for d in range(1, 6):
            v += home(T - (d + shift) * DAYS - 2 * pd.Timedelta(hours=d), 128 + d + shift, 82, member_id=m, uploaded_minutes=0)
            v += home(T - (d + shift) * DAYS + 9 * pd.Timedelta(hours=1), 120 + d, 80, member_id=m, uploaded_minutes=0)
        v += home(T - (2 + shift) * DAYS, 125, 80, member_id=m, mode="manual", uploaded_minutes=0)
    t = tables(members=members, vitals=v)
    t["members"] = t["members"].drop(columns=["left_at"])
    order = [("M2", T), ("M1", T - 45 * DAYS), ("M3", T), ("M1", T)]

    def values(name, chosen):
        p = pairs_from(pd.DataFrame(chosen, columns=["member_id", "index_time"]))
        return CALCULATORS[name](t, p[["member_id", "as_of"]], CAT[name]).tolist()

    names = [n for n, e in CAT.items() if e["family"] in ("kiosk", "home_bp")]
    assert len(names) == 24
    for name in names:
        alone = [values(name, [one])[0] for one in order]
        assert same(values(name, order), alone), name
    # worked by hand: M2 has no vitals; M1 at T - 45 days sees its readings of 300 and 60 days before T
    assert same(values("kiosk_sbp_index", order), [NAN, 135, 135, 128])
    assert same(values("kiosk_visits_n", order), [0, 3, 5, 4])


# ---------------------------------------------------------------- the adapted export (integration)

@pytest.mark.parametrize("task", ["diabetes", "hypertension"])
def test_vitals_features_of_the_adapted_export(adapted, task):
    from akosmd_risk.labels.cohort import final_cohort
    from akosmd_risk.labels.diabetes import diabetes_labels
    from akosmd_risk.labels.hypertension import hypertension_labels
    labels = diabetes_labels if task == "diabetes" else hypertension_labels
    C = final_cohort(labels(adapted["tables"]).index_dates, task)
    cohort = C.loc[C["sampled"]]
    out = build_features(adapted["tables"], cohort, task)
    report = completeness(out).set_index("feature")
    vitals = [n for n, e in CAT.items() if e["family"] in ("kiosk", "home_bp") and task in e["tasks"]]
    assert set(vitals) <= set(report.index) and (report.loc[vitals, "share_missing"] < 1).all()
    if task == "hypertension":
        # With no gap the index reading is the cohort's own, and the cohort requires it below 140/90 (D16).
        index = out.set_index(["member_id", "index_time"])
        own = cohort.set_index(["member_id", "index_time"])
        assert (index["kiosk_sbp_index"] == own["sbp"].reindex(index.index)).all()
        assert (index["kiosk_dbp_index"] == own["dbp"].reindex(index.index)).all()
        assert report.loc["kiosk_sbp_index", "max"] < 140 and report.loc["kiosk_dbp_index", "max"] < 90


def test_visits_are_grouped_per_pair_not_per_member():
    """One member's two index times next to each other: each pair's visits are grouped on its own rows, so
    the first reading of the later pair cannot join the last visit of the earlier one (review, 22 Oct 2026)."""
    v = kiosk(T - 300 * DAYS, 125, 80) + kiosk(T - 60 * DAYS, 135, 86) + kiosk(T - 20 * DAYS, 128, 84)
    v += kiosk(T - 10 * DAYS, 140, 90) + kiosk(T - 5 * DAYS, 130, 85)
    times = (T - 45 * DAYS, T)
    assert feature("kiosk_visits_n", v, index_times=times) == [2, 5]
    assert same(feature("kiosk_sbp_slope_year", v, index_times=times),
                [NAN, feature("kiosk_sbp_slope_year", v)[0]])


def test_the_kiosk_visit_features_share_one_visit_rule():
    """kiosk_visits_n, kiosk_days_since_prev and kiosk_sbp_slope_year must agree on what a visit is."""
    minutes = {n: e["thresholds"]["visit_minutes"] for n, e in CAT.items() if "visit_minutes" in (e.get("thresholds") or {})}
    assert set(minutes) == {"kiosk_visits_n", "kiosk_days_since_prev", "kiosk_sbp_slope_year"}
    assert len(set(minutes.values())) == 1


def test_the_slope_and_the_visit_count_share_one_visit_rule():
    """A weight-only row (the adapter keeps the scale when it drops a garbled BP) at minute 0 anchors the visit,
    so a BP at minute 8 belongs to it and one at minute 13 starts a new visit, for the count and the slope alike
    (review, 22 Oct 2026). Worked with numpy polyfit through the visit means 120, 124, 160 and 130 at their first
    BP readings: 54.138 mmHg a year; grouping BP readings alone (160 and 130 as one visit) gave 50.946."""
    last = T - DAYS
    v = (kiosk(T - 180 * DAYS, 120, 80) + kiosk(T - 90 * DAYS, 124, 80) + measure("weight_kg", 70, last)
         + kiosk(last + 8 * MINUTE, 160, 95) + kiosk(last + 13 * MINUTE, 130, 84))
    assert feature("kiosk_visits_n", v) == [4]
    assert feature("kiosk_sbp_slope_year", v) == [pytest.approx(54.138, abs=1e-3)]
