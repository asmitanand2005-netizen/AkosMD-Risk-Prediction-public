"""Step 5d: the vitals features: kiosk BP, pulse and anthropometry, and home BP (design sections 4 and 5).

Every calculator takes (tables, pairs, entry) and returns one value per pair, as in `labs.py`. Kiosk and
home readings are never pooled (guide 5.4): kiosk BP comes from `asof.kiosk_readings`, home BP only from
device sessions built after the as-of filter (`asof.home_sessions_at`, design rule 4; F7). The
hypertension index reading uses the cohort's own tie rule, `latest_synced` (F11).
"""
from __future__ import annotations

import pandas as pd

from akosmd_risk.features import asof
from akosmd_risk.features.catalogue import calculator
from akosmd_risk.labels.bp import bp_readings, latest_synced, session_numbers
from akosmd_risk.labels.lists import settings

DAY = asof.DAY


def _per_pair(pairs, values: pd.Series) -> pd.Series:
    """Values keyed by pair position, as one value per pair in the pairs' order (missing where absent)."""
    return values.reindex(range(len(pairs))).set_axis(pairs.index)


def _indian(times: pd.Series) -> pd.Series:
    return times.dt.tz_convert(settings()["timezone"])


def _kiosk_bp(tables, pairs, window_days):
    return asof.visible_rows(pairs, asof.kiosk_readings(tables["vitals"]), window_days)


def _kiosk(tables, pairs, measure, window_days):
    return asof.visible_rows(pairs, asof.kiosk_measure(tables["vitals"], measure), window_days)


# ------------------------------------------------------------------ kiosk BP and pulse

@calculator("kiosk_sbp_last")
@calculator("kiosk_dbp_last")
def kiosk_bp_last(tables, pairs, entry):
    """The last kiosk BP reading by event_time (systolic and diastolic of one moment)."""
    return asof.last(pairs, _kiosk_bp(tables, pairs, entry["window_days"]), entry["concept"])


@calculator("kiosk_sbp_index")
@calculator("kiosk_dbp_index")
def kiosk_bp_index(tables, pairs, entry):
    """The last kiosk reading visible at the as-of time, by the cohort's tie rule: latest available_time,
    then latest event_time (F11). With no gap it is the hypertension index reading itself."""
    seen = _kiosk_bp(tables, pairs, None)
    return _per_pair(pairs, latest_synced(seen, "q").set_index("q")[entry["concept"]])


@calculator("kiosk_sbp_mean_90")
@calculator("kiosk_dbp_mean_90")
def kiosk_bp_mean(tables, pairs, entry):
    rows = _kiosk_bp(tables, pairs, entry["window_days"])
    return _per_pair(pairs, rows.groupby("q")[entry["concept"]].mean())


@calculator("kiosk_sbp_max_365")
def kiosk_bp_max(tables, pairs, entry):
    return asof.largest(pairs, _kiosk_bp(tables, pairs, entry["window_days"]), entry["concept"])


@calculator("kiosk_sbp_sd_365")
def kiosk_bp_sd(tables, pairs, entry):
    rows = _kiosk_bp(tables, pairs, entry["window_days"])
    return asof.spread(pairs, rows, entry["min_points"], entry.get("min_span_days", 0), entry["concept"])


@calculator("kiosk_sbp_slope_year")
def kiosk_bp_slope(tables, pairs, entry):
    """Least-squares slope per year through visit means, not single readings (the user's decision, 22 Oct 2026):
    a recheck minutes after a high reading is one visit, so it cannot swing the slope on its own. Each visit is
    timed at its first reading; the minimum points and span count visits. Visits are numbered on the kiosk rows of
    any measure, as for kiosk_visits_n, so a weight-only row can start the visit a BP reading belongs to."""
    rows = _kiosk_bp(tables, pairs, entry["window_days"]).merge(
        _visit_times(tables, pairs, entry["window_days"], entry["thresholds"]["visit_minutes"]), on=["q", "event_time"])
    visits = rows.groupby("visit").agg(q=("q", "first"), event_time=("event_time", "min"),
                                       value=(entry["concept"], "mean"))
    return asof.slope_per_year(pairs, visits, entry["min_points"], entry["min_span_days"])


@calculator("kiosk_pulse_last")
def kiosk_pulse_last(tables, pairs, entry):
    return asof.last(pairs, _kiosk(tables, pairs, entry["concept"], entry["window_days"]))


# ------------------------------------------------------------------ kiosk visits

def _visit_numbers(rows, minutes):
    """The rows (one pair's visible kiosk rows each, by `q`) sorted, with a `visit` number: a visit is the
    readings within `minutes` of its first reading, so a recheck minutes later is the same visit, as it is
    clinically (the user's decision, 22 Oct 2026). Grouped like home sessions (anchored at the first reading)."""
    rows = rows.sort_values(["q", "event_time"]).reset_index(drop=True)
    seconds = (rows["event_time"] - pd.Timestamp("2000-01-01", tz="UTC")) / pd.Timedelta(seconds=1)
    rows["visit"] = session_numbers(rows["q"].to_numpy(), seconds.to_numpy(), limit=minutes * 60)
    return rows


def _visit_times(tables, pairs, window_days, minutes):
    """The visit number of every kiosk moment visible in the window, from the kiosk rows of any measure (the
    measures of one reading share a moment): one row per (q, event_time, visit). The one visit definition that
    kiosk_visits_n, kiosk_days_since_prev and kiosk_sbp_slope_year share."""
    kiosk = tables["vitals"][tables["vitals"]["device_type"] == "kiosk"]
    times = _visit_numbers(asof.visible_rows(pairs, kiosk, window_days).drop_duplicates(["q", "event_time"]), minutes)
    return times[["q", "event_time", "visit"]]


def _visits(tables, pairs, window_days, minutes):
    """One row per kiosk visit, timed at its first reading."""
    times = _visit_times(tables, pairs, window_days, minutes)
    return times.groupby("visit").agg(q=("q", "first"), event_time=("event_time", "min")).reset_index(drop=True)


@calculator("kiosk_visits_n")
def kiosk_visits_n(tables, pairs, entry):
    """Kiosk visits in the window; 0 when there are none."""
    return asof.count(pairs, _visits(tables, pairs, entry["window_days"], entry["thresholds"]["visit_minutes"]))


@calculator("kiosk_days_since_prev")
def kiosk_days_since_prev(tables, pairs, entry):
    """Days from the previous kiosk visit (its first reading) to the index reading's event_time (the reading
    `kiosk_sbp_index` uses). The index reading's own visit is not a previous visit, so a recheck minutes before
    it does not count. Missing when there is no index reading or no earlier visit."""
    index = latest_synced(_kiosk_bp(tables, pairs, None), "q").set_index("q")["event_time"]
    if index.empty:                                    # no pair has an index reading
        return pd.Series(float("nan"), index=pairs.index)
    visits = _visits(tables, pairs, None, entry["thresholds"]["visit_minutes"])
    upto = visits[visits["event_time"] <= visits["q"].map(index)]
    own = upto.groupby("q")["event_time"].transform("max")            # the visit the index reading belongs to
    previous = upto[upto["event_time"] < own].groupby("q")["event_time"].max()
    return _per_pair(pairs, (index - previous) / DAY)


# ------------------------------------------------------------------ anthropometry

@calculator("kiosk_bmi_last")
def kiosk_bmi_last(tables, pairs, entry):
    """The last kiosk weight in the window over the squared median of all visible kiosk heights (in metres).
    The median steadies height, which is often blank and noisy (guide 13.5). Missing without either. It reads
    two measures, so its catalogue entry has no single `concept`; they are named here."""
    weight = asof.last(pairs, _kiosk(tables, pairs, "weight_kg", entry["window_days"]))
    heights = _kiosk(tables, pairs, "height_cm", None)
    height = _per_pair(pairs, heights.groupby("q")["value"].median())
    return weight / (height / 100) ** 2


@calculator("kiosk_weight_change_365")
def kiosk_weight_change(tables, pairs, entry):
    """Last kiosk weight minus the first in the window; missing unless they are at least the minimum span
    apart (F5)."""
    rows = _kiosk(tables, pairs, entry["concept"], entry["window_days"])
    rows = rows[rows["q"].isin(asof._enough(rows, entry["min_points"], entry["min_span_days"]))]
    ordered = rows.sort_values(["q", "event_time", "available_time"])
    first = ordered.drop_duplicates("q", keep="first").set_index("q")["value"]
    last = ordered.drop_duplicates("q", keep="last").set_index("q")["value"]
    return _per_pair(pairs, last - first)


# ------------------------------------------------------------------ home BP (device sessions only)

def _sessions(tables, pairs, window_days):
    return asof.home_sessions_at(pairs, tables["vitals"], window_days)


def _enough_sessions(sessions, entry):
    n = sessions.groupby("q").size()
    return n[n >= entry["min_points"]].index


@calculator("home_has_data_90")
def home_has_data(tables, pairs, entry):
    """1 when any device home session is visible in the window, else 0 (F8: no cuff is not normal BP)."""
    return (asof.count(pairs, _sessions(tables, pairs, entry["window_days"])) > 0).astype(int)


@calculator("home_sessions_n_30")
def home_sessions_n(tables, pairs, entry):
    return asof.count(pairs, _sessions(tables, pairs, entry["window_days"]))


@calculator("home_days_measured_30")
def home_days_measured(tables, pairs, entry):
    """Indian calendar days with a device session (a session's day is its first reading's day)."""
    s = _sessions(tables, pairs, entry["window_days"])
    days = s.assign(day=_indian(s["start_time"]).dt.date).drop_duplicates(["q", "day"])
    return asof.count(pairs, days)


@calculator("home_sbp_mean_30")
@calculator("home_dbp_mean_30")
def home_bp_mean(tables, pairs, entry):
    """Mean of the session means; missing below the minimum number of sessions."""
    s = _sessions(tables, pairs, entry["window_days"])
    s = s[s["q"].isin(_enough_sessions(s, entry))]
    return _per_pair(pairs, s.groupby("q")[entry["concept"]].mean())


@calculator("home_sbp_sd_30")
def home_bp_sd(tables, pairs, entry):
    s = _sessions(tables, pairs, entry["window_days"])
    return asof.spread(pairs, s, entry["min_points"], 0, entry["concept"])


@calculator("home_share_high_30")
def home_share_high(tables, pairs, entry):
    """Share of sessions at the home thresholds or above (systolic 135 or diastolic 85; guide 9.4)."""
    s = _sessions(tables, pairs, entry["window_days"])
    s = s[s["q"].isin(_enough_sessions(s, entry))]
    t = entry["thresholds"]
    high = (s["sbp"] >= t["sbp"]) | (s["dbp"] >= t["dbp"])
    return _per_pair(pairs, high.groupby(s["q"]).mean())


@calculator("home_morning_evening_sbp_90")
def home_morning_evening(tables, pairs, entry):
    """Mean morning minus mean evening session systolic. A session's part of the day is its first reading's
    Indian hour; morning and evening are the catalogue's hour ranges (inclusive). Missing unless there are at
    least the minimum number of morning and of evening sessions."""
    s = _sessions(tables, pairs, entry["window_days"])
    hour = _indian(s["start_time"]).dt.hour
    t = entry["thresholds"]
    means = []
    for part in ("morning", "evening"):
        first, last = t[part]
        rows = s[(hour >= first) & (hour <= last)]
        n = rows.groupby("q").size()
        means.append(rows.groupby("q")["sbp"].mean()[n >= entry["min_points"]])
    return _per_pair(pairs, means[0] - means[1])


@calculator("home_days_since_last")
def home_days_since_last(tables, pairs, entry):
    """Days from the last device session (its last reading) to the as-of time; missing when there is none."""
    return asof.days_since(pairs, _sessions(tables, pairs, None))


@calculator("home_manual_share_90")
def home_manual_share(tables, pairs, entry):
    """Share of home readings in the window that were typed in, not sent by the cuff (F7); missing when
    there are no home readings."""
    home = bp_readings(tables["vitals"], "home_bp")
    rows = asof.visible_rows(pairs, home, entry["window_days"])
    manual = (rows["entry_mode"] == "manual").astype(float)
    return _per_pair(pairs, manual.groupby(rows["q"]).mean())
