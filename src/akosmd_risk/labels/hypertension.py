"""Step 4c: loss of BP control within 182 days among treated hypertensive members whose BP is
controlled at the prediction time (docs/design/phase4_labels.md, section 4, signed off 14 Oct 2026).

Reads only the canonical tables. The at-risk checks at T use rows with available_time at or before T;
the label uses readings with event_time in (T, T + 182 days] visible by the extract date. Uncontrolled
BP comes and goes, so there is no member phenotype: each index date's label comes from its own window.

The one-per-half-year sampling and the flow table are step 4d; this module labels every candidate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from akosmd_risk.labels.bp import bp_readings, home_sessions, latest_synced
from akosmd_risk.labels.diabetes import age_years
from akosmd_risk.labels.lists import atc_in, code_in, diagnosis_flags, settings as load_settings

DAY = pd.Timedelta(days=1)
WINDOW_DAYS = 182          # "6 months" (design 4.3)
TREATED_DAYS = 180         # D7
CONTROL_DAYS = 90          # D16 variant B: the 90 days before T
KIOSK_GAP_DAYS = 7         # two high kiosk readings at least 7 days apart (guide 3.4)
HOME_WINDOW_DAYS = 14      # the home route's window
HOME_MIN_SESSIONS = 8      # D15
DIAGNOSIS_GAP_DAYS = 30    # two core-class dispensings at least 30 days apart (4.1 rule 1)

NOT_DIAGNOSED = "not diagnosed with hypertension at the index"
NOT_TREATED = "no BP dispensing in the 180 days before the index"
AT_RISK = {   # D16 variant B, in the order the flow table counts them
    "index_high": "index kiosk reading 140/90 or more",
    "mean_high": "90-day kiosk mean 140/90 or more",
    "rule_met_before": "the outcome rule completed in the 90 days before the index",
}
DROP_EXTRACT = "window ends after the extract"
DROP_LEFT = "left before the window ended, no outcome"


@dataclass
class HypertensionLabels:
    index_dates: pd.DataFrame


def _member_time(X: pd.DataFrame, per_member: pd.Series) -> pd.Series:
    """For each index date in X, its member's value from a per-member Series of times (NaT if none)."""
    return pd.Series(pd.to_datetime(per_member.reindex(X["member_id"].to_numpy()).to_numpy(), utc=True), index=X.index)


def bp_lines(prescriptions: pd.DataFrame) -> pd.DataFrame:
    """Pharmacy order lines (one dispensing each) with their hypertension drug roles (design 2.1)."""
    drugs = load_settings()["drugs"]
    rx = prescriptions[prescriptions["rx_source"] == "pharmacy_order"]
    rx = rx.assign(treatment=atc_in(rx["atc"], drugs["hypertension_treatment_atc"]),
                   core=atc_in(rx["atc"], drugs["hypertension_core_atc"]))
    # Every component row of a line shares its times (validate: a pharmacy order's available_time is its event_time).
    return (rx.groupby(["member_id", "rx_line_id"], as_index=False)
              .agg(event_time=("event_time", "min"), available_time=("available_time", "max"),
                   treatment=("treatment", "any"), core=("core", "any")))


def core_pair_visible_from(lines: pd.DataFrame) -> pd.Series:
    """Per member, when "two core-class dispensings at least 30 days apart" first became visible:
    the first core dispensing and the first one delivered at least 30 days after it, dated by the
    later available time. (For pharmacy orders available_time equals event_time, which validate()
    checks, so this first pair is also the first visible one.)"""
    core = lines[lines["core"]].sort_values(["member_id", "event_time"])
    first = core.groupby("member_id")[["event_time", "available_time"]].first()
    j = core.merge(first, on="member_id", suffixes=("", "_first"))
    j = j[j["event_time"] >= j["event_time_first"] + DIAGNOSIS_GAP_DAYS * DAY]
    second = j.groupby("member_id").first()
    return second[["available_time", "available_time_first"]].max(axis=1)


def diagnosed_from(X: pd.DataFrame, dx: pd.DataFrame, lines: pd.DataFrame) -> pd.Series:
    """4.1 rule 1 (broad set, D4): the earliest time an I10 to I13 code (entered or inferred), a
    hypertension text or two core-class dispensings 30 days apart became visible. I15 and the
    multi-use classes do not count (D4b, D4c)."""
    codes = load_settings()["diagnosis_codes"]["hypertension_include"]
    first_dx = dx.loc[code_in(dx["icd10"], codes) | dx["htn_known"].to_numpy()].groupby("member_id")["available_time"].min()
    return pd.concat([_member_time(X, first_dx), _member_time(X, core_pair_visible_from(lines))], axis=1).min(axis=1)


def treated(X: pd.DataFrame, lines: pd.DataFrame) -> np.ndarray:
    """D7: a dispensing with a C02, C03, C07, C08 or C09 component delivered in [T - 180 days, T] and
    available by T."""
    j = X[["member_id", "index_time"]].reset_index().merge(lines[lines["treatment"]], on="member_id")
    ok = ((j["event_time"] >= j["index_time"] - TREATED_DAYS * DAY) & (j["event_time"] <= j["index_time"])
          & (j["available_time"] <= j["index_time"]))
    return X.index.isin(j.loc[ok, "index"].unique())


def rule_completed(Q: pd.DataFrame, kiosk: pd.DataFrame, home: pd.DataFrame) -> pd.DataFrame:
    """Design 4.3 for each query row (index g, member_id, readings with event_time in [lo, hi] and
    available_time at or before cut): the completion time of the kiosk route (the second of two high
    kiosk readings at least 7 days apart) and of the home route (the session that brings a 14-day
    window to at least 8 sessions with mean systolic 135 or more or mean diastolic 85 or more).
    Sessions are built from each query's own readings, so no session spans the query's bounds."""
    def in_range(readings):
        j = Q.merge(readings, on="member_id")
        return j[(j["event_time"] >= j["lo"]) & (j["event_time"] <= j["hi"]) & (j["available_time"] <= j["cut"])]

    g = Q["g"].unique()

    def per_query(times: pd.Series) -> pd.Series:
        return pd.Series(pd.to_datetime(times.reindex(g).to_numpy(), utc=True), index=g)

    # Kiosk route: the first high reading pairs with the first high reading at least 7 days after it.
    k = in_range(kiosk[kiosk["high"]])
    k = k[k["event_time"] >= k.groupby("g")["event_time"].transform("min") + KIOSK_GAP_DAYS * DAY]
    kiosk_done = per_query(k.groupby("g")["event_time"].min())
    # Home route: sessions, then a rolling 14-day window (t - 14 days, t] over session times.
    s = home_sessions(in_range(home), group="g").sort_values(["g", "event_time"])
    home_done = per_query(pd.Series(dtype="datetime64[ns, UTC]"))
    if len(s):
        roll = s.groupby("g").rolling(f"{HOME_WINDOW_DAYS}D", on="event_time", closed="right")
        stats = pd.DataFrame({"n": roll["sbp"].count(), "sbp": roll["sbp"].mean(), "dbp": roll["dbp"].mean()})
        stats = stats.reset_index()                       # columns g and event_time (the session's time)
        done = stats[(stats["n"] >= HOME_MIN_SESSIONS) & ((stats["sbp"] >= 135) | (stats["dbp"] >= 85))]
        home_done = per_query(done.groupby("g")["event_time"].min())
    out = pd.DataFrame({"kiosk_completed": kiosk_done, "home_completed": home_done})
    out["completed"] = out.min(axis=1)
    return out


def hypertension_labels(tables: dict[str, pd.DataFrame], include_manual: bool = False, kiosk_only: bool = False,
                        at_risk: tuple[str, ...] = tuple(AT_RISK)) -> HypertensionLabels:
    """Every kiosk BP reading as a candidate index date (D9), its inclusion, at-risk status and label.
    The options exist for the step 4c report only: include_manual counts manual home entries,
    kiosk_only uses only the kiosk route, at_risk=("rule_met_before",) is the first draft's rule."""
    s = load_settings()
    extract = s["extract"]
    members = tables["members"].set_index("member_id")
    kiosk = bp_readings(tables["vitals"], "kiosk")
    home = bp_readings(tables["vitals"], "home_bp")
    if not include_manual:
        home = home[home["entry_mode"] != "manual"]          # D8: a null entry_mode counts as a device reading
    dx = diagnosis_flags(tables["diagnoses"])
    lines = bp_lines(tables["prescriptions"])

    # Candidates (4.2): every kiosk reading visible by the extract; T is its sync time. When a kiosk syncs
    # several readings of a member at once, the latest reading is the index reading (the tie rule shared
    # with the features, step 5a design F11), so (member, index time) is unique.
    X = latest_synced(kiosk[kiosk["available_time"] <= extract], ["member_id", "available_time"])
    X = X.sort_values(["member_id", "available_time"])
    X = X.rename(columns={"event_time": "reading_time"}).reset_index(drop=True)
    X["index_time"] = X["available_time"]
    T = X["index_time"]
    X["age"] = age_years(X["member_id"].map(members["birth_date"]), T, s["timezone"])
    enrolled = (X["member_id"].map(members["enrolled_at"]) <= T) & ~(X["member_id"].map(members["left_at"]) <= T)
    X["status"], X["reason"] = "labelled", ""
    X.loc[~enrolled, ["status", "reason"]] = ["not_included", "not enrolled at the index"]
    X.loc[enrolled & (X["age"] < s["min_age_years"]), ["status", "reason"]] = ["not_included", "under 21 at the index"]

    def at_risk_drop(mask, reason):
        mask = mask & (X["status"] == "labelled")
        X.loc[mask, ["status", "reason"]] = ["not_at_risk", reason]

    # 4.1 rules 1 and 2: diagnosed and treated at T.
    at_risk_drop(~(diagnosed_from(X, dx, lines) <= T), NOT_DIAGNOSED)
    at_risk_drop(~treated(X, lines), NOT_TREATED)
    # 4.1 rule 3 (D16 variant B): controlled at T.
    pool = X[X["status"] == "labelled"]
    Q = pd.DataFrame({"g": pool.index, "member_id": pool["member_id"], "lo": pool["index_time"] - CONTROL_DAYS * DAY,
                      "hi": pool["index_time"], "cut": pool["index_time"]})
    j = Q.merge(kiosk, on="member_id")
    j = j[(j["event_time"] >= j["lo"]) & (j["event_time"] <= j["hi"]) & (j["available_time"] <= j["cut"])]
    means = j.groupby("g")[["sbp", "dbp"]].mean().reindex(X.index)
    checks = {
        "index_high": X["high"],
        "mean_high": (means["sbp"] >= 140) | (means["dbp"] >= 90),
        "rule_met_before": X.index.isin(rule_completed(Q, kiosk, home).query("completed.notna()").index),
    }
    for name in at_risk:
        at_risk_drop(pd.Series(checks[name], index=X.index).fillna(False).astype(bool), AT_RISK[name])

    # 4.3: the label from readings in (T, T + 182 days] visible by the extract.
    pool = X[X["status"] == "labelled"]
    end = X["index_time"] + WINDOW_DAYS * DAY
    Q = pd.DataFrame({"g": pool.index, "member_id": pool["member_id"], "lo": pool["index_time"] + pd.Timedelta(1, "ns"),
                      "hi": end[pool.index], "cut": extract})
    done = rule_completed(Q, kiosk, home if not kiosk_only else home.iloc[0:0])
    X = X.join(done[["completed", "kiosk_completed", "home_completed"]].rename(columns=lambda c: f"{c}_time"))
    X["route"] = np.where(X["completed_time"].isna(), "",
                          np.where(X["kiosk_completed_time"] == X["completed_time"], "kiosk", "home"))
    left = X["member_id"].map(members["left_at"])
    leaver = left < end
    positive = X["completed_time"].notna() & (~leaver | (X["completed_time"] < left))

    def drop(mask, reason):
        mask = mask & (X["status"] == "labelled")
        X.loc[mask, ["status", "reason"]] = ["dropped", reason]

    # Follow-up rule (D20).
    drop(end > extract, DROP_EXTRACT)
    drop(leaver & ~positive, DROP_LEFT)
    alive = X["status"] == "labelled"
    X["label"] = pd.Series(np.where(positive, 1, 0), index=X.index, dtype="Int64").where(alive, pd.NA)
    # Described, never a feature: did the member have a home cuff reading visible at T? (4.4)
    first_home = bp_readings(tables["vitals"], "home_bp").groupby("member_id")["available_time"].min()
    X["cuff_before"] = (_member_time(X, first_home) <= T).to_numpy()
    return HypertensionLabels(index_dates=X)
