"""Step 4b: type 2 diabetes index dates, exclusions, the member phenotype and the labels
(docs/design/phase4_labels.md, sections 3, 5 and 6, as signed off on 14 Oct 2026).

Reads only the canonical tables. Two kinds of time matter (CLAUDE.md, two-timestamp rule):
- everything decided AT an index time T (inclusion, exclusions) uses rows with available_time <= T,
  and for lab results the latest version visible at T;
- the phenotype and the label use rows visible by the extract date, lab results at their final version.

The one-per-year sampling and the flow table are step 4d; this module labels every candidate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from akosmd_risk.labels.lists import (diabetes_exclusion_rows, diagnosis_flags, dispensing_lines,
                                      settings as load_settings)

DAY = pd.Timedelta(days=1)

# Exclusion items of design 3.2, in the order the flow table counts them.
EXCLUSIONS = {
    "excl_known_diabetes": "item 1: known diabetes (code or text)",
    "excl_glucose_lowering": "item 2: glucose-lowering drug or diabetes supply",
    "excl_phenotype_met": "item 3: the phenotype is already met",
    "excl_diabetic_result": "item 4: a diabetic-range result in the lookback",
    "excl_other_diabetes": "item 5: type 1, gestational or steroid-induced diabetes",
}
# Label-step drops of design 3.3 and 5, in the order they are applied.
DROP_JOINING = "known diabetic at joining, found later"
DROP_LATE_ONSET = "onset before the index, reported after it"
DROP_EXTRACT = "window ends after the extract"
DROP_LEFT = "left before the window ended, no outcome"
DROP_CUT_OFF = "unknown, confirmation cut off"


@dataclass
class DiabetesLabels:
    index_dates: pd.DataFrame     # one row per candidate index date, with its status and label
    phenotype: pd.DataFrame       # one row per member with an onset


# ------------------------------------------------------------------ lab versions

def lab_versions(lab_results: pd.DataFrame, s: dict) -> pd.DataFrame:
    """Lab rows with their sample's next version (Phase 3 design, labs rule 8). Rows sharing member,
    LOINC and event_time are versions of one sample; versions become available in release order.
    `next_available` is when the next version appeared (NaT for the last one)."""
    d = s["diabetes"]
    L = lab_results.sort_values(["member_id", "loinc", "event_time", "available_time"]).reset_index(drop=True)
    sample = ["member_id", "loinc", "event_time"]
    same_sample_next = (L[sample] == L[sample].shift(-1)).all(axis=1)
    L["next_available"] = L["available_time"].shift(-1).where(same_sample_next)
    L["hba1c"] = L["loinc"] == d["hba1c_loinc"]
    L["fpg"] = L["loinc"] == d["fpg_loinc"]
    L["diabetic"] = ((L["hba1c"] & (L["value"] >= d["hba1c_diabetic_pct"]))
                     | (L["fpg"] & (L["value"] >= d["fpg_diabetic_mg_dl"])))
    L["final"] = (L["available_time"] <= s["extract"]) & ~(L["next_available"] <= s["extract"])
    return L


def visible_at(rows: pd.DataFrame, T: pd.Series) -> pd.Series:
    """For lab versions joined to index times: the version is the latest one visible at T."""
    return (rows["available_time"] <= T) & ~(rows["next_available"] <= T)


# ------------------------------------------------------------------ qualifying pairs (design 3.3)

def qualifying_pairs(events: pd.DataFrame, s: dict) -> pd.DataFrame:
    """Every qualifying pair of rules 1 to 4 within each group `g` (a member, or a member at one
    index time). `events` has columns g, time, kind and known (a known-case diagnosis text), where kind
    is hba1c_high, hba1c_normal, fpg_high, rule3_dx or dispensing (with columns a10 and rule4).
    Returns g, first_time, confirm_time, rule and known (either event is a known-case text)."""
    d = s["diabetes"]
    max_gap, min_gap1, min_gap4 = d["pair_max_gap_days"] * DAY, d["rule1_min_gap_days"] * DAY, d["rule4_min_gap_days"] * DAY
    cols = ["g", "time", "known"]

    def of(kind):
        return events.loc[events["kind"] == kind, cols]

    high_hba1c, normal_hba1c, high_fpg = of("hba1c_high"), of("hba1c_normal"), of("fpg_high")
    dispensing = events[events["kind"] == "dispensing"]
    parts = []

    def pair(a, b, rule, keep):
        p = a.merge(b, on="g", suffixes=("_a", "_b"))
        p = p[keep(p["time_b"] - p["time_a"])]
        return p.assign(rule=rule)

    # Rule 1: two HbA1c of 6.5% or more, 14 to 90 days apart, no HbA1c below 6.5% strictly between.
    p = pair(high_hba1c, high_hba1c, 1, lambda gap: (gap >= min_gap1) & (gap <= max_gap)).reset_index(drop=True)
    if len(p) and len(normal_hba1c):
        b = p[["g", "time_a", "time_b"]].reset_index().merge(normal_hba1c[["g", "time"]], on="g")
        broken = b.loc[(b["time"] > b["time_a"]) & (b["time"] < b["time_b"]), "index"].unique()
        p = p.drop(index=broken)
    parts.append(p)
    # Rule 2: an HbA1c of 6.5% or more and a fasting glucose of 126 or more within 90 days, either order.
    parts.append(pair(high_hba1c, high_fpg, 2, lambda gap: gap.abs() <= max_gap))
    # Rule 3: a type 2 diagnosis and, within 90 days before or after, a qualifying lab result or an A10 dispensing.
    confirm = pd.concat([high_hba1c, high_fpg, dispensing.loc[dispensing["a10"], cols]])
    parts.append(pair(of("rule3_dx"), confirm, 3, lambda gap: gap.abs() <= max_gap))
    # Rule 4: two dispensings of the rule-4 classes (D6), the second 30 to 90 days after the first.
    rule4 = dispensing.loc[dispensing["rule4"], cols]
    parts.append(pair(rule4, rule4, 4, lambda gap: (gap >= min_gap4) & (gap <= max_gap)))

    p = pd.concat(parts, ignore_index=True)
    return pd.DataFrame({"g": p["g"], "first_time": p[["time_a", "time_b"]].min(axis=1),
                         "confirm_time": p[["time_a", "time_b"]].max(axis=1), "rule": p["rule"],
                         "known": p["known_a"] | p["known_b"]})


def earliest_onset(pairs: pd.DataFrame) -> pd.DataFrame:
    """First-event dating (D11): per group, the earliest first event; among pairs starting then,
    the earliest confirmation; then the lowest rule. If all of that ties, a pair with a known-case text
    is preferred, so a possible D13 case is flagged rather than hidden (DECISIONS.md, 15 Oct 2026)."""
    order = pairs.sort_values(["g", "first_time", "confirm_time", "rule", "known"], ascending=[True] * 4 + [False])
    return order.drop_duplicates("g").rename(columns={"first_time": "onset_time", "confirm_time": "confirmed_time"})


def _events(labs: pd.DataFrame, dx: pd.DataFrame, lines: pd.DataFrame, g: str = "member_id") -> pd.DataFrame:
    """The event table qualifying_pairs reads, from lab versions, diagnoses and dispensing lines."""
    hba1c, fpg = labs[labs["hba1c"]], labs[labs["fpg"] & labs["diabetic"]]
    parts = [
        pd.DataFrame({"g": hba1c[g], "time": hba1c["event_time"],
                      "kind": np.where(hba1c["diabetic"], "hba1c_high", "hba1c_normal")}),
        pd.DataFrame({"g": fpg[g], "time": fpg["event_time"], "kind": "fpg_high"}),
        pd.DataFrame({"g": dx[g], "time": dx["event_time"], "kind": "rule3_dx", "known": dx["dm_known_text"]}),
        pd.DataFrame({"g": lines[g], "time": lines["event_time"], "kind": "dispensing",
                      "a10": lines["a10"], "rule4": lines["rule4"]}),
    ]
    ev = pd.concat(parts, ignore_index=True)
    return ev.assign(known=ev["known"].fillna(False).astype(bool), a10=ev["a10"].fillna(False).astype(bool),
                     rule4=ev["rule4"].fillna(False).astype(bool))


# ------------------------------------------------------------------ the steps

def checkups(L: pd.DataFrame, s: dict) -> pd.DataFrame:
    """D1: lab sampling days (member, Indian calendar day of collection; rows visible by the extract)
    with at least 3 distinct tests, at least one glucose test and at least one other. The index time
    is the latest available_time of that day's rows, every version included (3.1)."""
    d = s["diabetes"]
    V = L[L["available_time"] <= s["extract"]]
    V = V.assign(day=V["event_time"].dt.tz_convert(s["timezone"]).dt.normalize(), glucose=V["loinc"].isin(d["glucose_loinc"]))
    days = (V.assign(other=~V["glucose"]).groupby(["member_id", "day"], as_index=False)
             .agg(n_tests=("loinc", "nunique"), has_glucose=("glucose", "any"), has_other=("other", "any"),
                  collected_at=("event_time", "min"), index_time=("available_time", "max")))
    ok = (days["n_tests"] >= d["checkup_min_tests"]) & days["has_glucose"] & days["has_other"]
    return days[ok].drop(columns=["has_glucose", "has_other"]).sort_values(["member_id", "collected_at"]).reset_index(drop=True)


def age_years(birth: pd.Series, at: pd.Series, tz: str) -> pd.Series:
    """Age in whole years on the Indian calendar day of `at` (the birthday counts)."""
    b = birth.dt.tz_convert("UTC")
    a = at.dt.tz_convert(tz)
    before_birthday = (a.dt.month < b.dt.month) | ((a.dt.month == b.dt.month) & (a.dt.day < b.dt.day))
    return a.dt.year - b.dt.year - before_birthday.astype(int)


def _first_time(X: pd.DataFrame, rows: pd.DataFrame, mask, col: str = "available_time") -> pd.Series:
    """For each index date in X, the earliest `col` among its member's rows where mask holds (NaT if none)."""
    first = rows.loc[mask].groupby("member_id")[col].min()
    return pd.Series(pd.to_datetime(first.reindex(X["member_id"].to_numpy()).to_numpy(), utc=True), index=X.index)


def _any_joined(X: pd.DataFrame, rows: pd.DataFrame, keep, cols=("member_id", "index_time")) -> np.ndarray:
    """For each index date in X: does any of its member's rows satisfy keep(joined frame)?"""
    j = X[list(cols)].reset_index().merge(rows, on="member_id")
    return X.index.isin(j.loc[keep(j), "index"].unique())


def exclusions(X: pd.DataFrame, L: pd.DataFrame, dx: pd.DataFrame, rx: pd.DataFrame, lines: pd.DataFrame,
               s: dict) -> pd.DataFrame:
    """Design 3.2, items 1 to 5, each computed from rows with available_time at or before T."""
    d = s["diabetes"]
    T = X["index_time"]
    first_dx = _first_time(X, dx, dx["dm_exclude"])
    first_rx = _first_time(X, rx, diabetes_exclusion_rows(rx))
    first_type1 = _first_time(X, dx, dx["dm_type1"])
    out = pd.DataFrame(index=X.index)
    out["excl_known_diabetes"] = first_dx.le(T).to_numpy()
    out["excl_glucose_lowering"] = first_rx.le(T).to_numpy()
    # Item 3: a whole qualifying pair among rows available at T (lab results at their version visible at T).
    out["excl_phenotype_met"] = phenotype_met_at(X, L, dx, lines, s)
    # Item 4: a diabetic-range result collected in [T - L, T], at its version visible at T.
    lookback = d["diabetic_lookback_days"] * DAY
    diabetic = L.loc[L["diabetic"], ["member_id", "event_time", "available_time", "next_available"]]
    out["excl_diabetic_result"] = _any_joined(
        X, diabetic, lambda j: visible_at(j, j["index_time"]) & (j["event_time"] >= j["index_time"] - lookback))
    # Item 5: type 1 at any time; gestational or steroid-induced collected in the last 365 days.
    recent = d["other_diabetes_recent_days"] * DAY
    other = dx.loc[dx["dm_recent_other"], ["member_id", "event_time", "available_time"]]
    out["excl_other_diabetes"] = first_type1.le(T).to_numpy() | _any_joined(
        X, other, lambda j: (j["available_time"] <= j["index_time"]) & (j["event_time"] >= j["index_time"] - recent))
    return out


def phenotype_met_at(X: pd.DataFrame, L: pd.DataFrame, dx: pd.DataFrame, lines: pd.DataFrame, s: dict) -> np.ndarray:
    """3.2 item 3, for each index date: does a qualifying pair exist among rows available at T?
    Only members with some diabetic-range result, rule-3 code or A10 dispensing can have one."""
    possible = (set(L.loc[L["diabetic"], "member_id"]) | set(dx.loc[dx["dm_rule3"], "member_id"])
                | set(lines.loc[lines["a10"], "member_id"]))
    Q = X.loc[X["member_id"].isin(possible), ["member_id", "index_time"]].reset_index().rename(columns={"index": "g"})
    hit = np.zeros(len(X), dtype=bool)
    if Q.empty:
        return hit
    labs = Q.merge(L[L["hba1c"] | L["fpg"]], on="member_id")
    labs = labs[visible_at(labs, labs["index_time"])]
    d3 = Q.merge(dx[dx["dm_rule3"]], on="member_id")
    d3 = d3[d3["available_time"] <= d3["index_time"]]
    ln = Q.merge(lines, on="member_id")
    ln = ln[ln["available_time"] <= ln["index_time"]]
    pairs = qualifying_pairs(_events(labs, d3, ln, g="g"), s)
    return X.index.isin(pairs["g"].unique())


def member_phenotype(members: pd.DataFrame, L: pd.DataFrame, dx: pd.DataFrame, lines: pd.DataFrame,
                     s: dict) -> pd.DataFrame:
    """One row per member with an onset (design 3.3), from rows visible by the extract date: final lab
    versions, rule-3 codes, dispensings by delivery. Members whose first diabetes code or text is a
    known-case mention within 182 days of observable joining have onset dated at that start (D13),
    unless one of their own qualifying pairs was confirmed before the mention: then the note may only
    restate the programme's own diagnosis (decided 15 Oct 2026)."""
    extract = s["extract"]
    visible_dx = dx[dx["available_time"] <= extract]
    pairs = qualifying_pairs(_events(L[L["final"]], visible_dx[visible_dx["dm_rule3"]],
                                     lines[lines["available_time"] <= extract]), s)
    ph = earliest_onset(pairs).rename(columns={"g": "member_id"})
    ph["onset_at_joining"] = False
    # D13: onset dated at joining
    obs_start = members.set_index("member_id")["enrolled_at"].clip(lower=s["start"])
    # Rows of one consult share an event_time; a known-case text among them wins the tie, so the result does
    # not depend on the order rows arrive in (decided 16 Oct 2026).
    any_dm = visible_dx[visible_dx["dm_any"]]
    first = (any_dm.assign(mention_only=~any_dm["dm_known_text"])
             .sort_values(["member_id", "event_time", "mention_only", "available_time"]).drop_duplicates("member_id"))
    soon = first["event_time"] <= first["member_id"].map(obs_start) + s["diabetes"]["known_at_join_days"] * DAY
    confirmed_first = pairs.groupby("g")["confirm_time"].min()
    confirmed_at = pd.to_datetime(confirmed_first.reindex(first["member_id"].to_numpy()).to_numpy(), utc=True)
    confirmed_before = pd.Series(confirmed_at, index=first.index) < first["event_time"]
    joined = first[first["dm_known_text"] & soon & ~confirmed_before]
    at_join = pd.DataFrame({"member_id": joined["member_id"], "onset_time": joined["member_id"].map(obs_start),
                            "confirmed_time": joined["event_time"], "rule": 0, "known": True, "onset_at_joining": True})
    ph = pd.concat([ph[~ph["member_id"].isin(joined["member_id"])], at_join], ignore_index=True)
    return ph.sort_values("member_id").reset_index(drop=True)[
        ["member_id", "onset_time", "confirmed_time", "rule", "known", "onset_at_joining"]]


def _starters(L: pd.DataFrame, dx: pd.DataFrame, lines: pd.DataFrame, s: dict) -> pd.DataFrame:
    """Events that could begin a pair (3.3 step 4), visible by the extract, each with the end of its
    confirmation period (every maximum gap is 90 days under D12)."""
    extract, gap = s["extract"], s["diabetes"]["pair_max_gap_days"] * DAY
    labs = L[L["final"] & L["diabetic"]]
    vdx = dx[(dx["available_time"] <= extract) & dx["dm_rule3"]]
    vrx = lines[(lines["available_time"] <= extract) & lines["a10"]]
    t = pd.concat([labs[["member_id", "event_time"]], vdx[["member_id", "event_time"]], vrx[["member_id", "event_time"]]])
    return t.assign(period_end=t["event_time"] + gap)


def label(X: pd.DataFrame, ph: pd.DataFrame, L: pd.DataFrame, dx: pd.DataFrame, lines: pd.DataFrame,
          members: pd.DataFrame, s: dict, window_days: int) -> pd.DataFrame:
    """Design 3.3, the label of each index date still at risk (`status` == "labelled" on entry)."""
    extract, T = s["extract"], X["index_time"]
    H = window_days * DAY
    end = T + H
    p = X[["member_id"]].merge(ph, on="member_id", how="left")
    p.index = X.index
    left = X["member_id"].map(members.set_index("member_id")["left_at"])
    out = X.copy()
    out["onset_time"], out["confirmed_time"] = p["onset_time"], p["confirmed_time"]
    out["rule"], out["onset_at_joining"] = p["rule"].astype("Int64"), p["onset_at_joining"].fillna(False).astype(bool)

    def drop(mask, reason):
        """Drop index dates still at risk where mask holds; the first drop that applies names the reason."""
        mask = mask & (out["status"] == "labelled")
        out.loc[mask, "status"], out.loc[mask, "reason"] = "dropped", reason

    # The drops (steps 1, 2 and 4) are applied first; the survivors are then labelled (steps 3 and 5).
    # Step 1: onset at or before T (found only after T).
    before = out["onset_time"] <= T
    drop(before & out["onset_at_joining"], DROP_JOINING)
    drop(before, DROP_LATE_ONSET)
    # Step 2: follow-up (D20). A leaver keeps label 1 only if the onset was confirmed before leaving.
    in_window = (out["onset_time"] > T) & (out["onset_time"] <= end)
    leaver = left < end
    positive = in_window & (~leaver | (out["confirmed_time"] < left))
    drop(end > extract, DROP_EXTRACT)
    drop(leaver & ~positive, DROP_LEFT)
    # Step 4: a starter in the window whose confirmation period runs past leaving or the extract.
    st = _starters(L, dx, lines, s)
    limit = left.fillna(extract).clip(upper=extract)
    cand = X.loc[(out["status"] == "labelled") & ~positive, ["member_id", "index_time"]].assign(end=end, limit=limit).reset_index()
    j = cand.merge(st, on="member_id")
    j = j[(j["event_time"] > j["index_time"]) & (j["event_time"] <= j["end"]) & (j["period_end"] > j["limit"])]
    drop(X.index.isin(j["index"].unique()), DROP_CUT_OFF)
    # Steps 3 and 5: label 1 or 0.
    alive = out["status"] == "labelled"
    out["label"] = pd.Series(np.where(positive, 1, 0), index=X.index, dtype="Int64").where(alive, pd.NA)
    out["flagged"] = (out["label"] == 1).fillna(False) & (p["rule"] == 3) & p["known"].fillna(False).astype(bool)
    # Guide 12.6 sensitivity analysis: was any glucose test collected in the window (post-index: never a feature)?
    tests = L[(L["hba1c"] | L["fpg"]) & (L["available_time"] <= extract)]
    out["glucose_tested_in_window"] = _any_joined(
        X.assign(end=end), tests[["member_id", "event_time"]],
        lambda j: (j["event_time"] > j["index_time"]) & (j["event_time"] <= j["end"]),
        cols=("member_id", "index_time", "end"))
    return out


def diabetes_labels(tables: dict[str, pd.DataFrame], window_days: int | None = None) -> DiabetesLabels:
    """Every candidate index date (D1), its inclusion, exclusions and label; and the member phenotype."""
    s = load_settings()
    window_days = window_days or s["diabetes"]["window_days"]
    members = tables["members"]
    L = lab_versions(tables["lab_results"], s)
    dx = diagnosis_flags(tables["diagnoses"])
    rx = tables["prescriptions"]
    lines = dispensing_lines(rx)

    X = checkups(L, s)
    m = members.set_index("member_id")
    T = X["index_time"]
    X["age"] = age_years(X["member_id"].map(m["birth_date"]), T, s["timezone"])
    enrolled = (X["member_id"].map(m["enrolled_at"]) <= T) & ~(X["member_id"].map(m["left_at"]) <= T)
    X["status"], X["reason"] = "labelled", ""
    X.loc[~enrolled, ["status", "reason"]] = ["not_included", "not enrolled at the index"]
    X.loc[enrolled & (X["age"] < s["min_age_years"]), ["status", "reason"]] = ["not_included", "under 21 at the index"]

    included = X["status"] == "labelled"
    ex = exclusions(X, L, dx, rx, lines, s)
    ex.loc[~included] = False                       # exclusions are recorded for included index dates only
    X = X.join(ex)
    first = ex[list(EXCLUSIONS)].idxmax(axis=1).where(ex.any(axis=1))
    X.loc[first.notna(), "status"] = "excluded"
    X.loc[first.notna(), "reason"] = first[first.notna()].map(EXCLUSIONS)

    ph = member_phenotype(members, L, dx, lines, s)
    X = label(X, ph, L, dx, lines, members, s, window_days)
    return DiabetesLabels(index_dates=X, phenotype=ph)
