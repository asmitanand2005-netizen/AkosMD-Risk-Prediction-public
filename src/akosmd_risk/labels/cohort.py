"""Step 4d: the final cohorts, their flow tables, and the reports of design sections 5 and 6.

From every candidate index date labelled in steps 4b and 4c, one index date per member per period is
kept (an Indian calendar year for diabetes, a half-year for hypertension), chosen by a fixed lottery
number (design section 2), so members with more visits do not dominate (guide 3.3 step 6). Every count
in a flow table or report comes from here. Reads only the canonical tables and the label tables.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from akosmd_risk.labels.hypertension import WINDOW_DAYS as HYPERTENSION_WINDOW_DAYS
from akosmd_risk.labels.lists import atc_in, diabetes_exclusion_rows, settings as load_settings

EPOCH = pd.Timestamp("2000-01-01", tz="UTC")
EVENTS_TARGET = 500        # development events per task (guide 3.2)


# ------------------------------------------------------------------ periods and the lottery

def period_of(index_time: pd.Series, task: str) -> pd.Series:
    """The Indian calendar year (diabetes) or half-year (hypertension) of each index time."""
    local = index_time.dt.tz_convert(load_settings()["timezone"])
    if task == "diabetes":
        return local.dt.year.astype(str)
    return local.dt.year.astype(str) + np.where(local.dt.month <= 6, " H1", " H2")


def lottery(member_id: pd.Series, index_time: pd.Series) -> np.ndarray:
    """A fixed number per index date: a hash of (member, index time in whole seconds since 2000, the
    cohort key in configs/labels.yaml). One member's draw never changes when others come or go."""
    seconds = ((index_time - EPOCH) // pd.Timedelta(seconds=1)).astype("int64")
    df = pd.DataFrame({"m": member_id.astype(object).to_numpy(), "t": seconds.to_numpy()})
    return pd.util.hash_pandas_object(df, index=False, hash_key=load_settings()["cohort_hash_key"]).to_numpy()


def one_per_period(X: pd.DataFrame, period: pd.Series, eligible: pd.Series) -> pd.Series:
    """True for the index date with the smallest lottery number per member and period, among the
    eligible ones (ties, never seen in practice, go to the earlier index time)."""
    e = X.loc[eligible, ["member_id", "index_time"]].assign(period=period[eligible])
    e["key"] = lottery(e["member_id"], e["index_time"])
    chosen = e.sort_values(["member_id", "period", "key", "index_time"]).drop_duplicates(["member_id", "period"])
    return pd.Series(X.index.isin(chosen.index), index=X.index)


def final_cohort(X: pd.DataFrame, task: str) -> pd.DataFrame:
    """The label table with the period and whether the lottery chose each labelled index date."""
    assert X.index.is_unique, "the lottery marks rows by index label"
    out = X.copy()
    out["period"] = period_of(out["index_time"], task)
    out["sampled"] = one_per_period(out, out["period"], out["status"] == "labelled")
    return out


# ------------------------------------------------------------------ the flow table (design section 5)

def flow_steps(task: str) -> list[tuple[str, str]]:
    """Every (status, reason) of a task, in the order the design applies them (sections 3, 4 and 5)."""
    included = [("not_included", "not enrolled at the index"), ("not_included", "under 21 at the index")]
    if task == "diabetes":
        from akosmd_risk.labels import diabetes as d
        return (included + [("excluded", r) for r in d.EXCLUSIONS.values()]
                + [("dropped", r) for r in (d.DROP_JOINING, d.DROP_LATE_ONSET, d.DROP_EXTRACT, d.DROP_LEFT, d.DROP_CUT_OFF)])
    from akosmd_risk.labels import hypertension as h
    return (included + [("not_at_risk", r) for r in (h.NOT_DIAGNOSED, h.NOT_TREATED, *h.AT_RISK.values())]
            + [("dropped", r) for r in (h.DROP_EXTRACT, h.DROP_LEFT)])


def flow_table(X: pd.DataFrame, task: str, members_with_records: int) -> pd.DataFrame:
    """CONSORT-style: every step in the design's order, the index dates it removes, and the index dates
    and members left (an index date is counted under the first reason that applies)."""
    steps = flow_steps(task)
    unknown = set(zip(X["status"], X["reason"])) - set(steps) - {("labelled", "")}
    assert not unknown, unknown
    rows = [("members with at least one record", None, None, members_with_records)]
    left = X
    rows.append(("candidate index dates", None, len(left), left["member_id"].nunique()))
    for status, reason in steps:
        gone = (left["status"] == status) & (left["reason"] == reason)
        left = left[~gone]
        rows.append((f"{status.replace('_', ' ')}: {reason}", int(gone.sum()), len(left), left["member_id"].nunique()))
    removed = int((~left["sampled"]).sum())
    left = left[left["sampled"]]
    rows.append(("not chosen by the one-per-period lottery", removed, len(left), left["member_id"].nunique()))
    for value in (1, 0):
        part = left[left["label"] == value]
        rows.append((f"final cohort, label {value}", None, len(part), part["member_id"].nunique()))
    if "flagged" in left:
        part = left[left["flagged"]]
        rows.append(("final cohort, label 1 flagged (D13)", None, len(part), part["member_id"].nunique()))
    return pd.DataFrame(rows, columns=["step", "removed", "index_dates_left", "members_left"])


# ------------------------------------------------------------------ events and the member count (guide 3.2)

def events_per_member(cohort: pd.DataFrame, member_ids: pd.Series) -> pd.Series:
    """Label 1 index dates in the final cohort per member (zero for members with none)."""
    pos = cohort[cohort["sampled"] & (cohort["label"] == 1)]
    return pos.groupby("member_id").size().reindex(member_ids.to_numpy(), fill_value=0)


def event_rate(events: pd.Series) -> dict:
    """Events per member with a 95% interval from the spread between members (members are independent;
    several events of one member are not), and the members needed for 500 development events."""
    n, mean = len(events), events.mean()
    half = 1.959964 * events.std(ddof=1) / np.sqrt(n)
    lo, hi = max(mean - half, 0.0), mean + half              # a count cannot be negative

    def need(rate):
        return int(np.ceil(EVENTS_TARGET / rate)) if rate > 0 else None

    return {"members": n, "events": int(events.sum()), "events_low": n * lo, "events_high": n * hi,
            "members_with_event": int((events > 0).sum()),
            # Positives of one member are correlated: members needed for 500 members with an event.
            "members_needed_for_members": (int(np.ceil(EVENTS_TARGET * n / int((events > 0).sum())))
                                           if (events > 0).any() else None),
            "members_needed": need(mean), "members_needed_low": need(hi), "members_needed_high": need(lo)}


# ------------------------------------------------------------------ censoring (design section 6)

def window_end(X: pd.DataFrame, task: str) -> pd.Series:
    days = load_settings()["diabetes"]["window_days"] if task == "diabetes" else HYPERTENSION_WINDOW_DAYS
    return X["index_time"] + pd.Timedelta(days=days)


def outcome_in_window(X: pd.DataFrame, task: str) -> pd.Series:
    """Whether the outcome happened in the window, whatever the follow-up (diabetes: the phenotype's
    onset; hypertension: the rule's completion)."""
    end = window_end(X, task)
    t = X["onset_time"] if task == "diabetes" else X["completed_time"]
    return ((t > X["index_time"]) & (t <= end)).fillna(False).astype(bool)


def follow_up_variants(X: pd.DataFrame, task: str, left_at: pd.Series) -> dict[str, pd.DataFrame]:
    """The label table under D20's three options, each re-sampled one per period:
    (a) as written; (b) also keep positives whose window runs past the extract;
    (c) full follow-up only: also drop leavers labelled 1."""
    end, extract = window_end(X, task), load_settings()["extract"]
    out = {"a: as written": X}
    b = X.copy()
    past_positive = (b["status"] == "dropped") & (b["reason"].str.startswith("window ends after")) & outcome_in_window(b, task)
    b.loc[past_positive, ["status", "reason"]] = ["labelled", ""]
    b.loc[past_positive, "label"] = 1
    out["b: keep positives past the extract"] = b
    c = X.copy()
    leaver_positive = (c["label"] == 1).fillna(False) & (left_at < end)
    c.loc[leaver_positive, ["status", "reason"]] = ["dropped", "left before the window ended"]
    c.loc[leaver_positive, "label"] = pd.NA
    out["c: full follow-up only"] = c
    assert not ((X["label"] == 1).fillna(False) & (end > extract)).any()     # D20: no positive runs past the extract
    return {k: final_cohort(v, task) for k, v in out.items()}


def latest_value(X: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """For each index date: the value of its member's row with the latest available_time at or before T."""
    j = X[["member_id", "index_time"]].reset_index().merge(rows[["member_id", "available_time", "value"]], on="member_id")
    j = j[j["available_time"] <= j["index_time"]].sort_values(["index", "available_time"]).drop_duplicates("index", keep="last")
    return j.set_index("index")["value"].reindex(X.index)


def describe_at_index(X: pd.DataFrame, tables: dict, task: str) -> pd.DataFrame:
    """Design 6 (iii): age, sex, family history, BMI and a prediabetic-range result at T (HbA1c 5.7% to
    6.4% or fasting glucose 100 to 125 mg/dL, the most recently released of each), from rows available at T."""
    m = tables["members"].set_index("member_id")
    v, labs = tables["vitals"], tables["lab_results"]
    d = load_settings()["diabetes"]
    weight = latest_value(X, v[(v["device_type"] == "kiosk") & (v["measure"] == "weight_kg")])
    height = latest_value(X, v[(v["device_type"] == "kiosk") & (v["measure"] == "height_cm")])
    hba1c = latest_value(X, labs[labs["loinc"] == d["hba1c_loinc"]])
    fpg = latest_value(X, labs[labs["loinc"] == d["fpg_loinc"]])
    fam = "fam_hx_diabetes" if task == "diabetes" else "fam_hx_hypertension"
    female = X["member_id"].map(m["sex"]).map({"F": True, "M": False}).astype("boolean")   # null: not recorded
    return pd.DataFrame({"age": X["age"], "female": female,
                         "glucose_tested": hba1c.notna() | fpg.notna(),
                         "family_history": X["member_id"].map(m[fam]), "bmi": weight / (height / 100) ** 2,
                         "prediabetic": ((hba1c >= 5.7) & (hba1c < d["hba1c_diabetic_pct"]))
                         | ((fpg >= 100) & (fpg < d["fpg_diabetic_mg_dl"]))}, index=X.index)


def cut_off_comparison(X: pd.DataFrame, left_at: pd.Series) -> pd.DataFrame:
    """Design 6 (iv), diabetes: the "unknown: confirmation cut off" drops per index year, beside what a
    uniform "window plus 90 days of follow-up" rule would have dropped instead among the index dates
    that reached the label step (labelled, or dropped as cut off)."""
    s = load_settings()
    end = window_end(X, "diabetes") + pd.Timedelta(days=s["diabetes"]["pair_max_gap_days"])
    reached = (X["status"] == "labelled") | (X["reason"] == "unknown, confirmation cut off")
    uniform = reached & ((end > s["extract"]) | (left_at < end))
    year = period_of(X["index_time"], "diabetes")
    return pd.DataFrame({"cut off (the rule)": (X["reason"] == "unknown, confirmation cut off").groupby(year).sum(),
                         "window plus 90 days (alternative)": uniform.groupby(year).sum()}).astype(int)


# ------------------------------------------------------------------ the metformin report (design 3.2)

def metformin_only(X: pd.DataFrame, tables: dict) -> pd.DataFrame:
    """Diabetes index dates excluded only by metformin: 3.2 item 2 is the only exclusion and every
    glucose-lowering or supply row available at T is metformin (A10BA). `consult_first` marks those
    whose member had a PCOS or raised-glucose consult (E28.2 or R73) visible at T with no diabetes code
    or text and no diabetic-range result visible at T (guide 8.6 asks for this to be documented)."""
    from akosmd_risk.labels.diabetes import EXCLUSIONS, lab_versions, visible_at
    from akosmd_risk.labels.lists import code_in, diagnosis_flags

    s = load_settings()
    others = [c for c in EXCLUSIONS if c != "excl_glucose_lowering"]
    only = (X["status"] == "excluded") & X["excl_glucose_lowering"] & ~X[others].any(axis=1)
    rx = tables["prescriptions"]
    not_metformin = diabetes_exclusion_rows(rx) & ~atc_in(rx["atc"], ["A10BA"])     # the item 2 lists, less metformin

    def any_by_t(rows, extra=None):
        j = X[["member_id", "index_time"]].reset_index().merge(rows, on="member_id")
        ok = j["available_time"] <= j["index_time"]
        if extra is not None:
            ok &= extra(j)
        return X.index.isin(j.loc[ok, "index"].unique())

    only &= ~any_by_t(rx.loc[not_metformin, ["member_id", "available_time"]])
    dx = diagnosis_flags(tables["diagnoses"])
    codes = s["diagnosis_codes"]
    pcos_or_raised = code_in(dx["icd10"], codes["pcos"]) | code_in(dx["icd10"], codes["prediabetes"])
    L = lab_versions(tables["lab_results"], s)
    diabetic = L.loc[L["diabetic"], ["member_id", "available_time", "next_available"]]
    consult_first = (any_by_t(dx.loc[pcos_or_raised, ["member_id", "available_time"]])
                     & ~any_by_t(dx.loc[dx["dm_any"], ["member_id", "available_time"]])
                     & ~any_by_t(diabetic, extra=lambda j: visible_at(j, j["index_time"])))
    return pd.DataFrame({"metformin_only": only, "consult_first": only & consult_first}, index=X.index)
