"""Step 5c: the lab features (design sections 4 and 5).

Every calculator takes (tables, pairs, entry): the canonical tables (members without `left_at`), the pairs
(member_id and as-of time only) and its catalogue entry, which holds the LOINC code, window, minimum points
and span. Each returns one value per pair. Lab rows are always read through `asof.lab_samples`, so a
result is seen at its version visible at the as-of time and a sample counts once (design rule 3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from akosmd_risk.features import asof
from akosmd_risk.features.catalogue import calculator
from akosmd_risk.labels.diabetes import age_years
from akosmd_risk.labels.lists import settings

GLUCOSE_TESTS = ("hba1c", "fpg")


def _samples(tables, pairs, loinc, window_days):
    return asof.lab_samples(pairs, tables["lab_results"], loinc, window_days)


def _loincs():
    """The HbA1c and fasting glucose LOINC codes and their diabetic thresholds (configs/labels.yaml, D3)."""
    d = settings()["diabetes"]
    return {"hba1c": (d["hba1c_loinc"], d["hba1c_diabetic_pct"]), "fpg": (d["fpg_loinc"], d["fpg_diabetic_mg_dl"])}


def _glucose_samples(tables, pairs, window_days):
    """HbA1c and fasting glucose samples together, each tagged with its test name."""
    parts = [_samples(tables, pairs, loinc, window_days).assign(test_name=name)
             for name, (loinc, _) in _loincs().items()]
    return pd.concat(parts, ignore_index=True)


def _indian_day(times: pd.Series) -> pd.Series:
    """The Indian calendar day of each time (design rule 8), as a tz-naive midnight."""
    return times.dt.tz_convert(settings()["timezone"]).dt.tz_localize(None).dt.normalize()


# ------------------------------------------------------------------ one test, one aggregation

@calculator("lab_hba1c_last")
@calculator("lab_fpg_last")
@calculator("lab_chol_last")
def lab_last(tables, pairs, entry):
    """The value of the last sample collected (by event_time) in the window."""
    return asof.last(pairs, _samples(tables, pairs, entry["concept"], entry["window_days"]))


@calculator("lab_hba1c_max")
@calculator("lab_fpg_max")
def lab_max(tables, pairs, entry):
    return asof.largest(pairs, _samples(tables, pairs, entry["concept"], entry["window_days"]))


@calculator("lab_hba1c_slope_year")
@calculator("lab_fpg_slope_year")
def lab_slope(tables, pairs, entry):
    """Least-squares slope per year; missing below the minimum points or span (F5)."""
    rows = _samples(tables, pairs, entry["concept"], entry["window_days"])
    return asof.slope_per_year(pairs, rows, entry["min_points"], entry["min_span_days"])


@calculator("lab_fpg_sd")
def lab_sd(tables, pairs, entry):
    rows = _samples(tables, pairs, entry["concept"], entry["window_days"])
    return asof.spread(pairs, rows, entry["min_points"], entry["min_span_days"])


# ------------------------------------------------------------------ glucose tests together

def _before_index_day(rows: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """The index sampling day of each pair (the Indian calendar day of its latest visible glucose test) and the
    rows collected on earlier days. Shared by the two features that look back from that day."""
    rows = rows.assign(day=_indian_day(rows["event_time"]))
    index_day = rows.groupby("q")["day"].max()
    return index_day, rows[rows["day"] < rows["q"].map(index_day)]


@calculator("lab_glucose_tests_n")
def glucose_tests_n(tables, pairs, entry):
    """HbA1c and fasting glucose samples in the window collected before the index sampling day; 0 when there
    are none. A same-day HbA1c and FPG are two tests. The index check-up's own tests are left out (the user's
    decision C2, 22 Oct 2026): they mostly measure which package the lab ran, which varies by employer, not the
    member's earlier testing."""
    rows = _glucose_samples(tables, pairs, entry["window_days"])
    if rows.empty:
        return asof.count(pairs, rows)
    _, earlier = _before_index_day(rows)
    return asof.count(pairs, earlier)


@calculator("lab_prediabetic_last")
def prediabetic_last(tables, pairs, entry):
    """1 when, on the last Indian calendar day with a glucose test in the window, an HbA1c or a fasting glucose
    is in the prediabetic range (from the catalogue's lower bound up to, not including, the diabetic threshold
    of configs/labels.yaml); 0 when none is; missing when there is no glucose test."""
    rows = _glucose_samples(tables, pairs, entry["window_days"])
    if rows.empty:
        return pd.Series(np.nan, index=pairs.index)
    rows["day"] = _indian_day(rows["event_time"])
    rows = rows[rows["day"] == rows.groupby("q")["day"].transform("max")]
    in_range = pd.Series(False, index=rows.index)
    for name, (_, diabetic) in _loincs().items():
        low = entry["thresholds"][name]
        in_range |= (rows["test_name"] == name) & (rows["value"] >= low) & (rows["value"] < diabetic)
    flag = in_range.groupby(rows["q"]).any().astype(float)
    return flag.reindex(range(len(pairs))).set_axis(pairs.index)


@calculator("lab_diabetic_ever")
def diabetic_ever(tables, pairs, entry):
    """1 when any visible HbA1c or fasting glucose was ever in the diabetic range (D3's thresholds), else 0.
    In the diabetes cohort such a result is older than 455 days, since D3 excludes recent ones."""
    rows = _glucose_samples(tables, pairs, None)
    diabetic = pd.Series(False, index=rows.index)
    for name, (_, threshold) in _loincs().items():
        diabetic |= (rows["test_name"] == name) & (rows["value"] >= threshold)
    flag = diabetic.groupby(rows["q"]).any() if len(rows) else pd.Series(dtype=bool)
    return flag.reindex(range(len(pairs)), fill_value=False).astype(int).set_axis(pairs.index)


@calculator("lab_days_between_glucose_tests")
def days_between_glucose_tests(tables, pairs, entry):
    """Days from the last glucose test collected before the index sampling day to that day, both as Indian
    calendar days. The index sampling day is the day of the latest glucose test visible at the as-of time
    (for the diabetes cohort with no gap, the index check-up). Measured to that day, not to the as-of time,
    because the as-of time is the day's reporting time, which reflects the lab, not the member (design
    section 4). Missing when there is no earlier test."""
    rows = _glucose_samples(tables, pairs, entry.get("window_days"))
    if rows.empty:
        return pd.Series(np.nan, index=pairs.index)
    index_day, earlier = _before_index_day(rows)
    previous = earlier.groupby("q")["day"].max()
    days = (index_day - previous).dt.days
    return days.reindex(range(len(pairs))).astype(float).set_axis(pairs.index)


# ------------------------------------------------------------------ kidney function

def ckd_epi_2021(creatinine_mg_dl: pd.Series, age: pd.Series, female: pd.Series) -> pd.Series:
    """eGFR in mL/min/1.73 m2 by the CKD-EPI 2021 creatinine equation, without a race term (Inker et al.,
    NEJM 2021): 142 x min(Scr/k, 1)^a x max(Scr/k, 1)^-1.200 x 0.9938^age x 1.012 if female, where k is
    0.7 for women and 0.9 for men, and a is -0.241 for women and -0.302 for men."""
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    ratio = creatinine_mg_dl.to_numpy(dtype=float) / k
    egfr = (142 * np.minimum(ratio, 1) ** a * np.maximum(ratio, 1) ** -1.200
            * 0.9938 ** age.to_numpy(dtype=float) * np.where(female, 1.012, 1.0))
    return pd.Series(egfr, index=creatinine_mg_dl.index)


@calculator("lab_egfr_last")
def egfr_last(tables, pairs, entry):
    """eGFR from the last creatinine sample in the window, with the member's age on the Indian calendar day
    of that sample's collection and their sex. Missing for a member whose sex is not recorded: CKD-EPI
    has no formula without it, and guessing one would be wrong for about half of them."""
    rows = _samples(tables, pairs, entry["concept"], entry["window_days"])
    if rows.empty:
        return pd.Series(np.nan, index=pairs.index)
    latest = rows.sort_values(["q", "event_time", "available_time"]).drop_duplicates("q", keep="last")
    members = tables["members"].set_index("member_id")
    birth = latest["member_id"].map(members["birth_date"])
    age = age_years(birth, latest["event_time"], settings()["timezone"])
    sex = latest["member_id"].map(members["sex"])
    egfr = ckd_epi_2021(latest["value"], age, sex.eq("F")).where(sex.isin(["M", "F"]))
    egfr = egfr.set_axis(latest["q"].to_numpy())
    return egfr.reindex(range(len(pairs))).set_axis(pairs.index)
