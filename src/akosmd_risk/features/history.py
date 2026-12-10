"""Step 5f: demographics and diagnosis history (design sections 4 and 5).

Demographics come from the members table, which has no timestamps: sex and family history are taken as known
from joining (design rule 7; a question for AkosMD), and `left_at` is never read. Age and the observable days
are measured to the as-of time.

Diagnosis features read teleconsult diagnoses visible at the as-of time. Each entry's `concept` names what it
looks for: code lists of configs/labels.yaml (`diagnosis_codes`) and text groups of configs/label_texts.yaml,
the same lists and the same text reader as the labels (design section 8, shared helpers), so a code list or text
group means the same in a feature as in a label (which lists a feature combines is its own choice: `dx_diabetes`
combines every diabetes type, the user's decision of 22 Oct 2026).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from akosmd_risk.features import asof
from akosmd_risk.features.catalogue import calculator
from akosmd_risk.labels.diabetes import age_years
from akosmd_risk.labels.lists import code_in, settings, text_groups, text_rules

DAY = pd.Timedelta(days=1)


# ------------------------------------------------------------------ demographics

@calculator("demo_age")
def demo_age(tables, pairs, entry):
    """Whole years on the Indian calendar day of the as-of time (the birthday counts)."""
    birth = asof.member_values(pairs, tables["members"], "birth_date")
    return age_years(birth, pairs["as_of"], settings()["timezone"]).astype(int)


@calculator("demo_male")
def demo_male(tables, pairs, entry):
    """1 for M, 0 for F; missing when sex is not recorded (21 Oct 2026). Its missing indicator tells a model
    why `lab_egfr_last` is missing for these members (the user's decision of 21 Oct 2026)."""
    sex = asof.member_values(pairs, tables["members"], "sex")
    return sex.map({"M": 1.0, "F": 0.0}).astype(float)


@calculator("demo_fam_hx_diabetes")
@calculator("demo_fam_hx_hypertension")
def demo_fam_hx(tables, pairs, entry):
    """1 for a recorded family history, 0 for a recorded No; missing when not recorded (null is not No, F4).
    The members column is the entry's concept."""
    values = asof.member_values(pairs, tables["members"], entry["concept"])
    return values.map({True: 1.0, False: 0.0}).astype(float)


@calculator("demo_observable_days")
def demo_observable_days(tables, pairs, entry):
    """Days from the later of joining and the data start (configs/labels.yaml) to the as-of time: how much of
    the member's history the programme can see."""
    enrolled = asof.member_values(pairs, tables["members"], "enrolled_at")
    start = enrolled.where(enrolled > settings()["start"], settings()["start"])
    return (pairs["as_of"] - start) / DAY


# ------------------------------------------------------------------ diagnoses

@lru_cache(maxsize=None)
def _groups_of(text: str) -> frozenset:
    return frozenset(text_groups(text))


def _mentions(rows: pd.DataFrame, concept) -> pd.DataFrame:
    """Rows whose code is on one of the concept's code lists, or whose text is in one of its text groups."""
    names = [concept] if isinstance(concept, str) else list(concept)
    codes, groups = settings()["diagnosis_codes"], set(text_rules().groups)
    unknown = [n for n in names if n not in codes and n not in groups]
    if unknown:
        raise ValueError(f"not a code list or text group: {unknown}")
    hit = np.zeros(len(rows), dtype=bool)
    for n in (n for n in names if n in codes):
        hit |= code_in(rows["icd10"], codes[n])
    wanted = {n for n in names if n in groups}
    if wanted:
        found = rows["dx_text"].map(lambda t: bool(_groups_of(t) & wanted) if isinstance(t, str) else False)
        hit |= found.to_numpy(dtype=bool)
    return rows[hit]


def _flag(pairs, rows: pd.DataFrame) -> pd.Series:
    return (asof.count(pairs, rows) > 0).astype(int)


@calculator("dx_prediabetes")
@calculator("dx_hypertension")
@calculator("dx_pcos")
@calculator("dx_diabetes")
def dx_flag(tables, pairs, entry):
    """1 when a visible diagnosis in the window (all history when there is none) matches the concept, else 0."""
    rows = asof.visible_rows(pairs, tables["diagnoses"], entry.get("window_days"))
    return _flag(pairs, _mentions(rows, entry["concept"]))


@calculator("dx_gdm_history")
@calculator("dx_steroid_dm_history")
def dx_history(tables, pairs, entry):
    """1 when a visible mention of the concept happened more than `recent_days` before the as-of time, else 0:
    the exact complement of D14's exclusion with no gap, which takes mentions with event_time in [T - 365 days, T]."""
    rows = asof.visible_rows(pairs, tables["diagnoses"], None)
    rows = _mentions(rows, entry["concept"])
    old = rows[rows["event_time"] < rows["as_of"] - entry["thresholds"]["recent_days"] * DAY]
    return _flag(pairs, old)


@calculator("dx_consults_n")
def dx_consults_n(tables, pairs, entry):
    """Distinct teleconsult times in the window (a consult with two diagnoses is one consult)."""
    rows = asof.visible_rows(pairs, tables["diagnoses"], entry["window_days"])
    return asof.count(pairs, rows.drop_duplicates(["q", "event_time"]))
