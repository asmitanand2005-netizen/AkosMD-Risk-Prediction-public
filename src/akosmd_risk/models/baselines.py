"""Step 6b: rule baselines (design section 3; guide 14.1 step 0; decision G6).

A comparator a clinician would use without a model. Each rule turns features into a score per index date; the
models of 6c and 6d must beat it on the same folds.
- Diabetes: "prediabetic range at the index check-up" (HbA1c 5.7 to 6.4% or fasting glucose 100 to 125 mg/dL,
  the feature `lab_prediabetic_last`: the last glucose sampling day visible at T within 730 days, which for the
  diabetes cohort is usually the index check-up, since D1 puts T at its latest release), a 0 or 1 rule; and a partial Indian Diabetes Risk Score (age and family
  history; AkosMD records no waist or physical activity), a points score.
- Hypertension: "high-normal at the index reading" (index systolic 130 or more, or diastolic 85 or more).
A missing input scores as the rule's low side: a member with no reading is not flagged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def prediabetic(dev: pd.DataFrame, s: dict) -> pd.Series:
    """1 when the last glucose sampling day visible at T (within 730 days) was in the prediabetic range, else 0."""
    return dev["lab_prediabetic_last"].fillna(0).astype(int)


def partial_idrs(dev: pd.DataFrame, s: dict) -> pd.Series:
    """Age points by band plus family history points (a recorded yes); not recorded counts 0."""
    age = dev["demo_age"].to_numpy(dtype=float)
    bands = s["baselines"]["idrs_age_points"]
    points = np.select([age < b["below"] for b in bands], [b["points"] for b in bands], 0)
    fam = dev["demo_fam_hx_diabetes"].fillna(0).to_numpy(dtype=float) * s["baselines"]["idrs_family_history_points"]
    return pd.Series(points + fam, index=dev.index)


def high_normal(dev: pd.DataFrame, s: dict) -> pd.Series:
    """1 when the index kiosk reading is high-normal (systolic or diastolic at or above the configured cut)."""
    cut = s["baselines"]["hypertension_high_normal"]
    flag = (dev["kiosk_sbp_index"] >= cut["sbp"]) | (dev["kiosk_dbp_index"] >= cut["dbp"])
    return flag.astype(int)


BASELINES = {"diabetes": {"prediabetic range": prediabetic, "partial IDRS": partial_idrs},
             "hypertension": {"high-normal index reading": high_normal}}


def scores(label: pd.Series, score: pd.Series) -> dict:
    """AUROC and AUPRC of a score; for a 0 or 1 rule also sensitivity, specificity, PPV and the share flagged."""
    y, x = label.to_numpy(dtype=int), score.to_numpy(dtype=float)
    out = {"auroc": roc_auc_score(y, x), "auprc": average_precision_score(y, x), "event_rate": y.mean()}
    if set(np.unique(x)) <= {0.0, 1.0}:
        flagged = x == 1
        out |= {"sensitivity": flagged[y == 1].mean(), "specificity": (~flagged)[y == 0].mean(),
                "ppv": y[flagged].mean() if flagged.any() else np.nan, "flagged": flagged.mean()}
    return out


def by_fold(dev: pd.DataFrame, fold: pd.Series, score: pd.Series) -> pd.DataFrame:
    """The scores on each fold's rows (a rule is fitted on nothing, so each fold is simply scored)."""
    rows = [{"fold": k, **scores(dev.loc[fold == k, "label"], score[fold == k])} for k in sorted(fold.unique())]
    return pd.DataFrame(rows)
