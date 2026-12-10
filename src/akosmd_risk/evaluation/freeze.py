"""Step 7b: the pieces of the freeze (design sections 3, 5 and 8; J2, J5, J11).

- Platt recalibration (guide 14.6): an unpenalised logistic regression of the label on the logit of the out-of-fold
  risk; its slope and intercept are then applied to the final model's risks. Fitted on development rows only.
- The development reference of the pass criteria (J7): the mean of the fold AUROCs.
- Fingerprints: SHA-256 hashes of files (the saved predictions, the settings, the cohort and feature files, read as
  bytes, so no label is looked at) and of the feature list, and the check step 7c runs before scoring: the saved
  model, loaded, must reproduce its saved development predictions to within a tolerance.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from akosmd_risk.evaluation import metrics
from akosmd_risk.evaluation.metrics import _logistic_fit, logit

TOLERANCE = 1e-9    # the largest difference allowed between a reloaded model's predictions and the saved ones


def platt_fit(y, p) -> dict:
    """The Platt slope and intercept for risks `p` against labels `y`; an error when the fit has no answer."""
    y = np.asarray(y, dtype=float)
    intercept, slope = _logistic_fit(y, logit(p), np.zeros(len(y)))
    if np.isnan(slope):
        raise ValueError("the Platt fit has no answer (separated or constant risks)")
    return {"slope": float(slope), "intercept": float(intercept)}


def platt_apply(p, coef: dict) -> np.ndarray:
    """Recalibrated risks: the logit moved by the fitted slope and intercept. The order of the risks is unchanged."""
    z = coef["slope"] * logit(p) + coef["intercept"]
    return 1 / (1 + np.exp(-z))


def fold_mean_auroc(y, p, fold) -> float:
    """The mean of the per-fold AUROCs of out-of-fold predictions: J7's development reference."""
    y, p, fold = np.asarray(y), np.asarray(p), np.asarray(fold)
    return float(np.mean([roc_auc_score(y[fold == k], p[fold == k]) for k in np.unique(fold)]))


def calibrate(y, oof, fold, operating_rule: dict, table_rules: dict) -> dict:
    """Everything the freeze learns from a model's out-of-fold predictions (design sections 5 to 7), in order:
    the Platt fit on the raw risks; the recalibrated risks; the operating threshold and the threshold table's
    thresholds chosen on the recalibrated risks (the risks the frozen model will give); the development reference
    (the fold-mean AUROC, the same before and after recalibration, since it keeps the order); and the slope, observed
    over expected and operating measures after recalibration (in sample, so the slope is 1 by construction)."""
    from akosmd_risk.evaluation.report import operating_threshold   # report imports nothing from here
    y = np.asarray(y, dtype=float)
    platt = platt_fit(y, oof)
    recal = platt_apply(oof, platt)
    t_op = operating_threshold(y, recal, operating_rule)
    row = metrics.threshold_row(y, recal, t_op)
    return {"platt": platt, "operating_threshold": float(t_op),
            "table_thresholds": {name: float(operating_threshold(y, recal, r)) for name, r in table_rules.items()},
            "fold_mean_auroc": fold_mean_auroc(y, oof, fold),
            "recalibrated_slope": metrics.calibration_slope(y, recal), "recalibrated_o_e": float(y.sum() / recal.sum()),
            "operating": {k: float(row[k]) for k in ("sensitivity", "specificity", "ppv", "flagged")}}


def table_rules(s: dict) -> dict:
    """The threshold table's rules from the evaluation settings, by name ("sensitivity 0.6", "top 5% flagged")."""
    t = s["table_thresholds"]
    rules = {f"sensitivity {v:g}": {"sensitivity": v} for v in t["sensitivity"]}
    rules |= {f"top {v:.0%} flagged": {"share_flagged": v} for v in t["share_flagged"]}
    return rules


def logit_spread_ratio(final_risk, oof) -> float:
    """How much more spread out the final model's risks are than the out-of-fold ones they were calibrated from
    (the standard deviation of the logits, final over out-of-fold; design section 5). Near 1 means a Platt fit on
    the out-of-fold predictions carries over to the final model."""
    return float(np.std(logit(final_risk)) / np.std(logit(oof)))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def feature_list_hash(cols: list[str]) -> str:
    """The hash of a model's feature columns, in order (the order the model was fitted with)."""
    return text_sha256("\n".join(cols))


def predictions_frame(dev: pd.DataFrame, risk) -> pd.DataFrame:
    """A model's predictions on the development rows, keyed by member and index time, as saved at the freeze."""
    return pd.DataFrame({"member_id": dev["member_id"].to_numpy(), "index_time": dev["index_time"].to_numpy(),
                         "risk": np.asarray(risk, dtype=float)})


def matches_saved(saved: pd.DataFrame, rescored: pd.DataFrame, tolerance: float = TOLERANCE) -> float:
    """Step 7c's check: the largest difference between the saved development predictions and a reloaded model's,
    on the same rows in the same order. Raises when the rows differ or the difference exceeds the tolerance."""
    if not (saved["member_id"].equals(rescored["member_id"]) and saved["index_time"].equals(rescored["index_time"])):
        raise ValueError("the rescored rows are not the saved rows")
    diff = float(np.max(np.abs(saved["risk"].to_numpy() - rescored["risk"].to_numpy())))
    if not diff <= tolerance:            # also stops on NaN, which every comparison answers False
        raise ValueError(f"the reloaded model differs from its saved predictions by {diff:g}")
    return diff
