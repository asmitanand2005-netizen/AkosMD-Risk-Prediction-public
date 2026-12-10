"""Measure the care layer against its targets (design section 7a).

Like body_metrics.py, targets that come from surveys are measured the way
the survey measured them. NFHS-5's "controlled among treated" used blood
pressure readings at one survey visit. So each treated hypertensive gets one
simulated survey visit in a random month while on treatment: their true
treated BP that month (from `Care.treated_bp`) plus the study's reading
noise (`measurement.study.bp_sd`, a mean of two cuff readings).

"Treated" means prescribed medicine, whether or not the member took it that
month. Surveys count treatment by self-report, and about half of Indian
patients who say they take their medicine are not adherent (Sandeep 2025),
so counting only months actually taken would be the wrong comparison. That
figure is reported too, for information, as is the share of treated months
that are truly uncontrolled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from akosmd_risk.synth.body import Body
from akosmd_risk.synth.care import Care
from akosmd_risk.synth.rng import stream

CARE_TARGETS = {
    "diagnosed_share_of_diabetes_at_join": (0.50, 0.80),   # NFHS-5 74.2% (likely high); LASI about half
    # NFHS-5 general population and IHCI facility average. A named near-miss above
    # (targets.ACCEPTED_NEAR_MISSES): the simulated treated group is milder.
    "controlled_among_treated_htn": (0.44, 0.56),
}


def care_metrics(cfg: dict, members: pd.DataFrame, body: Body, care: Care) -> dict:
    bp = cfg["body"]["blood_pressure"]
    bp_sd = cfg["measurement"]["study"]["bp_sd"]
    b, tr = body.members, care.truth
    out = {}
    dm_join = (b["glyc_state_at_join"] == "diabetes").to_numpy()
    out["diagnosed_share_of_diabetes_at_join"] = float(tr.loc[dm_join, "dm_known_at_join"].mean())

    tb = care.treated_bp
    if len(tb) == 0:
        out.update(controlled_among_treated_htn=float("nan"), treated_htn_members=0,
                   true_uncontrolled_share_of_treated_months=float("nan"))
        return out
    # One survey month per treated member, chosen at random among their treated months.
    rng = stream(cfg["seed"], "care", "metrics_survey")
    order = rng.random(len(tb))
    pick = tb.assign(_r=order).sort_values(["member_idx", "_r"]).groupby("member_idx").head(1)
    z = stream(cfg["seed"], "care", "metrics_survey_noise").standard_normal((len(pick), 2))
    sbp = pick["true_sbp"].to_numpy() + bp_sd * z[:, 0]
    dbp = pick["true_dbp"].to_numpy() + bp_sd * 0.6 * z[:, 1]
    out["controlled_among_treated_htn"] = float(np.mean((sbp < bp["onset_sbp"]) & (dbp < bp["onset_dbp"])))
    out["treated_htn_members"] = int(len(pick))
    taking = tb[tb["taking"]]
    pick_t = taking.assign(_r=order[tb["taking"].to_numpy()]).sort_values(["member_idx", "_r"]).groupby("member_idx").head(1)
    z_t = stream(cfg["seed"], "care", "metrics_survey_noise_taking").standard_normal((len(pick_t), 2))
    s_t = pick_t["true_sbp"].to_numpy() + bp_sd * z_t[:, 0]
    d_t = pick_t["true_dbp"].to_numpy() + bp_sd * 0.6 * z_t[:, 1]
    out["controlled_among_treated_htn_taking_that_month"] = float(
        np.mean((s_t < bp["onset_sbp"]) & (d_t < bp["onset_dbp"])))
    truly_unc = (tb["true_sbp"] >= bp["onset_sbp"]) | (tb["true_dbp"] >= bp["onset_dbp"])
    out["true_uncontrolled_share_of_treated_months"] = float(truly_unc.mean())
    out["share_of_treated_months_taking"] = float(tb["taking"].mean())
    out["new_htn_diagnoses_per_1000_members"] = float(
        1000 * (tr["htn_dx_at"].notna() & ~tr["htn_aware_at_join"]).sum() / len(members))
    out["new_dm_diagnoses_per_1000_members"] = float(
        1000 * (tr["dm_dx_at"].notna() & ~tr["dm_known_at_join"]).sum() / len(members))
    return out
