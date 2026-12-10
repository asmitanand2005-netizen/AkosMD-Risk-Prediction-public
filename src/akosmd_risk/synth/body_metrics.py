"""Measure a simulated body against the design's section 10 targets.

Used by scripts/calibrate_body.py (to tune parameters), by the tests (to
check the tuned parameters still hit the targets) and by the step 2f
realism report. One definition of each number, used everywhere; the targets
themselves live in synth/targets.py.

Compare like with like. Every target comes from studies that MEASURED
people: one HbA1c and one fasting glucose test per visit, each varying around
the true value. So the targeted metrics here are computed the same way, as a
"simulated study" run on the hidden bodies:
- baseline tests in the joining month, then one follow-up visit every 12
  months while the member is enrolled (every visit attended, as in a study);
- diabetes = a measured HbA1c of 6.5% or more OR a measured FPG of 126 mg/dL
  or more (or true diabetes already present at joining, which a study would
  find through the person's history);
- groups (normal, prediabetes) by the measured baseline HbA1c;
- incidence = first follow-up visit that measures diabetic, per person-year
  of follow-up between visits.
Measurement noise is in the config (`measurement.study`: one central lab, as
in the cohorts). The same quantities computed from the hidden truth are
reported too, prefixed `true_`, for information only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from akosmd_risk.synth.body import Body
from akosmd_risk.synth.config import window
from akosmd_risk.synth.population import SECONDS_PER_YEAR
from akosmd_risk.synth.rng import stream
from akosmd_risk.synth.targets import body_targets

TARGETS = body_targets()

# Rough checks, judgement-based, reported and lightly weighted in calibration
# but not enforced by the tests. Reversion: Whitehall II found 17% of
# HbA1c-defined prediabetes back to normal at a measured test 5 years later
# (Vistisen 2019); our window allows 4 years.
ROUGH = {
    "ratio_family_history": (1.6, 2.6),
    "ratio_bmi_28_plus_vs_below_23": (1.8, 3.5),
    "ratio_age_40_plus_vs_below_30": (1.4, 2.8),
    "hypertension_men_vs_women": (1.05, 1.35),
    "prediabetes_reverted_after_4_years": (0.08, 0.25),
    # Fewer than a third of incident cases meet both HbA1c and glucose criteria
    # (Soulimane 2011), and HbA1c flags about as many as FPG does; so cases
    # triggered by fasting glucose alone should be roughly 30% to 60% (judgement).
    "share_cases_fpg_only": (0.30, 0.60),
}

# Rule 5 realism: how well the baseline measured HbA1c predicts a diabetic
# measurement at the visit 12 months later. Japanese employee check-up
# cohorts with the same either-or outcome report about 0.82 to 0.84 (Nomura
# 2012; NAGALA, Wang 2025); a 12-month horizon pushes it up. Range 0.80 to
# 0.90, above 0.92 suspicious (research judgement, 13 Oct 2026).
PREDICTABILITY = {
    "auroc_hba1c_next_visit": (0.80, 0.90),
    # Phase 4 labels will require confirmation (diabetic at two visits in a
    # row), which strips out single-test noise. Predictability against such
    # labels must stay below the "suspicious" line too.
    "auroc_hba1c_confirmed": (0.80, 0.92),
}
PREDICTABILITY_SUSPICIOUS = 0.92

STUDY_VISITS = 5            # baseline plus 4 yearly follow-ups fit in the window
REVERSION_VISIT = 4         # 48 months after baseline


def _rate(events: np.ndarray, years: np.ndarray) -> float:
    return 1000 * events.sum() / years.sum() if years.sum() > 0 else float("nan")


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum (Mann-Whitney) formula; ties get average ranks."""
    labels = labels.astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def simulated_study(cfg: dict, members: pd.DataFrame, body: Body) -> dict:
    """Measured HbA1c and FPG at baseline and yearly follow-up visits.

    Returns arrays of shape (members, STUDY_VISITS): `hba1c`, `fpg`, and
    `attended` (enrolled at that visit and the visit month is inside the window);
    and `sbp0`, `dbp0`: measured blood pressure at the baseline visit.
    """
    seed = cfg["seed"]
    meas = cfg["measurement"]["study"]
    _, end = window(cfg)
    n, m = len(members), len(body.months)
    rows = np.arange(n)
    j = body.month_index(members["joined_at"])
    stop = members["left_at"].fillna(end).to_numpy()
    glyc, fpg_true = body.glycaemia(), body.fpg()
    hba1c = np.full((n, STUDY_VISITS), np.nan)
    fpg = np.full((n, STUDY_VISITS), np.nan)
    attended = np.zeros((n, STUDY_VISITS), dtype=bool)
    for v in range(STUDY_VISITS):
        col = j + 12 * v
        inside = col < m
        c = np.clip(col, 0, m - 1)
        attended[:, v] = inside & (body.months[c].to_numpy() <= stop)
        z_h = stream(seed, "body", f"metrics_visit_{v}_hba1c").standard_normal(n)
        z_f = stream(seed, "body", f"metrics_visit_{v}_fpg").standard_normal(n)
        hba1c[:, v] = glyc[rows, c] * (1 + meas["hba1c_cv"] * z_h)
        fpg[:, v] = fpg_true[rows, c] * (1 + meas["fpg_cv"] * z_f)
    j0 = np.clip(j, 0, m - 1)
    z_s = stream(seed, "body", "metrics_visit_0_sbp").standard_normal(n)
    z_d = stream(seed, "body", "metrics_visit_0_dbp").standard_normal(n)
    sbp0 = body.sbp()[rows, j0] + meas["bp_sd"] * z_s
    dbp0 = body.dbp()[rows, j0] + meas["bp_sd"] * 0.6 * z_d
    return {"hba1c": hba1c, "fpg": fpg, "attended": attended, "sbp0": sbp0, "dbp0": dbp0}


def body_metrics(cfg: dict, members: pd.DataFrame, body: Body) -> dict:
    g = cfg["body"]["glycaemia"]
    b = body.members
    _, end = window(cfg)
    s = simulated_study(cfg, members, body)
    hba1c, fpg, attended = s["hba1c"], s["fpg"], s["attended"]
    diabetic_test = (hba1c >= g["onset_level"]) | (fpg >= g["fpg_onset"])

    # Prevalence at joining, as INDIAB measured it: known or measured. A study
    # finds undiagnosed true diabetes only if the baseline test shows it, but
    # our truth cannot yet say who was diagnosed (that is the care layer), so
    # all true diabetes counts here (a small overstatement, noted in the design).
    true_dm_join = (b["glyc_state_at_join"] == "diabetes").to_numpy()
    dm_join = true_dm_join | diabetic_test[:, 0]
    pre_join = ~dm_join & (hba1c[:, 0] >= g["prediabetes_level"])
    bp = cfg["body"]["blood_pressure"]
    true_htn = b["htn_at_join"].to_numpy()
    htn_join = true_htn | (s["sbp0"] >= bp["onset_sbp"]) | (s["dbp0"] >= bp["onset_dbp"])
    out = {
        "diabetes_at_join": dm_join.mean(),
        "prediabetes_at_join": pre_join.mean(),
        "mean_glyc_no_diabetes": hba1c[~dm_join, 0].mean(),
        "hypertension_at_join": htn_join.mean(),
    }

    # Incidence: first follow-up visit that measures diabetic, among those
    # without diabetes at baseline. Person-years run from baseline to that
    # visit, or to the last visit attended.
    case_visit = np.full(len(members), -1)
    last_visit = np.zeros(len(members), dtype=int)
    for v in range(1, STUDY_VISITS):
        here = attended[:, v] & (case_visit < 0)
        last_visit = np.where(here, v, last_visit)
        case_visit = np.where(here & diabetic_test[:, v], v, case_visit)
    at_risk = ~dm_join
    event = at_risk & (case_visit > 0)
    years = np.where(event, case_visit, last_visit) * 1.0 * at_risk
    normal = at_risk & ~pre_join
    out["incidence_all"] = _rate(event, years)
    out["incidence_normal"] = _rate(event & normal, years * normal)
    out["incidence_prediabetes"] = _rate(event & pre_join, years * pre_join)
    out["ratio_prediabetes_vs_normal"] = out["incidence_prediabetes"] / out["incidence_normal"]
    # Event counts behind each rate, so its sampling error can be judged (step 2f report).
    out["events_all"] = int(event.sum())
    out["events_normal"] = int((event & normal).sum())
    out["events_prediabetes"] = int((event & pre_join).sum())
    out["years_all"] = float(years.sum())
    out["years_normal"] = float((years * normal).sum())
    out["years_prediabetes"] = float((years * pre_join).sum())

    # What triggers measured cases, and how many are confirmed at the next visit.
    rows = np.flatnonzero(event)
    cv = case_visit[rows]
    by_fpg_only = (fpg[rows, cv] >= g["fpg_onset"]) & (hba1c[rows, cv] < g["onset_level"])
    out["share_cases_fpg_only"] = by_fpg_only.mean() if len(rows) else float("nan")
    nxt = cv + 1
    can_confirm = nxt < STUDY_VISITS
    rows_c, nxt_c = rows[can_confirm], nxt[can_confirm]
    seen = attended[rows_c, nxt_c]
    out["share_cases_confirmed_next_visit"] = (diabetic_test[rows_c, nxt_c][seen].mean()
                                               if seen.any() else float("nan"))

    # Crude rate ratios for risk factors (confounded; a rough check only).
    age = members["age_at_join"].to_numpy()
    bmi = members["bmi_at_join"].to_numpy()
    fh = members["fam_hx_diabetes"].to_numpy()

    def ratio(mask, ref):
        return _rate(event & mask, years * mask) / _rate(event & ref, years * ref)

    out["ratio_family_history"] = ratio(fh, ~fh)
    out["ratio_bmi_28_plus_vs_below_23"] = ratio(bmi >= 28, bmi < 23)
    out["ratio_age_40_plus_vs_below_30"] = ratio(age >= 40, age < 30)

    # Reversion: measured prediabetes at baseline, still followed and not yet a
    # case at visit 4, measuring below the prediabetes level there.
    v = REVERSION_VISIT
    eligible = pre_join & attended[:, v] & ((case_visit < 0) | (case_visit > v)) & ~diabetic_test[:, v]
    out["prediabetes_reverted_after_4_years"] = ((hba1c[eligible, v] < g["prediabetes_level"]).mean()
                                                 if eligible.any() else float("nan"))

    # Predictability (rule 5): baseline measured HbA1c vs a diabetic measurement 12 months later.
    keep = at_risk & attended[:, 1]
    out["auroc_hba1c_next_visit"] = auroc(hba1c[keep, 0], diabetic_test[keep, 1])
    out["auroc_fpg_next_visit"] = auroc(fpg[keep, 0], diabetic_test[keep, 1])
    out["next_visit_cases"] = int(diabetic_test[keep, 1].sum())
    # Against confirmed cases (diabetic at visit 1 AND visit 2), the kind of
    # label Phase 4 will build. Unconfirmed single positives are left out.
    keep_c = at_risk & attended[:, 1] & attended[:, 2]
    confirmed = diabetic_test[:, 1] & diabetic_test[:, 2]
    usable = keep_c & (confirmed | ~diabetic_test[:, 1])
    out["auroc_hba1c_confirmed"] = auroc(hba1c[usable, 0], confirmed[usable])
    out["confirmed_cases"] = int(confirmed[usable].sum())

    # Hidden-truth versions, for information.
    joined = members["joined_at"]
    stop = members["left_at"].fillna(end)
    onset = b["dm_onset_at"]
    t_risk = ~true_dm_join
    t_event = (onset.notna() & (onset > joined) & (onset <= stop)).to_numpy() & t_risk
    t_stop = stop.where(~(onset.notna() & (onset > joined) & (onset < stop)), onset)
    t_years = ((t_stop - joined).dt.total_seconds() / SECONDS_PER_YEAR).to_numpy() * t_risk
    out["true_diabetes_at_join"] = true_dm_join.mean()
    out["true_incidence_all"] = _rate(t_event, t_years)
    out["measured_cases_per_true_onset"] = out["incidence_all"] / out["true_incidence_all"]
    true_next = (onset.notna() & (onset > joined)
                 & (onset <= joined + pd.DateOffset(months=12))).to_numpy()
    out["true_auroc_hba1c_12m"] = auroc(hba1c[keep, 0], true_next[keep])

    # True risk-factor ratios (no measurement noise; noise cases dilute measured ones).
    def true_ratio(mask, ref):
        return _rate(t_event & mask, t_years * mask) / _rate(t_event & ref, t_years * ref)

    out["true_ratio_family_history"] = true_ratio(fh, ~fh)
    out["true_ratio_bmi_28_plus_vs_below_23"] = true_ratio(bmi >= 28, bmi < 23)
    out["true_ratio_age_40_plus_vs_below_30"] = true_ratio(age >= 40, age < 30)

    birth = members["birth_date"]
    young = onset.notna() & ((onset - birth).dt.total_seconds() / SECONDS_PER_YEAR < 20)
    out["diabetes_onset_before_20"] = young.mean()

    normal_rows = normal & attended[:, 0]
    out["glyc_rise_per_decade_normal"] = 10 * np.polyfit(age[normal_rows], b["glyc_at_join"].to_numpy()[normal_rows], 1)[0]
    male = (members["sex"] == "M").to_numpy()
    out["hypertension_men_vs_women"] = htn_join[male].mean() / htn_join[~male].mean()
    out["true_hypertension_at_join"] = true_htn.mean()
    out["mean_sbp_at_join"] = b["sbp_at_join"].mean()
    out["mean_dbp_at_join"] = b["dbp_at_join"].mean()
    return {k: float(v) for k, v in out.items()}


def misses(metrics: dict) -> dict:
    """Targets the metrics fall outside of: name -> (value, (low, high))."""
    return {k: (metrics[k], rng) for k, rng in TARGETS.items() if not rng[0] <= metrics[k] <= rng[1]}
