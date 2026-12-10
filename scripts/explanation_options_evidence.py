"""Phase 8 design evidence (a prototype, not step 8b code): writes docs/study/explanation_options_8.md.

Development rows only, the frozen models of step 7b (nothing is fitted). It checks, before the design is signed,
that both models can be explained exactly without a new package, and how much each feature and proposed group
carries. It deliberately prints no direction of any effect: the expected clinical directions are declared in the
design (K6) before anyone looks at them.
- Logistic regression is additive on the log-odds scale: each feature's contribution is its weights times its
  expanded columns minus their development mean (its spline pieces and its missing indicator together). For an
  additive model that is its exact Shapley value with the development rows as the background.
- LightGBM's own `pred_contrib` gives TreeSHAP values on its log-odds scale.
- The frozen Platt recalibration is linear on the log-odds scale (slope a), so every contribution on the scale of
  the risk the model reports is a times the raw one.

Usage:  python scripts/explanation_options_evidence.py --cohorts <cohorts> --features <features>
"""
import argparse
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.evaluation.freeze import platt_apply                   # noqa: E402
from akosmd_risk.evaluation.report import num, table                    # noqa: E402
from akosmd_risk.models import boosting                                 # noqa: E402
from akosmd_risk.models.data import development_rows                    # noqa: E402

FROZEN = ROOT / "configs" / "frozen_7b.yaml"
# The proposed groups of the design (K4): the first matching prefix wins; a missing indicator joins its feature.
GROUPS = [("lab_hba1c", "Blood sugar"), ("lab_fpg", "Blood sugar"), ("lab_prediabetic", "Blood sugar"),
          ("lab_diabetic", "Blood sugar"), ("lab_glucose_tests", "Glucose testing"),
          ("lab_days_between_glucose", "Glucose testing"), ("lab_egfr", "Kidney function"),
          ("lab_chol", "Cholesterol"), ("kiosk_bmi", "BMI and weight"), ("kiosk_weight", "BMI and weight"),
          ("kiosk_sbp", "Kiosk BP"), ("kiosk_dbp", "Kiosk BP"), ("kiosk_visits", "Kiosk visits"),
          ("kiosk_days_since", "Kiosk visits"), ("kiosk_pulse", "Pulse"),
          ("home_has_data", "Home BP monitoring"), ("home_sessions", "Home BP monitoring"),
          ("home_days_measured", "Home BP monitoring"), ("home_days_since", "Home BP monitoring"),
          ("home_manual", "Home BP monitoring"), ("home_", "Home BP levels"),
          ("rx_bp", "BP medicines"), ("rx_", "Other medicines"), ("demo_age", "Age"), ("demo_male", "Sex"),
          ("demo_fam", "Family history"), ("dx_prediabetes", "Raised-sugars consult"),
          ("dx_consults", "Consults"), ("dx_", "Other diagnoses")]


# The families of the K6 check: features that measure the same quantity are judged together, against an anchor.
FAMILIES = {"Blood sugar": ["lab_hba1c_last", "lab_hba1c_slope_year", "lab_fpg_last", "lab_fpg_slope_year",
                            "lab_prediabetic_last"],
            "Kiosk BP": ["kiosk_sbp_index", "kiosk_dbp_index", "kiosk_sbp_mean_90", "kiosk_dbp_mean_90",
                         "kiosk_sbp_max_365", "kiosk_sbp_sd_365", "kiosk_sbp_slope_year", "kiosk_sbp_last",
                         "kiosk_dbp_last"],
            "Home BP levels": ["home_sbp_mean_30", "home_dbp_mean_30", "home_sbp_sd_30", "home_share_high_30",
                               "home_morning_evening_sbp_90"],
            "BMI and weight": ["kiosk_bmi_last", "kiosk_weight_change_365"],
            "BP refills": ["rx_bp_days_since_last", "rx_bp_blocks_dispensed_180"],
            "BP treatment changes": ["rx_bp_classes_180", "rx_bp_class_added_180", "rx_bp_new_start_180"]}
FLOOR = 0.01   # K6: a unit is judged only if its mean absolute contribution (recalibrated log-odds) reaches this


def unit_of(feature: str, present: set) -> str:
    """The K6 unit of a feature: its family when another feature of the family is in the model, else itself."""
    for fam, members in FAMILIES.items():
        if feature in members and len(set(members) & present) > 1:
            return fam
    return feature


def feature_of(col: str) -> str:
    return col.removesuffix("_missing")


def group_of(feature: str) -> str:
    return next(g for prefix, g in GROUPS if feature.startswith(prefix))


def owners(prep) -> list[str]:
    """The input column behind each expanded column: the spline pieces come first, feature by feature, then the
    standardised columns (the order `Prepare.transform` stacks them)."""
    n_out = prep.spline_.n_features_out_ if prep.spline_ is not None else 0
    if prep.spline_cols_ and n_out % len(prep.spline_cols_):
        raise ValueError("the spline columns do not divide evenly between the spline features")
    per = n_out // len(prep.spline_cols_) if prep.spline_cols_ else 0
    return [c for c in prep.spline_cols_ for _ in range(per)] + list(prep.linear_cols_)


def logistic_contributions(saved: dict, rows: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Each feature's contribution to the raw log-odds (columns: features), the raw log-odds, and the base value
    (the mean log-odds over the rows passed: the intercept plus the weights times the mean expanded columns)."""
    pipe, cols = saved["model"], saved["columns"]
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Z = prep.transform(rows[cols])
    owner = owners(prep)
    if len(owner) != Z.shape[1]:
        raise ValueError("the expanded columns and their owners do not match")
    w = clf.coef_[0]
    centred = (Z - Z.mean(axis=0)) * w
    base = float(clf.intercept_[0] + Z.mean(axis=0) @ w)
    out = pd.DataFrame(centred, columns=owner).T.groupby(lambda c: feature_of(c)).sum().T
    return out, clf.decision_function(Z), base


def brute_force_gap(saved: dict, rows: pd.DataFrame, contrib: pd.DataFrame, n_rows: int = 20, n_back: int = 200,
                    seed: int = 0) -> float:
    """The largest gap between the contributions and their definition, computed the slow way: for sampled rows,
    each feature (with its missing indicator) is replaced by its value in each of a sample of background rows, and
    the exact contribution against that background is the row's log-odds minus the mean log-odds over the
    replacements. Against the development rows as background it differs only by the feature's mean contribution
    over the sample, which is subtracted. This catches an expanded column credited to the wrong feature, which
    the additivity check cannot."""
    pipe, cols = saved["model"], saved["columns"]
    rng = np.random.default_rng(seed)
    back_idx = rng.choice(len(rows), n_back, replace=False)
    back = rows[cols].iloc[back_idx].reset_index(drop=True)
    gap = 0.0
    for i in rng.choice(len(rows), n_rows, replace=False):
        x = rows[cols].iloc[[i]]
        fx = pipe.decision_function(x)[0]
        for feat in contrib.columns:
            own = [c for c in cols if feature_of(c) == feat]
            swapped = pd.concat([x] * n_back, ignore_index=True)
            swapped[own] = back[own].to_numpy()
            exact = fx - pipe.decision_function(swapped).mean()
            ours = contrib.iloc[i][feat] - contrib.iloc[back_idx][feat].mean()
            gap = max(gap, abs(exact - ours))
    return gap


def lightgbm_contributions(path: Path, rows: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    cols = yaml.safe_load(path.with_suffix(".columns.yaml").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(path))
    X = boosting.features(rows, cols)
    c = booster.predict(X, pred_contrib=True)
    out = pd.DataFrame(c[:, :-1], columns=cols).T.groupby(lambda x: feature_of(x)).sum().T
    return out, booster.predict(X, raw_score=True), c[:, -1]


def importance(contrib: pd.DataFrame, slope: float) -> pd.Series:
    """Mean absolute contribution on the reported (recalibrated) log-odds scale, largest first."""
    return (contrib.abs().mean() * abs(slope)).sort_values(ascending=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--cohorts", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "study" / "explanation_options_8.md")
    args = ap.parse_args(argv)
    frozen = yaml.safe_load(FROZEN.read_text(encoding="utf-8"))
    out = ["# Explanation options (Phase 8 design evidence)\n",
           "Generated by `scripts/explanation_options_evidence.py` (a prototype for the design, not step 8b code); "
           "do not edit by hand. Development rows only, the frozen models of step 7b, nothing fitted. Contributions "
           "are on the recalibrated log-odds scale (the frozen Platt slope times the raw contribution). No direction "
           "of any effect is shown: the expected directions are declared in the design first (K6).\n"]
    for task, f in frozen["tasks"].items():
        dev = development_rows(task, args.splits, args.cohorts, args.features)
        saved = joblib.load(ROOT / f["main"]["files"]["model"])
        lr, lr_logit, lr_base = logistic_contributions(saved, dev)
        gb, gb_raw, gb_base = lightgbm_contributions(ROOT / f["secondary"]["files"]["model"], dev)
        a_lr, a_gb = f["main"]["platt"]["slope"], f["secondary"]["platt"]["slope"]
        b_lr = f["main"]["platt"]["intercept"]
        risk = platt_apply(saved["model"].predict_proba(dev[saved["columns"]])[:, 1], f["main"]["platt"])
        imp_lr, imp_gb = importance(lr, a_lr), importance(gb, a_gb)
        out.append(f"## {task.capitalize()}\n")
        out.append(table(["Check", "Logistic regression (main)", "LightGBM (secondary)"], [
            ("Development rows explained", num(len(dev)), num(len(dev))),
            ("Features explained (indicators joined to their feature)", num(lr.shape[1]), num(gb.shape[1])),
            ("Largest gap between base plus contributions and the model's log-odds",
             f"{np.max(np.abs(lr_base + lr.sum(axis=1).to_numpy() - lr_logit)):.1e}",
             f"{np.max(np.abs(gb_base + gb.sum(axis=1).to_numpy() - gb_raw)):.1e}"),
            ("Largest gap from the brute-force definition (20 rows, 200 background rows, every feature)",
             f"{brute_force_gap(saved, dev, lr):.1e}", "")]) + "\n")
        out.append(table(["Main model, recalibrated scale", "Value"], [
            ("Base value (mean log-odds over the development rows) as a risk",
             f"{1 / (1 + np.exp(-(a_lr * lr_base + b_lr))):.5f}"),
            ("Mean recalibrated risk", f"{risk.mean():.5f}"),
            ("Median recalibrated risk", f"{np.median(risk):.5f}")]) + "\n")
        present = set(lr.columns)
        units = (lr.T.groupby(lambda c: unit_of(c, present)).sum().T.abs().mean() * abs(a_lr)).sort_values(
            ascending=False)
        out.append(f"Units of the K6 check (a family, or a feature judged alone), mean absolute contribution; judged "
                   f"from {FLOOR:g}:\n")
        out.append(table(["Unit", "Features", "Mean absolute contribution", "Judged"],
                         [(u, ", ".join(sorted(c for c in present if unit_of(c, present) == u)), f"{v:.3f}",
                           "yes" if v >= FLOOR else "reported") for u, v in units.items()]) + "\n")
        rank_gb = {feat: i + 1 for i, feat in enumerate(imp_gb.index)}
        top = imp_lr.head(15)
        out.append("Features of the main model by mean absolute contribution, with the share of the total and the "
                   "feature's rank in LightGBM:\n")
        out.append(table(["Rank", "Feature", "Group", "Mean absolute contribution", "Share", "LightGBM rank"],
                         [(i + 1, feat, group_of(feat), f"{v:.3f}", f"{v / imp_lr.sum():.3f}",
                           rank_gb.get(feat, "not in it")) for i, (feat, v) in enumerate(top.items())]) + "\n")
        g_lr = (lr.T.groupby(group_of).sum().T.abs().mean() * abs(a_lr)).sort_values(ascending=False)
        g_gb = (gb.T.groupby(group_of).sum().T.abs().mean() * abs(a_gb)).sort_values(ascending=False)
        out.append("Proposed groups (K4): mean absolute contribution of the group's summed contributions:\n")
        out.append(table(["Group", "Logistic regression", "LightGBM"],
                         [(g, f"{g_lr.get(g, np.nan):.3f}" if g in g_lr else "", f"{g_gb.get(g, np.nan):.3f}"
                           if g in g_gb else "") for g in g_lr.index.union(g_gb.index, sort=False)]) + "\n")
        overlap = len(set(imp_lr.head(10).index) & set(imp_gb.head(10).index))
        out.append(f"Top-10 features shared by the two models: {overlap} of 10.\n")
    args.report.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
