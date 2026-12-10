"""Step 7d: the Phase 7 check, test side (design section 9, J9 and J10; the signed plan `docs/validation_plan_7.md`).
Writes docs/study/test_check_7d.md and docs/study/error_samples_7d.md. It changes no model, recalibration or
threshold: everything is scored with the frozen models of step 7b on the test rows step 7c opened.

In order (`akosmd_risk.evaluation.stress`):
1. the inputs: the test set was opened once and every criterion scored; the test rows rescored now reproduce the
   saved test predictions, and the features recomputed now by the as-of engine reproduce the feature file;
2. the stress tests of the plan (guide 16.5): the latest lab results removed and the features recomputed; noise on
   the BP value features; every lab missing; the event rate resampled; every feature at its plausibility limits;
   the invariance check against the catalogue;
3. the too-good investigation (J10): where the diabetes events the model misses sit; the test labels and the
   model's risks against the hidden truth (a debugging file, never a model input) for both tasks;
4. the two hypertension sensitivity gaps step 7c found (home BP in the last 90 days; age): the guide's question
   (18.3) is whether the cause is the data, the labels or the model;
5. 30 false negatives and 30 false positives per task for the user's review (guide 15.7; Appendix E's form).
Rerunning it gives the same report: every random draw starts from the seed in `configs/stress_7d.yaml`.

Usage:  python scripts/test_side_check.py --cohorts <cohorts> --features <features>
        --chunks <seed42> <seed43> ...   (each chunk folder holds canonical/ and raw/_truth/)
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.checks.diabetes_truth import load_truth, truth_groups                 # noqa: E402
from akosmd_risk.checks.hypertension_truth import true_bp_status                       # noqa: E402
from akosmd_risk.evaluation import stress, unlock                                     # noqa: E402
from akosmd_risk.evaluation.freeze import TOLERANCE                                   # noqa: E402
from akosmd_risk.evaluation.metrics import calibration_in_the_large, threshold_row     # noqa: E402
from akosmd_risk.evaluation.report import evaluation_settings, num, table             # noqa: E402
from akosmd_risk.features.catalogue import load_catalogue                             # noqa: E402
from akosmd_risk.labels.hypertension import WINDOW_DAYS as HTN_WINDOW                 # noqa: E402
from akosmd_risk.labels.lists import settings as label_settings                       # noqa: E402
from akosmd_risk.models.data import development_rows                                  # noqa: E402

FROZEN = ROOT / "configs" / "frozen_7b.yaml"
MODELS = ROOT / "data" / "models"
ALL_TABLES = ("members", "lab_results", "vitals", "prescriptions", "diagnoses")
TABLES = ("members", "lab_results")   # all the lab features read
ROLES = ("main", "secondary")
GROUP_NAMES = {"A": "A: true onset in the window", "B": "B: diabetic at the index, undetected",
               "C near": "C near: onset just after the window", "C later": "C later: onset later",
               "D": "D: never diabetic"}
# Shown beside each review sample (Appendix E: "warning signs present in record before index date").
RECORD_COLUMNS = {"diabetes": ["demo_age", "demo_male", "lab_hba1c_last", "lab_fpg_last", "lab_glucose_tests_n",
                               "lab_prediabetic_last", "kiosk_bmi_last", "demo_fam_hx_diabetes", "dx_prediabetes"],
                  "hypertension": ["demo_age", "kiosk_sbp_index", "kiosk_dbp_index", "kiosk_sbp_mean_90",
                                   "home_has_data_90", "home_sbp_mean_30", "rx_bp_classes_180",
                                   "rx_bp_days_since_last"]}
OUTCOME_COLUMNS = {"diabetes": ["onset_time"], "hypertension": ["completed_time", "route"]}   # the label's evidence


def f3(x, k=3) -> str:
    return "" if pd.isna(x) else f"{x:.{k}f}"


def shown(x) -> str:
    """A record value for the review samples: whole numbers (flags, counts, ages) without decimals."""
    return "" if pd.isna(x) else (f"{int(x)}" if float(x).is_integer() else f"{x:.1f}")


def auroc(y, p) -> float:
    return float(roc_auc_score(y, p))


def scores(frozen_task: dict, rows: pd.DataFrame) -> dict:
    return {role: unlock.risk(frozen_task[role], rows) for role in ROLES}


def model_columns(frozen_task: dict) -> list[str]:
    """Every feature either frozen model reads, without the missing indicators."""
    cols = []
    for role in ROLES:
        m = frozen_task[role]
        path = ROOT / m["files"]["model"]
        if m["model"] == "logistic regression":
            cols += joblib.load(path)["columns"]
        else:
            cols += yaml.safe_load(path.with_suffix(".columns.yaml").read_text(encoding="utf-8"))
    return sorted({c for c in cols if not c.endswith("_missing")})


def recomputed_features(chunks: list[Path], rows: dict, catalogue: dict) -> dict:
    """For each task and variant (as built, latest labs removed, no labs), the lab features of the test pairs
    (`stress.lab_catalogue`), recomputed chunk by chunk from the canonical tables, in the test rows' order."""
    variants = {"as built": None, "latest labs removed": stress.latest_labs_removed, "no labs": stress.no_labs}
    labs_only = stress.lab_catalogue(catalogue)
    parts = {task: {v: [] for v in variants} for task in rows}
    for d in chunks:
        t0 = time.time()
        tables = {n: pd.read_parquet(d / "canonical" / f"{n}.parquet") if n in TABLES else None
                  for n in ALL_TABLES}
        ids = set(tables["members"]["member_id"])
        for task, r in rows.items():
            pairs = r.loc[r["member_id"].isin(ids), stress.IDS]
            for v, change in variants.items():
                parts[task][v].append(stress.recompute(tables, pairs, task, change, labs_only))
        print(f"  {d.name}: features recomputed in {time.time() - t0:.0f} s", flush=True)
    out = {}
    for task, r in rows.items():
        out[task] = {}
        for v in variants:
            f = pd.concat(parts[task][v], ignore_index=True)
            order = r[stress.IDS].merge(f.reset_index(), on=stress.IDS, how="left", validate="one_to_one")
            if order["index"].isna().any():
                raise SystemExit(f"{int(order['index'].isna().sum())} {task} test rows were not recomputed")
            out[task][v] = f.loc[order["index"].astype(int).to_numpy()].reset_index(drop=True)
    return out


def with_features(rows: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """The test rows with their feature columns replaced by `feats` (same order)."""
    out = rows.copy()
    cols = [c for c in feats.columns if c not in stress.IDS]
    out[cols] = feats[cols].to_numpy()
    return out


def largest_difference(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> float:
    """The largest absolute difference between two frames' columns; a value missing in one only counts as
    infinite."""
    worst = 0.0
    for c in cols:
        x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        if (np.isnan(x) != np.isnan(y)).any():
            return float("inf")
        both = ~np.isnan(x)
        if both.any():
            worst = max(worst, float(np.max(np.abs(x[both] - y[both]))))
    return worst


def joined_truth(chunks: list[Path]) -> dict:
    parts = [load_truth(d / "raw") for d in chunks]
    return {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in parts[0]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--cohorts", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--chunks", type=Path, nargs="+", required=True)
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "study" / "test_check_7d.md")
    ap.add_argument("--samples", type=Path, default=ROOT / "docs" / "study" / "error_samples_7d.md")
    args = ap.parse_args(argv)
    if problems := stress.input_problems(ROOT, unlock.UNLOCK_RECORD, MODELS):
        raise SystemExit("step 7d cannot run: " + "; ".join(problems))
    frozen = yaml.safe_load(FROZEN.read_text(encoding="utf-8"))
    s, st = evaluation_settings(), stress.stress_settings()
    sc = s["stress"]
    tasks = list(frozen["tasks"])
    catalogue = load_catalogue()
    names = {e["name"] for e in catalogue["features"]}
    if unknown := sorted(set(st["bp_noise"]["columns"]) - names):
        raise SystemExit(f"configs/stress_7d.yaml names BP columns that are not catalogue features: {unknown}")

    # 1. the inputs
    rows, base, saved = {}, {}, {}
    for task in tasks:
        rows[task] = unlock.test_rows(task, args.splits, args.cohorts, args.features)
        saved[task] = pd.read_parquet(MODELS / f"{task}_test_predictions.parquet")
        same_rows = (rows[task]["member_id"].equals(saved[task]["member_id"])
                     and rows[task]["index_time"].equals(saved[task]["index_time"])
                     and (rows[task]["label"].to_numpy() == saved[task]["label"].to_numpy()).all())
        if not same_rows:
            raise SystemExit(f"the {task} test rows are not those step 7c scored")
        base[task] = scores(frozen["tasks"][task], rows[task])
        for role in ROLES:
            diff = float(np.max(np.abs(base[task][role] - saved[task][role].to_numpy())))
            if not diff <= TOLERANCE:
                raise SystemExit(f"the {task} {role} test risks differ from step 7c's by {diff}")
    print("recomputing the test rows' features ...", flush=True)
    feats = recomputed_features(args.chunks, rows, catalogue)
    feature_diff = {}
    for task in tasks:
        cols = [c for c in feats[task]["as built"].columns if c not in stress.IDS]
        feature_diff[task] = largest_difference(feats[task]["as built"], rows[task], cols)
        if not feature_diff[task] <= TOLERANCE:
            raise SystemExit(f"the recomputed {task} features differ from the feature file by {feature_diff[task]}")
    record = yaml.safe_load(unlock.UNLOCK_RECORD.read_text(encoding="utf-8"))
    out = ["# The Phase 7 check, test side (step 7d)\n",
           "Generated by `scripts/test_side_check.py`; do not edit by hand. Everything below is scored with the frozen "
           "models, recalibrations and thresholds of step 7b (`configs/frozen_7b.yaml`) on the test rows opened once in "
           f"step 7c ({record['opened_on']}, `configs/unlock_7c.yaml`). No model, recalibration or threshold is "
           f"changed, and no result here was used to choose anything. Random draws start from seed {st['seed']} "
           "(`configs/stress_7d.yaml`).\n",
           "## 1. The inputs\n",
           table(["Task", "Test index dates", "Events", "Risks rescored now against step 7c's (largest difference)",
                  "Lab features recomputed now against the feature file (largest difference)"],
                 [(task, num(len(rows[task])), num(int(rows[task]["label"].sum())), "0" if max(
                     float(np.max(np.abs(base[task][r] - saved[task][r].to_numpy()))) for r in ROLES) == 0 else
                   f"{max(float(np.max(np.abs(base[task][r] - saved[task][r].to_numpy()))) for r in ROLES):.1e}",
                   "0" if feature_diff[task] == 0 else f"{feature_diff[task]:.1e}") for task in tasks]) + "\n",
           f"The {len(stress.lab_catalogue(catalogue)['features'])} catalogue features read from the lab table (with "
           "their missing indicators) are recomputed from the canonical tables, which lets the missing-lab stress "
           "tests below change the data and run the real as-of engine, rather than blanking feature columns. Every "
           "other feature reads other tables, so it keeps its value.\n"]

    # 2. the stress tests
    rng = np.random.default_rng(st["seed"])
    out.append("## 2. Stress tests (J9; guide 16.5)\n")
    stress_rows, judged = [], []
    for task in tasks:
        f, y = frozen["tasks"][task], rows[task]["label"].to_numpy()
        for role in ROLES:
            a0 = auroc(y, base[task][role])
            main = role == "main"
            p = unlock.risk(f[role], with_features(rows[task], feats[task]["latest labs removed"]))
            drop = a0 - auroc(y, p)
            ok = drop < sc["missing_latest_lab_auroc_drop"]
            stress_rows.append((task, unlock.NAMES[role], "Latest lab results removed, features recomputed",
                                f"{a0:.4f}", f"{a0 - drop:.4f}", f"drop {drop:.4f}",
                                f"drop under {sc['missing_latest_lab_auroc_drop']:g}",
                                ("yes" if ok else "no") if main else "described"))
            if main:
                judged.append(ok)
            changes = []
            bp_cols = [c for c in st["bp_noise"]["columns"] if c in rows[task].columns]   # each task's own
            for _ in range(st["bp_noise"]["repeats"]):
                noisy = stress.with_bp_noise(rows[task], bp_cols, sc["bp_noise_mmhg"], rng)
                changes.append(auroc(y, unlock.risk(f[role], noisy)) - a0)
            worst = float(np.max(np.abs(changes)))
            ok = worst < sc["bp_noise_auroc_change"]
            stress_rows.append((task, unlock.NAMES[role], f"BP value features plus noise of {sc['bp_noise_mmhg']:g} "
                                f"mmHg on {len(bp_cols)} features ({st['bp_noise']['repeats']} draws)", f"{a0:.4f}",
                                f"{a0 + float(np.mean(changes)):.4f} (mean)",
                                f"largest change {worst:.4f}", f"under {sc['bp_noise_auroc_change']:g}",
                                ("yes" if ok else "no") if main else "described"))
            if main:
                judged.append(ok)
            p = unlock.risk(f[role], with_features(rows[task], feats[task]["no labs"]))
            stress_rows.append((task, unlock.NAMES[role], "Every lab result removed, features recomputed",
                                f"{a0:.4f}", f"{auroc(y, p):.4f}", f"drop {a0 - auroc(y, p):.4f}", "described",
                                "described"))
    out.append(table(["Task", "Model", "Test", "AUROC as tested", "AUROC under stress", "Change", "Pass if",
                      "Passed"], stress_rows) + "\n")
    share = lambda frame, c: f"{frame[c].notna().mean():.3f}" if c in frame.columns else ""   # noqa: E731
    have = [(task, share(rows[task], "lab_hba1c_last"), share(feats[task]["latest labs removed"], "lab_hba1c_last"),
             share(rows[task], "lab_fpg_last"), share(feats[task]["latest labs removed"], "lab_fpg_last"))
            for task in tasks]
    out.append("Test index dates with a value in the feature's window, as tested and with the latest labs removed:\n\n"
               + table(["Task", "Last HbA1c, as tested", "Last HbA1c, latest removed", "Last fasting glucose, as tested",
                        "Last fasting glucose, latest removed (diabetes only)"], have) + "\n")
    out.append("Only the main model is judged (the plan's pass criteria are for the main models); the secondary "
               "model is described beside it. The latest lab results: for each test index date, the most recent "
               "sample of every lab test visible at that time is removed (every version of it), so the model sees "
               "the results from before the latest report; members with two or more test index dates are handled "
               "one index date at a time. This is the stricter, per-test reading of the plan's \"most recent lab "
               "result\" (guide 16.5: \"remove the most recent lab value for each member\"), written into the code "
               "before the run. Every lab result removed: the features are recomputed with an empty lab table, so "
               "counts are 0 and missing indicators 1, as the engine gives a member with no labs, rather than every "
               "lab column simply blanked. The BP noise is judged on the largest change of its draws, a rule set "
               "before any result was seen.\n")

    out.append("### Incidence shift\n")
    inc_rows = []
    for task in tasks:
        f, y = frozen["tasks"][task], rows[task]["label"].to_numpy()
        p = base[task]["main"]
        t = f["main"]["operating_threshold"]
        r0 = threshold_row(y, p, t)
        inc_rows.append((task, "as tested", f"{y.mean():.4f}", f"{auroc(y, p):.4f}", f"{r0['ppv']:.3f}",
                         f"{r0['sensitivity']:.3f}", f"{y.sum() / p.sum():.3f}",
                         f"{calibration_in_the_large(y, p):+.3f}", ""))
        for factor in sc["incidence_factors"]:
            vals = []
            for _ in range(st["incidence"]["repeats"]):
                k = stress.incidence_sample(y, factor, rng)
                yk, pk = y[k], p[k]
                rk = threshold_row(yk, pk, t)
                vals.append((yk.mean(), auroc(yk, pk), rk["ppv"], rk["sensitivity"], yk.sum() / pk.sum(),
                             calibration_in_the_large(yk, pk)))
            m = np.mean(vals, axis=0)
            odds = lambda q: q / (1 - q)   # noqa: E731
            inc_rows.append((task, f"{factor:g} times the event rate", f"{m[0]:.4f}", f"{m[1]:.4f}", f"{m[2]:.3f}",
                             f"{m[3]:.3f}", f"{m[4]:.3f}", f"{m[5]:+.3f}",
                             f"{np.log(odds(m[0]) / odds(y.mean())):+.3f}"))
    out.append(table(["Task", "Test rows", "Event rate", "AUROC", "PPV", "Sensitivity", "Observed over expected",
                      "Calibration-in-the-large", "Log odds ratio of the event rates"], inc_rows) + "\n")
    out.append(f"Main models at their frozen operating thresholds; means of {st['incidence']['repeats']} resamples "
               "per factor (all events kept and non-events drawn to raise the rate; all non-events kept and events "
               "drawn to lower it). Described, not judged: AUROC cannot move by construction, while PPV and "
               "observed over expected follow the event rate. The calibration adjustment a new setting would need "
               "is the calibration-in-the-large (an intercept shift on the logit scale), which tracks the log odds "
               "ratio of the event rates.\n")

    out.append("### Extreme inputs and invariance\n")
    ext_rows = []
    for task in tasks:
        f = frozen["tasks"][task]
        dev = development_rows(task, args.splits, args.cohorts, args.features)
        cols = model_columns(f)
        limits = stress.feature_limits(cols, catalogue, dev, st["level_suffixes"])
        frames = stress.extreme_frames(rows[task], limits)
        for role in ROLES:
            lo, hi, bad, errors = 1.0, 0.0, 0, []
            for name, frame in frames.items():
                try:
                    p = unlock.risk(f[role], frame)
                except Exception as e:   # the test is "no error": any error is recorded, not raised
                    errors.append(f"{name}: {type(e).__name__}")
                    continue
                bad += int((~np.isfinite(p) | (p < 0) | (p > 1)).sum())
                lo, hi = min(lo, float(np.nanmin(p))), max(hi, float(np.nanmax(p)))
            ok = not errors and bad == 0
            main = role == "main"
            ext_rows.append((task, unlock.NAMES[role], num(len(frames)), num(len(errors)), num(bad),
                             f"{lo:.2e} to {hi:.4f}", ("yes" if ok else "no") if main else "described"))
            if main:
                judged.append(ok)
        n_schema = int(limits["source"].str.startswith("schema").sum())
        ext_rows_note = (f"{task}: {len(limits)} features; {n_schema} at the schema's plausibility limits, the rest at "
                         "their development range")
        out.append(ext_rows_note + ".\n")
    out.append(table(["Task", "Model", "Scenarios", "Errors", "Risks not between 0 and 1", "Risk range",
                      "Passed"], ext_rows) + "\n")
    out.append("Each scenario is every test row with one feature at its low or high limit (its missing indicator set "
               "to 0), then every feature at its low limit at once and at its high limit at once. Limits: "
               "`stress.feature_limits` (a measured lab or BP level takes the schema's plausibility limits; every "
               "other feature its smallest and largest development value).\n")
    member_cols = {"corporate_client", "city", "member_id", "name"}
    model_cols = {c for task in tasks for c in model_columns(frozen["tasks"][task])}
    concepts = {e["name"]: e.get("concept") for e in catalogue["features"]}
    read = {x for c in model_cols for x in (concepts.get(c) if isinstance(concepts.get(c), list) else [concepts.get(c)])}
    invariant = not (model_cols & member_cols) and not (read & member_cols)
    judged.append(invariant)
    out.append(f"Invariance: no model reads the client, the city, the member ID or a name (checked against the "
               f"catalogue's concepts for the {len(model_cols)} features the frozen models read): "
               f"{'holds' if invariant else 'does not hold'}.\n")
    out.append(f"**{'Every judged stress test passed' if all(judged) else 'At least one judged stress test failed'}**"
               f" ({sum(judged)} of {len(judged)}).\n")

    # 3. the too-good investigation
    truth = joined_truth(args.chunks)
    out.append("## 3. The too-good investigation, test side (J10)\n")
    d_rows, f_d = rows["diabetes"], frozen["tasks"]["diabetes"]
    y, p, t = d_rows["label"].to_numpy(), base["diabetes"]["main"], f_d["main"]["operating_threshold"]
    group = truth_groups(d_rows, truth, label_settings()["diabetes"]["window_days"]).to_numpy()
    flag = p >= t
    out.append("### Where the missed diabetes events sit\n")
    miss_rows = []
    for name, m in (("Caught (at or above the threshold)", (y == 1) & flag), ("Missed (below it)", (y == 1) & ~flag)):
        r = d_rows[m]
        miss_rows.append((name, num(int(m.sum())), f"{np.median(p[m]):.4f}",
                          f"{(r['lab_glucose_tests_n'] >= 1).mean():.3f}", f"{r['lab_hba1c_last'].notna().mean():.3f}",
                          f3(r["lab_hba1c_last"].median(), 2), f"{(r['lab_prediabetic_last'] == 1).mean():.3f}",
                          f"{(group[m] == 'A').mean():.3f}"))
    window = {e["name"]: e["window_days"] for e in catalogue["features"] if "window_days" in e}
    out.append(table(["Test events", "Index dates", "Median risk",
                      f"Any glucose test before T ({window['lab_glucose_tests_n']} days)",
                      f"An HbA1c in {window['lab_hba1c_last']} days", "Median last HbA1c", "Last result prediabetic",
                      "Truly onset in the window (A)"], miss_rows) + "\n")
    edges = s["risk_bands"]["diabetes"]
    band = pd.Series(pd.cut(p[(y == 1) & ~flag], edges, right=False))
    out.append("Risk of the missed events: " + "; ".join(
        f"{num(int(c))} in [{iv.left:g}, {iv.right:g})" for iv, c in band.value_counts(sort=False).items() if c) +
        f" (operating threshold {t:.4f}).\n")

    out.append("### The test labels and the model against the hidden truth\n")
    frame = pd.DataFrame({"group": group, "label": y, "risk": p, "flag": flag})
    g = frame.groupby("group").agg(rows=("label", "size"), events=("label", "sum"), risk=("risk", "mean"),
                                   flagged=("flag", "mean"))
    out.append("Diabetes (truth groups as in step 7b):\n")
    out.append(table(["Truth group", "Index dates", "Label events", "Share labelled", "Mean predicted risk",
                      "Share flagged"],
                     [(GROUP_NAMES[k], num(int(r["rows"])), num(int(r["events"])), f"{r['events'] / r['rows']:.3f}",
                       f"{r['risk']:.4f}", f"{r['flagged']:.3f}") for k, r in g.iterrows()]) + "\n")
    keep = group != "B"
    neg = (y == 0) & np.isin(group, ["A", "D"])
    cmp_rows = [("Model risk against the label (all but B)", num(int(keep.sum())), num(int(y[keep].sum())),
                 f"{auroc(y[keep], p[keep]):.4f}"),
                ("Model risk against the truth: A against C and D (all but B)", num(int(keep.sum())),
                 num(int((group[keep] == 'A').sum())), f"{auroc((group[keep] == 'A').astype(int), p[keep]):.4f}")]
    if 0 < (group[neg] == "A").sum() < neg.sum():
        cmp_rows.append(("Among label negatives only: unlabelled true onsets (A) against never diabetic (D)",
                         num(int(neg.sum())), num(int((group[neg] == 'A').sum())),
                         f"{auroc((group[neg] == 'A').astype(int), p[neg]):.4f}"))
    out.append(table(["Comparison, on the same rows", "Rows", "Positives", "AUROC"], cmp_rows) + "\n")
    out.append("The same comparison on development rows is in `docs/study/too_good_dev_7b.md`. If the model's high "
               "score came from labels that "
               "agree with features by construction, it would rank true onsets well against the label but not "
               "against the truth.\n")

    h_rows, f_h = rows["hypertension"], frozen["tasks"]["hypertension"]
    yh, ph, th = h_rows["label"].to_numpy(), base["hypertension"]["main"], f_h["main"]["operating_threshold"]
    tb = true_bp_status(h_rows[stress.IDS], truth["monthly"], HTN_WINDOW)
    ctrl = tb["controlled_at_index"].to_numpy()
    true_loss = tb["true_loss"].to_numpy()
    out.append("Hypertension (the truth is the monthly true BP after treatment, as in step 4c; whole months):\n")
    out.append(table(["Measure", "Value"], [
        ("Test index dates truly controlled in the index month", f"{num(int(ctrl.sum()))} of {num(len(yh))}"),
        ("Label events that truly lost control (PPV of the label)",
         f"{true_loss[yh == 1].mean():.3f} of {num(int(yh.sum()))}"),
        ("True losses of control that are labelled (sensitivity of the label)",
         f"{yh[true_loss].mean():.3f} of {num(int(true_loss.sum()))}"),
        ("Model AUROC against the label", f"{auroc(yh, ph):.4f}"),
        ("Model AUROC against the truth (true loss of control)", f"{auroc(true_loss.astype(int), ph):.4f}")]) + "\n")

    # 4. the hypertension sensitivity gaps
    members = pd.concat([pd.read_parquet(d / "canonical" / "members.parquet", columns=unlock.MEMBER_COLUMNS)
                         for d in args.chunks], ignore_index=True)
    all_groups = unlock.subgroup_groups(h_rows, members, "hypertension", s)
    sg = unlock.subgroups(all_groups, yh, ph, th, h_rows["member_id"], s)     # step 7c's subgroups, recomputed
    failed = sg.attrs["gaps"][~sg.attrs["gaps"]["passed"]]
    out.append("## 4. The hypertension sensitivity gaps\n")
    out.append(f"Recomputed exactly as in step 7c: {len(failed)} dimension(s) have judged groups whose sensitivity "
               f"differs by more than {s['subgroups']['sensitivity_gap']:g} at the operating threshold ({th:.4f}): "
               + "; ".join(f"{r.dimension} (gap {r.sensitivity_gap:.3f})" for r in failed.itertuples()) +
               ". Guide 18.3: find out whether the cause is the data, the labels or the model before anything is "
               "changed (and nothing is changed here). Every group is shown, judged or not.\n")
    for dim in failed["dimension"]:
        groups = np.asarray(all_groups[dim])
        gt = stress.group_table(groups, yh, ph, th)
        out.append(f"### {dim}\n")
        out.append(table(["Group", "Index dates", "Events", "Event rate", "Mean risk", "Mean risk of events",
                          "Mean risk of non-events", "Observed over expected", "AUROC", "Share flagged",
                          "Sensitivity", "PPV"],
                         [(r.group, num(r.n), num(r.events), f3(r.event_rate), f3(r.mean_risk), f3(r.risk_events),
                           f3(r.risk_non_events), f3(r.o_e), f3(r.auroc), f3(r.flagged), f3(r.sensitivity),
                           f3(r.ppv)) for r in gt.itertuples()]) + "\n")
        lt = []
        for gname in sorted(pd.unique(groups)):
            m = groups == gname
            tl = true_loss[m]
            lt.append((gname, f"{tl.mean():.3f}",
                       f3(tl[yh[m] == 1].mean()) if (yh[m] == 1).any() else "",
                       f3(yh[m][tl].mean()) if tl.any() else "",
                       f3(auroc(tl.astype(int), ph[m])) if 0 < tl.sum() < m.sum() else ""))
        out.append(table(["Group", "Truly lost control", "PPV of the label", "Sensitivity of the label",
                          "Model AUROC against the truth"], lt) + "\n")
    out.append("Reading the tables: if the gap came from the labels, the label's agreement with the truth would "
               "differ between the groups; if from the model, the AUROCs would differ; if from the data, the groups' "
               "risks would differ in level while ranking within each group about equally well. The study note "
               "(`docs/study/phase7d_check.md`) gives the reading.\n")
    args.report.write_text("\n".join(out), encoding="utf-8")

    # 5. the review samples
    cohort_cols = {task: unlock.test_outcomes(task, args.splits, args.cohorts, OUTCOME_COLUMNS[task])
                   for task in tasks}
    truth_text = {"diabetes": pd.Series(group).map(GROUP_NAMES).to_numpy(),
                  "hypertension": np.where(true_loss, "lost control", np.where(ctrl, "stayed controlled",
                                                                               "not controlled in the index month"))}
    sam = ["# Error-analysis samples (step 7d)\n",
           "Generated by `scripts/test_side_check.py`; do not edit by hand. For the user's review (guide 15.7, "
           f"Appendix E): {sc['error_samples']} false negatives and {sc['error_samples']} false positives per task, "
           "drawn at random among the main model's errors at its frozen operating threshold, sorted by risk. The "
           "record is what the model saw at the index date; the outcome columns and the truth are what happened "
           "after it (the truth is the hidden synthetic answer, never a model input). The last three columns are "
           "the review form's, left blank for the reviewer: label correct (yes, no, unsure); warning signs before "
           "the index date; category (label error, data missing, data error, unpredictable, model miss).\n"]
    for task in tasks:
        r = rows[task].merge(cohort_cols[task], on=stress.IDS, how="left", validate="one_to_one")
        y, p, t = r["label"].to_numpy(), base[task]["main"], frozen["tasks"][task]["main"]["operating_threshold"]
        fn, fp = stress.error_samples(y, p, t, sc["error_samples"], rng)
        for kind, pos in (("False negatives", fn), ("False positives", fp)):
            sam.append(f"## {task.capitalize()}: {kind.lower()} ({num(len(pos))}; operating threshold {t:.4f})\n")
            head = ["Case", "Index date", "Risk", "Label", *OUTCOME_COLUMNS[task], "Truth", *RECORD_COLUMNS[task],
                    "Label correct?", "Warning signs", "Category"]
            body = []
            for i in pos:
                x = r.iloc[i]
                outcome = [x[c].strftime("%Y-%m-%d") if isinstance(x[c], pd.Timestamp) else ("" if pd.isna(x[c]) else x[c])
                           for c in OUTCOME_COLUMNS[task]]
                body.append((x["member_id"], x["index_time"].strftime("%Y-%m-%d"), f"{p[i]:.4f}", int(x["label"]),
                             *outcome, truth_text[task][i], *[shown(x[c]) for c in RECORD_COLUMNS[task]], "", "", ""))
            sam.append(table(head, body) + "\n")
    args.samples.write_text("\n".join(sam), encoding="utf-8")
    print(f"wrote {args.report} and {args.samples}; judged stress tests passed: {sum(judged)} of {len(judged)}")


if __name__ == "__main__":
    main()
