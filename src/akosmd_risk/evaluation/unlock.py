"""Step 7c: the single look at the test set (design sections 2, 7 and 9; J7, J8; guide 16.3).

The only Phase 7 code that unlocks the test set. The order is what makes the look single and honest:
1. `preconditions`, `git_problems` and `data_problems`: the signed validation plan and the frozen record are
   unchanged since signing, the settings and lock files are those frozen, the code is committed, the cohort and
   feature files are those hashed at the freeze, the split lock matches, every test row has a cohort and a feature
   row, every column the report needs exists, and no unlock has happened before. Everything that can fail is
   checked here, before the unlock, so the one look is not spent on a typo;
2. the saved models are reloaded and must reproduce their saved development predictions (`freeze.matches_saved`);
3. `record_unlock` writes the unlock record before any test row is read, so even a run that fails later counts as
   the one use of the test set (the user's decision of 23 Oct 2026: a crash before any result is seen may be rerun
   once with the user's go-ahead, reported as a second opening);
4. `test_rows` reads the test rows (the only call with `unlock=True` outside `splits.py`, and only once the record
   exists), `score_task` scores them with the frozen models, recalibration and thresholds and builds the report
   with the same tested code as the development report, all in memory before anything is written.
`judge` applies the pass criteria and `subgroups` the subgroup rules, both as written in the signed plan.
"""
from __future__ import annotations

import datetime as dt
import subprocess
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.metrics import roc_auc_score

from akosmd_risk.evaluation.bootstrap import bootstrap, interval
from akosmd_risk.evaluation.freeze import file_sha256, platt_apply
from akosmd_risk.labels.banned import BANNED_FEATURE_COLUMNS, IDENTIFIERS, TARGET
from akosmd_risk.evaluation.report import evaluate_task
from akosmd_risk.models import boosting
from akosmd_risk.models.baselines import BASELINES
from akosmd_risk.splits import load_split, lock_problem, split_settings

ROOT = Path(__file__).resolve().parents[3]
UNLOCK_RECORD = ROOT / "configs" / "unlock_7c.yaml"
NAMES = {"main": "logistic regression", "secondary": "lightgbm"}
MEMBER_COLUMNS = ["member_id", "corporate_client", "city"]
FEATURE_COLUMNS = {"diabetes": ["demo_age", "demo_male", "lab_glucose_tests_n"],
                   "hypertension": ["demo_age", "demo_male", "home_has_data_90"]}   # the subgroups' columns


def preconditions(root: Path = ROOT, unlock_record: Path = UNLOCK_RECORD) -> list[str]:
    """Every reason the test set may not be opened; an empty list means it may."""
    problems = []
    signoff_file = root / "configs" / "validation_signoff.yaml"
    if not signoff_file.exists():
        return ["the validation plan is not signed"]
    signoff = yaml.safe_load(signoff_file.read_text(encoding="utf-8"))
    frozen_file = root / "configs" / "frozen_7b.yaml"
    if file_sha256(root / "docs" / "validation_plan_7.md") != signoff["sha256"]["validation_plan"]:
        problems.append("the validation plan changed after it was signed")
    if file_sha256(frozen_file) != signoff["sha256"]["frozen_record"]:
        problems.append("the frozen record changed after the plan was signed")
    frozen = yaml.safe_load(frozen_file.read_text(encoding="utf-8"))
    for key, path in (("models_yaml", "configs/models.yaml"), ("evaluation_yaml", "configs/evaluation.yaml"),
                      ("requirements_lock", "requirements-lock.txt")):
        if file_sha256(root / path) != frozen["sha256"][key]:
            problems.append(f"{path} changed after the freeze")
    if unlock_record.exists():
        problems.append("the test set has been opened before")
    return problems


def git_problems(root: Path = ROOT) -> tuple[str | None, list[str]]:
    """The commit being run and why it may not be: tracked files changed since the commit, or no git at all. The
    commit is recorded, so the one run is tied to reviewed code."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None, ["git is not available here, so the code being run cannot be identified"]
    return head.stdout.strip(), (["tracked files have changes not committed"] if dirty.stdout.strip() else [])


def data_problems(frozen: dict, splits: Path, cohorts: Path, features: Path, canonical: Path,
                  s: dict | None = None) -> list[str]:
    """Everything about the data that could stop the run, checked before the unlock without reading a label or a
    feature value: the cohort and feature files are byte for byte those hashed at the freeze; the split lock
    matches; every test row has a cohort row and a feature row (identifiers only); and the columns the report needs
    exist in the member and feature files (their schemas only)."""
    s = s or split_settings()
    problems = []
    members = Path(canonical) / "members.parquet"
    if not members.exists():
        problems.append(f"no members file at {members}")
    elif missing := sorted(set(MEMBER_COLUMNS) - set(pq.read_schema(members).names)):
        problems.append(f"the members file lacks {missing}")
    for task, f in frozen["tasks"].items():
        cohort_file, feature_file = Path(cohorts) / f"{task}_cohort.parquet", Path(features) / f"{task}_features.parquet"
        if file_sha256(cohort_file) != f["sha256"]["cohort_file"]:
            problems.append(f"the {task} cohort file is not the one frozen")
        if file_sha256(feature_file) != f["sha256"]["feature_file"]:
            problems.append(f"the {task} feature file is not the one frozen")
        if missing := sorted(set(FEATURE_COLUMNS[task]) - set(pq.read_schema(feature_file).names)):
            problems.append(f"the {task} feature file lacks {missing}")
        split = pd.read_parquet(Path(splits) / f"{task}_split.parquet", columns=[*IDENTIFIERS, "set"])
        if problem := lock_problem(split, task, s):
            problems.append(problem)
        test = split.loc[split["set"] == "test", list(IDENTIFIERS)]
        for name, path in (("cohort", cohort_file), ("feature", feature_file)):
            have = pd.read_parquet(path, columns=list(IDENTIFIERS))
            absent = len(test.merge(have, on=list(IDENTIFIERS), how="left", indicator=True).query("_merge == 'left_only'"))
            if absent:
                problems.append(f"{absent} {task} test rows have no {name} row")
    return problems


def record_unlock(info: dict, path: Path = UNLOCK_RECORD) -> None:
    """Write the unlock record; refuse if one exists. Called before any test row is read."""
    if path.exists():
        raise SystemExit("the test set has been opened before")
    record = {"opened_on": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **info}
    path.write_text("# Written by step 7c when the test set was opened; do not edit or delete.\n"
                    + yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


def test_rows(task: str, splits: Path, cohorts: Path, features: Path, s: dict | None = None,
              record: Path = UNLOCK_RECORD) -> pd.DataFrame:
    """The task's test index dates with their label and every feature, in the split file's order (as
    `development_rows`, for the other set). It refuses unless the unlock has been recorded first. `s` is the split
    settings with the lock (the real ones by default)."""
    if not record.exists():
        raise SystemExit("the unlock must be recorded before a test row is read")
    split = load_split(splits, task, unlock=True, s=s)
    rows = split.loc[split["set"] == "test", list(IDENTIFIERS)].reset_index(drop=True)
    label = pd.read_parquet(Path(cohorts) / f"{task}_cohort.parquet", columns=[*IDENTIFIERS, TARGET])
    feats = pd.read_parquet(Path(features) / f"{task}_features.parquet")
    leaked = sorted(BANNED_FEATURE_COLUMNS & set(feats.columns))
    if leaked:
        raise ValueError(f"the feature file has label-table columns {leaked}")
    out = rows.merge(label, on=list(IDENTIFIERS), how="left", validate="one_to_one")
    out = out.merge(feats, on=list(IDENTIFIERS), how="left", validate="one_to_one")
    if out[TARGET].isna().any():
        raise ValueError(f"{int(out[TARGET].isna().sum())} test rows have no label")
    feature_cols = [c for c in feats.columns if c not in IDENTIFIERS]
    if out[feature_cols].isna().all(axis=1).any():
        raise ValueError("a test row has no feature row")
    return out


def test_outcomes(task: str, splits: Path, cohorts: Path, columns: list[str], s: dict | None = None,
                  record: Path = UNLOCK_RECORD) -> pd.DataFrame:
    """The test index dates with the named cohort columns (the label's evidence, such as the onset time), for
    step 7d's review samples only: kept apart from `test_rows`, so these columns never sit beside the features a
    model reads. It refuses unless the unlock has been recorded, and reads no development row."""
    if not record.exists():
        raise SystemExit("the unlock must be recorded before a test outcome is read")
    split = load_split(splits, task, unlock=True, s=s)
    rows = split.loc[split["set"].eq("test"), list(IDENTIFIERS)].reset_index(drop=True)
    cohort = pd.read_parquet(Path(cohorts) / f"{task}_cohort.parquet", columns=[*IDENTIFIERS, *columns])
    return rows.merge(cohort, on=list(IDENTIFIERS), how="left", validate="one_to_one")


def raw_risk(model: dict, rows: pd.DataFrame, root: Path = ROOT) -> np.ndarray:
    """A frozen model's risk before recalibration, loaded from its saved file (never refitted)."""
    path = root / model["files"]["model"]
    if model["model"] == "logistic regression":
        saved = joblib.load(path)
        return saved["model"].predict_proba(rows[saved["columns"]])[:, 1]
    columns = yaml.safe_load(path.with_suffix(".columns.yaml").read_text(encoding="utf-8"))
    return lgb.Booster(model_file=str(path)).predict(boosting.features(rows, columns))


def risk(model: dict, rows: pd.DataFrame, root: Path = ROOT) -> np.ndarray:
    """A frozen model's risk with its frozen Platt recalibration."""
    return platt_apply(raw_risk(model, rows, root), model["platt"])


def judge(summary: pd.DataFrame, main: str, rule: str, reference: float, s: dict) -> pd.DataFrame:
    """The pass criteria of the signed plan (J7): each judged on its point estimate except the calibration slope,
    judged on whether its 95% interval overlaps the band."""
    pc = s["pass_criteria"]
    sm = summary.set_index(["score", "measure"])
    auroc = sm.loc[(main, "auroc")]
    diff = sm.loc[(f"{main} minus {rule}", "auroc_difference")]
    slope = sm.loc[(main, "cal_slope")]
    o_e = sm.loc[(main, "o_e")]
    lo, hi = pc["cal_slope"]
    rows = [("Discrimination holds", f"{auroc['value']:.4f} against the reference {reference:.4f}",
             f"at least {reference - pc['auroc_drop']:.4f}", auroc["value"] >= reference - pc["auroc_drop"]),
            ("Beats the rule", f"difference {diff['value']:.4f}, interval {diff['lo']:.4f} to {diff['hi']:.4f}",
             "interval above 0", diff["lo"] > 0),
            ("Calibration slope", f"{slope['value']:.3f}, interval {slope['lo']:.3f} to {slope['hi']:.3f}",
             f"interval overlaps {lo:g} to {hi:g}", slope["lo"] <= hi and slope["hi"] >= lo),
            ("Observed over expected", f"{o_e['value']:.3f}", f"{pc['o_e'][0]:g} to {pc['o_e'][1]:g}",
             pc["o_e"][0] <= o_e["value"] <= pc["o_e"][1])]
    return pd.DataFrame(rows, columns=["criterion", "result", "pass_if", "passed"])


def age_band(age: pd.Series, bands) -> pd.Series:
    labels = [f"{a} to {b - 1}" if b < 200 else f"{a} and over" for a, b in bands]
    return pd.cut(age, [a for a, _ in bands] + [bands[-1][1]], right=False, labels=labels).astype(str)


def subgroup_groups(rows: pd.DataFrame, members: pd.DataFrame, task: str, s: dict) -> dict:
    """Each row's group in every dimension of the signed plan (J8): age band, sex (not recorded when missing),
    corporate client, city, and data volume (diabetes: glucose tests before T; hypertension: home BP in 90 days)."""
    d = rows[["member_id"]].merge(members[MEMBER_COLUMNS], on="member_id", how="left", validate="many_to_one")
    groups = {"Age": age_band(rows["demo_age"], s["subgroups"]["age_bands"]).to_numpy(),
              "Sex": rows["demo_male"].map({1.0: "male", 0.0: "female"}).fillna("not recorded").to_numpy(),
              "Client": d["corporate_client"].astype(str).to_numpy(), "City": d["city"].astype(str).to_numpy()}
    if task == "diabetes":
        groups["Glucose tests before T"] = np.where(rows["lab_glucose_tests_n"] >= 2, "2 or more", "0 or 1")
    else:
        groups["Home BP in the last 90 days"] = np.where(rows["home_has_data_90"] == 1, "yes", "no")
    return groups


def subgroups(groups: dict, y, p, t_op: float, member_id, s: dict, judge: bool = True) -> pd.DataFrame:
    """Every subgroup of the signed plan (J8; guide 18.2 and 18.3). `groups` maps a dimension to each row's group.
    Below the counts-only line a group shows counts only; from the judged line its AUROC (within the band of the
    overall), observed over expected and sensitivity are judged; the sensitivity gap is judged per dimension among
    judged groups. With `judge` off (diabetes: the plan says its subgroups are described, not judged; the user's
    reading of 23 Oct 2026) no group is judged, whatever its events. A group whose index dates are all events shows
    counts only (AUROC is undefined). The alert share against the event share is reported for every group (18.4)."""
    sg, y, p = s["subgroups"], np.asarray(y), np.asarray(p, dtype=float)
    member_id = np.asarray(member_id)
    overall = roc_auc_score(y, p)
    flag = p >= t_op
    rows = []
    for dim, g in groups.items():
        g = np.asarray(g)
        for level in sorted(pd.unique(g)):
            m = g == level
            n, events = int(m.sum()), int(y[m].sum())
            row = {"dimension": dim, "group": level, "n": n, "events": events,
                   "alert_share": flag[m].sum() / flag.sum() if flag.sum() else np.nan,
                   "event_share": events / y.sum() if y.sum() else np.nan}
            if events < sg["counts_only_below"] or events == n:
                rows.append({**row, "status": "counts only"})
                continue
            res = bootstrap(member_id[m], y[m], {"p": p[m]}, lambda yy, sc: {"auroc": roc_auc_score(yy, sc["p"])},
                            s["bootstrap"]["n_boot"], s["bootstrap"]["seed"])
            lo, hi = interval(res["auroc"])
            auroc = roc_auc_score(y[m], p[m])
            o_e = y[m].sum() / p[m].sum()
            sens = flag[m & (y == 1)].sum() / events
            judged = judge and events >= sg["judged_from"]
            ok = (abs(auroc - overall) <= sg["auroc_within"] and sg["o_e"][0] <= o_e <= sg["o_e"][1]) if judged else None
            rows.append({**row, "auroc": auroc, "auroc_lo": lo, "auroc_hi": hi, "o_e": o_e, "sensitivity": sens,
                         "status": ("passed" if ok else "failed") if judged else "described"})
    out = pd.DataFrame(rows)
    gaps = []
    for dim, d in out.groupby("dimension", sort=False):
        j = d[d["status"].isin(["passed", "failed"])]
        if len(j) >= 2:
            gap = float(j["sensitivity"].max() - j["sensitivity"].min())
            gaps.append({"dimension": dim, "groups_judged": len(j), "sensitivity_gap": gap,
                         "passed": gap <= sg["sensitivity_gap"]})
    out.attrs["gaps"] = pd.DataFrame(gaps, columns=["dimension", "groups_judged", "sensitivity_gap", "passed"])
    out.attrs["overall_auroc"] = overall
    return out


def score_task(f: dict, rows: pd.DataFrame, members: pd.DataFrame, task: str, model_cfg: dict, s: dict,
               root: Path = ROOT) -> dict:
    """Everything one task's report needs, in memory: the frozen models' recalibrated risks and the rule's flags;
    each model's report with its own frozen operating threshold and table thresholds; the pass criteria of the main
    model; and the subgroups (judged except for diabetes)."""
    y = rows[TARGET].to_numpy()
    rule = f["comparator"]
    main, sec = NAMES["main"], NAMES["secondary"]
    p_main, p_sec = risk(f["main"], rows, root), risk(f["secondary"], rows, root)
    flags = BASELINES[task][rule](rows, model_cfg).to_numpy(dtype=float)
    res = evaluate_task(rows["member_id"], y, {main: p_main, sec: p_sec, rule: flags}, main, rule,
                        f["main"]["operating_threshold"], None, None, s, task,
                        table_thresholds=f["main"]["table_thresholds"])
    res_sec = evaluate_task(rows["member_id"], y, {sec: p_sec, rule: flags}, sec, rule,
                            f["secondary"]["operating_threshold"], None, None, s, task,
                            table_thresholds=f["secondary"]["table_thresholds"])
    groups = subgroup_groups(rows, members, task, s)
    return {"predictions": pd.DataFrame({"member_id": rows["member_id"], "index_time": rows["index_time"], "label": y,
                                         "main": p_main, "secondary": p_sec, "rule": flags}),
            "main": res, "secondary": res_sec,
            "verdict": judge(res["summary"], main, rule, f["main"]["fold_mean_auroc"], s),
            "subgroups": subgroups(groups, y, p_main, f["main"]["operating_threshold"], rows["member_id"], s,
                                   judge=task != "diabetes")}
