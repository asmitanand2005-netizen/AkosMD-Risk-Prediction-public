"""Step 7c: the single look at the test set (design section 2, J1; the signed plan `docs/validation_plan_7.md`).
Writes docs/study/test_report_7c.md, the test predictions in data/models/ (for step 7d) and the unlock record
configs/unlock_7c.yaml. It runs once: a second run is refused.

In order (`akosmd_risk.evaluation.unlock`):
1. every check that could stop the run, before the unlock: the plan and frozen record as signed, the settings and
   lock files as frozen, the code committed, the cohort and feature files as hashed, the split lock, every test row
   present, the columns the report needs, and the output folders;
2. every saved model reloaded and checked against its saved development predictions;
3. the unlock recorded (with the commit and the hashes), before any test row is read;
4. the test rows scored and the whole report built in memory (`unlock.score_task`): the main model against the rule
   and the secondary model, the secondary model's own report, the pass criteria of the plan, and the subgroups;
   then the predictions, the report and the record are written. If anything fails after step 3, the record says so,
   with the error: the test set counts as opened (the user's decision of 23 Oct 2026: a crash before any result is
   seen may be rerun once with the user's go-ahead, reported as a second opening).
Nothing here is fitted on the test rows.

Usage:  python scripts/evaluate_test.py --cohorts <cohorts> --features <features> --canonical <canonical>
"""
import argparse
import sys
import traceback
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.evaluation import unlock                                            # noqa: E402
from akosmd_risk.evaluation.freeze import file_sha256, matches_saved, predictions_frame   # noqa: E402
from akosmd_risk.evaluation.report import evaluation_settings, num, render_task, table   # noqa: E402
from akosmd_risk.models.data import development_rows, model_settings                 # noqa: E402

FROZEN = ROOT / "configs" / "frozen_7b.yaml"
MODELS = ROOT / "data" / "models"


def check_reload(frozen: dict, args) -> list[str]:
    """Every saved model reproduces its saved development predictions (step 2)."""
    lines = []
    for task, f in frozen["tasks"].items():
        dev = development_rows(task, args.splits, args.cohorts, args.features)
        for role in ("main", "secondary"):
            m = f[role]
            saved = pd.read_parquet(ROOT / m["files"]["dev_predictions"])
            if file_sha256(ROOT / m["files"]["dev_predictions"]) != m["sha256"]["dev_predictions"]:
                raise SystemExit(f"the saved {task} {role} development predictions are not those frozen")
            diff = matches_saved(saved, predictions_frame(dev, unlock.raw_risk(m, dev)))
            lines.append((task, role, m["model"], f"{diff:.1e}"))
    return lines


def subgroup_section(sg: pd.DataFrame, task: str, s: dict) -> list[str]:
    f = lambda x, k=3: "" if pd.isna(x) else f"{x:.{k}f}"   # noqa: E731
    sgs = s["subgroups"]
    rule = (f"Counts only below {sgs['counts_only_below']} events, or when every index date is an event (AUROC is "
            "undefined). " + (f"Judged from {sgs['judged_from']} events (AUROC within {sgs['auroc_within']:g} of overall, "
                               f"observed over expected {sgs['o_e'][0]:g} to {sgs['o_e'][1]:g}); between them, described. "
                               if task != "diabetes" else
                               "Diabetes subgroups are described, not judged, whatever their events (the signed plan; "
                               "the user's reading of 23 Oct 2026). "))
    out = ["### Subgroups (J8)\n",
           f"Overall AUROC {sg.attrs['overall_auroc']:.4f}. {rule}Alert share: the group's share of all flags at the "
           "operating threshold, beside its share of all events (guide 18.4).\n",
           table(["Dimension", "Group", "Index dates", "Events", "AUROC (95% interval)", "Observed over expected",
                  "Sensitivity", "Alert share", "Event share", "Status"],
                 [(r["dimension"], r["group"], num(r["n"]), num(r["events"]),
                   "" if pd.isna(r.get("auroc")) else f"{r['auroc']:.3f} ({r['auroc_lo']:.3f} to {r['auroc_hi']:.3f})",
                   f(r.get("o_e")), f(r.get("sensitivity")), f(r["alert_share"]), f(r["event_share"]), r["status"])
                  for _, r in sg.iterrows()]) + "\n"]
    gaps = sg.attrs["gaps"]
    out.append(("Sensitivity gap between judged groups of one dimension (at most "
                f"{sgs['sensitivity_gap']:g}):\n\n"
                + table(["Dimension", "Groups judged", "Gap", "Passed"],
                        [(r["dimension"], r["groups_judged"], f"{r['sensitivity_gap']:.3f}", "yes" if r["passed"] else "no")
                         for _, r in gaps.iterrows()]) + "\n") if len(gaps) else
               "No dimension has two judged groups, so no sensitivity gap is judged.\n")
    return out


def task_section(task: str, f: dict, r: dict, s: dict) -> list[str]:
    res, verdict = r["main"], r["verdict"]
    passed = bool(verdict["passed"].all())
    y = r["predictions"]["label"]
    out = [f"## {task.capitalize()}\n",
           f"{num(len(y))} test index dates of {num(res['n_members'])} members, {num(res['events'])} events (rate "
           f"{y.mean():.4f}). Test period: {f['test_period']}.\n",
           "### The pass criteria of the signed plan (J7)\n",
           table(["Criterion", "Result", "Pass if", "Passed"],
                 [(v["criterion"], v["result"], v["pass_if"], "yes" if v["passed"] else "no")
                  for _, v in verdict.iterrows()]) + "\n",
           f"**{'Every criterion passed' if passed else 'At least one criterion failed'}** for the {task} main model.\n",
           f"### The main model: {unlock.NAMES['main']}\n"]
    out += render_task(res, "Temporal test")
    out += subgroup_section(r["subgroups"], task, s)
    out.append(f"### The secondary model: {unlock.NAMES['secondary']} (declared in advance; it cannot replace the main "
               "model)\n")
    out += render_task(r["secondary"], "Temporal test")
    return out


def write_record(record: dict) -> None:
    unlock.UNLOCK_RECORD.write_text("# Written by step 7c when the test set was opened; do not edit or delete.\n"
                                    + yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--cohorts", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--canonical", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "study" / "test_report_7c.md")
    args = ap.parse_args(argv)
    frozen = yaml.safe_load(FROZEN.read_text(encoding="utf-8"))
    head, problems = unlock.git_problems()
    problems = unlock.preconditions() + problems
    problems += unlock.data_problems(frozen, args.splits, args.cohorts, args.features, args.canonical)
    for folder in (args.report.parent, MODELS):
        if not folder.is_dir():
            problems.append(f"no folder {folder}")
    if problems:
        raise SystemExit("the test set stays closed: " + "; ".join(problems))
    model_cfg, eval_cfg = model_settings(), evaluation_settings()
    members = pd.read_parquet(args.canonical / "members.parquet", columns=unlock.MEMBER_COLUMNS)
    reload_lines = check_reload(frozen, args)

    unlock.record_unlock({"commit": head, "plan_sha256": file_sha256(ROOT / "docs" / "validation_plan_7.md"),
                          "frozen_record_sha256": file_sha256(FROZEN),
                          "splits_yaml_sha256": file_sha256(ROOT / "configs" / "splits.yaml")})
    record = yaml.safe_load(unlock.UNLOCK_RECORD.read_text(encoding="utf-8"))
    try:
        results = {task: unlock.score_task(f, unlock.test_rows(task, args.splits, args.cohorts, args.features),
                                           members, task, model_cfg, eval_cfg)
                   for task, f in frozen["tasks"].items()}
        out = ["# The single look at the test set (step 7c)\n",
               "Generated by `scripts/evaluate_test.py`; do not edit by hand. The test set was opened once, after the "
               "validation plan (`docs/validation_plan_7.md`) was signed (`configs/validation_signoff.yaml`); the "
               f"unlock is recorded in `configs/unlock_7c.yaml` (commit {head[:12]}). Every model, recalibration and "
               "threshold is the frozen one (`configs/frozen_7b.yaml`); nothing is fitted on the test rows. Intervals: "
               f"member-level bootstrap, {eval_cfg['bootstrap']['n_boot']} resamples (seed "
               f"{eval_cfg['bootstrap']['seed']}).\n",
               "## The frozen models, reloaded\n",
               table(["Task", "Role", "Model", "Largest difference from the saved development predictions"],
                     reload_lines) + "\n"]
        for task, f in frozen["tasks"].items():
            out += task_section(task, f, results[task], eval_cfg)
        for task, r in results.items():
            r["predictions"].to_parquet(MODELS / f"{task}_test_predictions.parquet", index=False)
        args.report.write_text("\n".join(out), encoding="utf-8")
        record |= {"report_sha256": file_sha256(args.report),
                   "passed": {t: bool(r["verdict"]["passed"].all()) for t, r in results.items()},
                   "test_predictions_sha256": {t: file_sha256(MODELS / f"{t}_test_predictions.parquet")
                                               for t in results}}
        write_record(record)
    except BaseException:
        write_record(record | {"failed": traceback.format_exc()})
        raise
    print(f"wrote {args.report}; passed: {record['passed']}")


if __name__ == "__main__":
    main()
