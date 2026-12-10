"""Step 7b: the freeze (design sections 3, 5, 6 and 8; J2, J3, J4, J5, J11). Development rows only; the test set stays
locked. For each task:
1. the final models use the settings chosen in steps 6c and 6d (`final_models` in `configs/evaluation.yaml`; design
   sections 3 and 4: not rerun), on the feature sets less the features J3 drops: logistic regression (the main
   model) and LightGBM (the declared secondary, with the mean of its fold refit round counts);
2. `freeze.calibrate` learns from each model's out-of-fold predictions its Platt recalibration (J5), its operating
   threshold and the threshold table's thresholds on the recalibrated risks (J4), and the development reference of
   the pass criteria (the mean of the fold AUROCs, J7);
3. each model is refitted on every development row and saved in `data/models/` with its predictions on the
   development rows and its out-of-fold predictions; it is then reloaded and must reproduce the saved development
   predictions, the check step 7c repeats;
4. hashes are recorded: each saved prediction file, the settings, the lock file, each feature list, and the cohort
   and feature files (read as bytes, so no label is looked at).
Writes `configs/frozen_7b.yaml` (what step 7c reads), `docs/study/freeze_7b.md` and the validation plan
`docs/validation_plan_7.md`, which the user signs before step 7c. It refuses to overwrite an existing freeze unless
`--overwrite` is given: a signed freeze is not redone by accident.

Usage:  python scripts/freeze_models.py --cohorts <cohorts> --features <features> [--overwrite]
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.evaluation import freeze                                             # noqa: E402
from akosmd_risk.evaluation.report import evaluation_settings, num, table, without_dropped   # noqa: E402
from akosmd_risk.models import boosting, logistic                                     # noqa: E402
from akosmd_risk.models.baselines import BASELINES                                    # noqa: E402
from akosmd_risk.models.data import development_rows, model_settings                  # noqa: E402
from akosmd_risk.models.folds import assign_folds                                     # noqa: E402
from akosmd_risk.splits import period_start, split_settings                           # noqa: E402

MODELS = ROOT / "data" / "models"
FROZEN = ROOT / "configs" / "frozen_7b.yaml"
PLAN = ROOT / "docs" / "validation_plan_7.md"


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def feature_sets(dev: pd.DataFrame, model_cfg: dict, task: str, drop: list[str]) -> dict:
    """The two candidate feature sets of steps 6c and 6d, less the features J3 drops."""
    return {"all features": without_dropped(logistic.feature_columns(dev), drop),
            "core set": without_dropped(logistic.core_columns(dev, model_cfg["logistic"]["core"][task]), drop)}


def freeze_model(*, stem: str, dev, fold, cols, oof, final_risk, save, reload, eval_cfg, task, settings) -> dict:
    """Calibrate on the out-of-fold predictions, save the model and both prediction files, reload the model and
    check it reproduces its saved development predictions, and return the frozen record."""
    learnt = freeze.calibrate(dev["label"].to_numpy(), oof, fold, eval_cfg["operating_threshold"][task],
                              freeze.table_rules(eval_cfg))
    model_path = save(MODELS / stem)
    dev_file, oof_file = MODELS / f"{stem}_dev.parquet", MODELS / f"{stem}_oof.parquet"
    freeze.predictions_frame(dev, final_risk).to_parquet(dev_file, index=False)
    freeze.predictions_frame(dev, oof).to_parquet(oof_file, index=False)
    freeze.matches_saved(pd.read_parquet(dev_file), freeze.predictions_frame(dev, reload(model_path)))
    return {**settings, "columns": len(cols), "feature_list_sha256": freeze.feature_list_hash(cols), **learnt,
            "final_to_oof_logit_spread": freeze.logit_spread_ratio(final_risk, oof),
            "files": {"model": rel(model_path), "dev_predictions": rel(dev_file), "oof_predictions": rel(oof_file)},
            "sha256": {"dev_predictions": freeze.file_sha256(dev_file), "oof_predictions": freeze.file_sha256(oof_file)}}


def freeze_task(task, args, model_cfg, eval_cfg) -> dict:
    dev = development_rows(task, args.splits, args.cohorts, args.features)
    fold = assign_folds(dev, model_cfg["folds"]["n_folds"], model_cfg["folds"]["seed"])
    sets = feature_sets(dev, model_cfg, task, eval_cfg["drop_features"])
    final = eval_cfg["final_models"][task]
    out = {"rows": len(dev), "members": int(dev["member_id"].nunique()), "events": int(dev["label"].sum())}

    lr_set = final["logistic"]
    cols, C = sets[lr_set["set"]], float(lr_set["C"])
    oof = logistic.out_of_fold(dev, cols, fold, C, model_cfg).to_numpy()
    lr = logistic.make_model(C, model_cfg).fit(dev[cols], dev["label"])

    def save_lr(stem):
        joblib.dump({"model": lr, "columns": cols}, stem.with_suffix(".joblib"))
        return stem.with_suffix(".joblib")

    def reload_lr(path):
        saved = joblib.load(path)
        return saved["model"].predict_proba(dev[saved["columns"]])[:, 1]

    out["main"] = freeze_model(stem=f"{task}_logistic_regression", dev=dev, fold=fold, cols=cols, oof=oof,
                               final_risk=lr.predict_proba(dev[cols])[:, 1], save=save_lr, reload=reload_lr,
                               eval_cfg=eval_cfg, task=task,
                               settings={"model": "logistic regression", "set": lr_set["set"], "C": C})

    gb_set = final["lightgbm"]
    gcols = sets[gb_set["set"]]
    params = boosting.params_for(model_cfg, task, gcols, gb_set["num_leaves"], gb_set["min_child_samples"])
    goof = boosting.out_of_fold(dev, gcols, fold, params, model_cfg)
    rounds = boosting.final_rounds(goof.attrs["rounds"])
    booster = boosting.fit_final(dev, gcols, params, rounds)

    def save_gb(stem):
        booster.save_model(str(stem.with_suffix(".txt")))
        stem.with_suffix(".columns.yaml").write_text(yaml.safe_dump(gcols), encoding="utf-8")
        return stem.with_suffix(".txt")

    def reload_gb(path):
        columns = yaml.safe_load(path.with_suffix(".columns.yaml").read_text(encoding="utf-8"))
        return lgb.Booster(model_file=str(path)).predict(boosting.features(dev, columns))

    out["secondary"] = freeze_model(stem=f"{task}_lightgbm", dev=dev, fold=fold, cols=gcols, oof=goof.to_numpy(),
                                    final_risk=booster.predict(boosting.features(dev, gcols)), save=save_gb,
                                    reload=reload_gb, eval_cfg=eval_cfg, task=task,
                                    settings={"model": "lightgbm", "set": gb_set["set"],
                                              "num_leaves": gb_set["num_leaves"],
                                              "min_child_samples": gb_set["min_child_samples"], "rounds": rounds,
                                              "fold_rounds": [int(r) for r in goof.attrs["rounds"]]})
    out["comparator"] = eval_cfg["comparator"][task]
    out["sha256"] = {"cohort_file": freeze.file_sha256(Path(args.cohorts) / f"{task}_cohort.parquet"),
                     "feature_file": freeze.file_sha256(Path(args.features) / f"{task}_features.parquet")}
    start = period_start(task, split_settings()).tz_convert("Asia/Kolkata")
    out["test_period"] = f"index dates from {start:%d %b %Y} (Indian time)"
    return out


def settings_text(m: dict) -> str:
    if m["model"] == "logistic regression":
        return f"{m['set']}, C = {m['C']:g}"
    return (f"{m['set']}, {m['num_leaves']} leaves, at least {m['min_child_samples']} rows per leaf, {m['rounds']} "
            "rounds")


def report(frozen: dict) -> list[str]:
    out = ["# The freeze (step 7b)\n",
           "Generated by `scripts/freeze_models.py`; do not edit by hand. Development rows only (the test set stays "
           f"locked). Frozen on {frozen['frozen_on']}; the record step 7c reads is `configs/frozen_7b.yaml`. The "
           "settings are those chosen in steps 6c and 6d (not rerun; design sections 3 and 4), on the feature sets "
           "less `demo_observable_days` (J3).\n"]
    for task, f in frozen["tasks"].items():
        out.append(f"## {task.capitalize()}\n")
        out.append(f"{num(f['rows'])} development index dates of {num(f['members'])} members, {num(f['events'])} "
                   f"events. Comparator: the rule \"{f['comparator']}\".\n")
        rows = []
        for role in ("main", "secondary"):
            m = f[role]
            rows.append((f"{role}: {m['model']}", settings_text(m), m["columns"], f"{m['fold_mean_auroc']:.4f}",
                         f"{m['platt']['slope']:.3f}, {m['platt']['intercept']:+.3f}",
                         f"{m['final_to_oof_logit_spread']:.3f}", f"{m['operating_threshold']:.4f}",
                         f"{m['operating']['sensitivity']:.3f}", f"{m['operating']['flagged']:.3f}",
                         f"{m['operating']['ppv']:.3f}"))
        out.append(table(["Model", "Settings", "Columns", "Fold-mean AUROC (J7 reference)", "Platt slope, intercept",
                          "Final over out-of-fold logit spread", "Operating threshold", "Sensitivity",
                          "Share flagged", "PPV"], rows) + "\n")
        out.append("Threshold table (risks on the recalibrated out-of-fold predictions):\n")
        out.append(table(["Rule", "Main model", "Secondary model"],
                         [(name, f"{t:.4f}", f"{f['secondary']['table_thresholds'][name]:.4f}")
                          for name, t in f["main"]["table_thresholds"].items()]) + "\n")
    out.append("Sensitivity, share flagged and PPV are at the operating threshold on the recalibrated out-of-fold "
               "predictions, so the task's rule is met by construction here; the test set shows what they become. A "
               "logit spread near 1 means the final model's risks are spread like the out-of-fold ones the "
               "recalibration was fitted on, so the recalibration carries over. Every saved model was reloaded and "
               "reproduced its saved development predictions.\n")
    return out


def plan(frozen: dict, eval_cfg: dict) -> list[str]:
    pc, sg, st = eval_cfg["pass_criteria"], eval_cfg["subgroups"], eval_cfg["stress"]
    tasks = frozen["tasks"]
    bands = ", ".join(f"{a} to {b - 1}" if b < 200 else f"{a} and over" for a, b in sg["age_bands"])
    out = ["# Validation plan for the single look at the test set (step 7b; guide 16.2 and Appendix D)\n",
           f"Generated by `scripts/freeze_models.py` on {frozen['frozen_on']}; do not edit by hand. Written before the "
           "test set is opened. Design: `docs/design/phase7_evaluation.md` (J1 to J11, signed off 23 Oct 2026). Frozen "
           "record: `configs/frozen_7b.yaml`.\n",
           "## Objective\n",
           "Does each task's main model, frozen on development data, keep its discrimination and calibration on later "
           "members it has never seen (the temporal test set of step 6a), and does it beat the clinical rule?\n",
           "## Models and versions\n",
           table(["Task", "Role", "Model", "Settings", "Columns", "Platt slope, intercept",
                  "Feature list (SHA-256, first 16)", "Saved development predictions (SHA-256, first 16)"],
                 [(task, role, f[role]["model"], settings_text(f[role]), f[role]["columns"],
                   f"{f[role]['platt']['slope']:.3f}, {f[role]['platt']['intercept']:+.3f}",
                   f[role]["feature_list_sha256"][:16], f[role]["sha256"]["dev_predictions"][:16])
                  for task, f in tasks.items() for role in ("main", "secondary")]) + "\n",
           f"Settings files (SHA-256, first 16): `configs/models.yaml` {frozen['sha256']['models_yaml'][:16]}, "
           f"`configs/evaluation.yaml` {frozen['sha256']['evaluation_yaml'][:16]}, `requirements-lock.txt` "
           f"{frozen['sha256']['requirements_lock'][:16]}. Step 7c loads each saved model, rescores the development "
           f"rows and stops unless every prediction is within {freeze.TOLERANCE:g} of the saved one.\n",
           "## Datasets\n",
           table(["Task", "Test period", "Cohort file (SHA-256, first 16)", "Feature file (SHA-256, first 16)"],
                 [(task, f["test_period"], f["sha256"]["cohort_file"][:16], f["sha256"]["feature_file"][:16])
                  for task, f in tasks.items()]) + "\n",
           "The test rows are the split of step 6a (lock in `configs/splits.yaml`, covering members and index times). "
           "No held-out client (G4).\n",
           "## Primary metric and pass criteria (J7)\n",
           "The primary metric is the main model's test AUROC. Each criterion is judged on its point estimate except "
           "the calibration slope, judged on its 95% interval:\n",
           table(["Criterion", "Pass"],
                 [("Discrimination holds", f"Test AUROC no more than {pc['auroc_drop']:g} below the fold-mean development "
                   "AUROC: " + ", ".join(f"{t} {f['main']['fold_mean_auroc']:.4f}" for t, f in tasks.items())),
                  ("Beats the rule", "The paired bootstrap interval of the AUROC difference lies above 0"),
                  ("Calibration slope", f"Its 95% interval overlaps {pc['cal_slope'][0]:g} to {pc['cal_slope'][1]:g}, "
                   "after the frozen Platt recalibration"),
                  ("Observed over expected", f"{pc['o_e'][0]:g} to {pc['o_e'][1]:g}, after the frozen recalibration")])
           + "\n",
           "## Secondary metrics, thresholds and comparator\n",
           "AUPRC beside the event rate, Brier score, calibration-in-the-large, calibration by tenths and by risk band, "
           "the threshold table, the decision curve, the NRI against the rule; every measure with a member-level "
           f"bootstrap interval ({eval_cfg['bootstrap']['n_boot']} resamples, seed {eval_cfg['bootstrap']['seed']}). "
           "Thresholds, fixed as risks on the recalibrated development out-of-fold predictions (J4):\n"]
    rows = []
    for task, f in tasks.items():
        rule = ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in eval_cfg["operating_threshold"][task].items())
        rows.append((task, f"operating ({rule})", f"{f['main']['operating_threshold']:.4f}",
                     f"{f['secondary']['operating_threshold']:.4f}"))
        rows += [(task, name, f"{t:.4f}", f"{f['secondary']['table_thresholds'][name]:.4f}")
                 for name, t in f["main"]["table_thresholds"].items()]
    out.append(table(["Task", "Threshold", "Main model", "Secondary model"], rows) + "\n")
    out.append("Comparators: " + "; ".join(f"{task}, the rule \"{f['comparator']}\"" for task, f in tasks.items())
               + ". The secondary model (LightGBM) is scored beside the main model and cannot replace it after the "
               "unlock.\n")
    out.append("## Subgroups and their criteria (J8; guide 18.3)\n")
    out.append(f"Age bands ({bands}), sex, corporate client, city, and data volume (diabetes: glucose tests before T; "
               f"hypertension: home BP in the last 90 days). Groups with fewer than {sg['counts_only_below']} test events "
               f"show counts only. Groups with at least {sg['judged_from']} test events are judged: AUROC within "
               f"{sg['auroc_within']:g} of the overall AUROC, observed over expected {sg['o_e'][0]:g} to {sg['o_e'][1]:g}, "
               f"and a sensitivity gap of at most {sg['sensitivity_gap']:g} between two groups of one dimension. No "
               f"diabetes subgroup is expected to reach {sg['judged_from']} test events "
               "(`docs/study/evaluation_options_7.md`), so diabetes subgroups are described, not judged.\n")
    out.append("## Stress tests and the too-good investigation (J9, J10)\n")
    out.append(f"The most recent lab result removed and the features recomputed: AUROC drop under "
               f"{st['missing_latest_lab_auroc_drop']:g}. Gaussian noise of {st['bp_noise_mmhg']:g} mmHg on the BP value "
               f"features: AUROC change under {st['bp_noise_auroc_change']:g}. Incidence resampled to "
               + " and ".join(f"{x:g} times" for x in st["incidence_factors"]) + " the event rate, and every lab "
               "missing: described. Extreme inputs: no error, risks between 0 and 1. After the unlock: where the "
               f"missed events sit, the truth comparison on test labels, and {st['error_samples']} false negatives and "
               f"{st['error_samples']} false positives per task for review. The development side is done: "
               "`docs/study/too_good_dev_7b.md`.\n")
    out.append("## Missing data and exclusions\n")
    out.append("Missing values: filled by the training median with an indicator (logistic regression) or left to the "
               "model (LightGBM). No test row is dropped. Cohort exclusions are those of Phase 4.\n")
    out.append("## Deviations\n")
    out.append("Any change to a model, threshold or recalibration after the unlock is reported as a second use of the "
               "test set (guide 16.3). Known deviation from guide 15.6: no smoothed (LOESS) calibration curve.\n")
    out.append("## Sign-off\n")
    out.append(table(["Role", "Name", "Date"],
                     [("Clinical lead and ML lead (the user stands in)", "", ""),
                      ("Independent review agent (step 7b review)", "", "")]) + "\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--cohorts", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "study" / "freeze_7b.md")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing freeze (never after the plan is signed)")
    args = ap.parse_args(argv)
    if FROZEN.exists() and not args.overwrite:
        raise SystemExit(f"{rel(FROZEN)} exists: a freeze is not redone by accident (pass --overwrite only before the "
                         "validation plan is signed)")
    model_cfg, eval_cfg = model_settings(), evaluation_settings()
    MODELS.mkdir(parents=True, exist_ok=True)
    frozen = {"frozen_on": dt.date.today().isoformat(),
              "sha256": {"models_yaml": freeze.file_sha256(ROOT / "configs" / "models.yaml"),
                         "evaluation_yaml": freeze.file_sha256(ROOT / "configs" / "evaluation.yaml"),
                         "requirements_lock": freeze.file_sha256(ROOT / "requirements-lock.txt")},
              "tasks": {task: freeze_task(task, args, model_cfg, eval_cfg) for task in BASELINES}}
    FROZEN.write_text("# Written by scripts/freeze_models.py (step 7b); do not edit by hand. Step 7c reads it.\n"
                      + yaml.safe_dump(frozen, sort_keys=False), encoding="utf-8")
    args.report.write_text("\n".join(report(frozen)), encoding="utf-8")
    PLAN.write_text("\n".join(plan(frozen, eval_cfg)), encoding="utf-8")
    print(f"wrote {rel(FROZEN)}, {rel(args.report)} and {rel(PLAN)}")


if __name__ == "__main__":
    main()
