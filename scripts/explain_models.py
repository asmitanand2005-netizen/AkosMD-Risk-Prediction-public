"""Step 8b: explain the frozen models and run the Phase 8 check (docs/design/phase8_explanations.md; K1 to K9).

Reads the frozen models (the laptop rebuild of the step 7b freeze, `configs/frozen_rebuild_8.yaml`; nothing is fitted or changed), the development rows and the test rows (already
opened once in step 7c, only read here). Writes `docs/study/explanations_8b.md`:
- the exactness checks: base plus contributions against each model's log-odds, and the slow definition;
- the global ranking of features and groups, with LightGBM's ranking as a rough cross-check (K1);
- the Phase 8 check (K6): every unit's declared and observed direction, size, perturbation and verdict, and the
  mean contribution of rows where each feature was missing against rows where it was measured;
- the reference risk (K8): the median development risk by age band and sex;
- local explanations of step 7d's review samples (K3, K5): each member's top factors as reason texts, the reference
  risk and the "data as of" date (K7).
Every number comes from code.

Usage:  python scripts/explain_models.py --cohorts <cohorts> --features <features> [--splits data/splits]
            [--chunks <seed42> <seed43> ...]   (each chunk folder holds canonical/; for "data as of")
"""
import argparse
import re
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.evaluation.freeze import platt_apply                              # noqa: E402
from akosmd_risk.evaluation.report import evaluation_settings, num, table         # noqa: E402
from akosmd_risk.evaluation.unlock import test_rows                               # noqa: E402
from akosmd_risk.explain import check as K                                        # noqa: E402
from akosmd_risk.explain import contributions as C                                # noqa: E402
from akosmd_risk.explain.dates import DATED, day_text, load_tables, measured_on   # noqa: E402
from akosmd_risk.explain.freshness import available_times, data_as_of, sources_of   # noqa: E402
from akosmd_risk.explain.groups import (grouped, reference_for, reference_risks, settings,   # noqa: E402
                                        top_factors)
from akosmd_risk.explain.reasons import reason_text                               # noqa: E402
from akosmd_risk.models import boosting                                           # noqa: E402
from akosmd_risk.models.data import development_rows                              # noqa: E402

FROZEN = ROOT / "configs" / "frozen_rebuild_8.yaml"   # the models Phase 8 explains (DECISIONS, 2 Nov 2026)
SAMPLES = ROOT / "docs" / "study" / "error_samples_7d.md"


def match_cases(test: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """Each review sample's test row, in the samples' order, with the row's position in `test` as `index`. Step 7d
    wrote each index time as its UTC date (canonical times are UTC), so a case is matched on its member and the UTC
    date of the index time. Every case must match exactly one test row, or this raises: a silently dropped case
    would hide part of the review."""
    day = test["index_time"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d")
    keyed = test[["member_id"]].assign(index_date=day).reset_index()
    if keyed.duplicated(["member_id", "index_date"]).any():
        raise ValueError("two test rows share a member and a UTC index date")
    pick = cases.merge(keyed, on=["member_id", "index_date"], how="left", validate="one_to_one")
    if pick["index"].isna().any():
        lost = pick.loc[pick["index"].isna(), ["member_id", "index_date"]].to_dict("records")
        raise ValueError(f"{len(lost)} review samples have no test row: {lost}")
    return pick.assign(index=pick["index"].astype(int))


def explain_test(saved: dict, dev: pd.DataFrame, test: pd.DataFrame) -> C.Explained:
    """The test rows' contributions, with the development rows as the background (never the test rows' own)."""
    return C.logistic(saved, test, background=dev)


def text_coverage(model_features: list[str], s: dict, task: str) -> list[str]:
    """The model features that neither have a reason-text part nor are listed as left out of the texts."""
    parts = {p[0] for parts in s["reason_texts"].values() for p in parts}
    left_out = set(s.get("left_out_of_reason_texts", {}).get(task, []))
    return [f for f in model_features if f not in parts and f not in left_out]


def fmt_or(value, spec: str, missing: str) -> str:
    """A number in the given format, or the text for a missing one (never "nan")."""
    return missing if pd.isna(value) else format(value, spec)


def review_cases(text: str, task: str) -> pd.DataFrame:
    """The member and index date of each of step 7d's review samples for a task, read from its report."""
    out = []
    for block in re.split(r"\n## ", text)[1:]:
        title = block.splitlines()[0]
        if not title.lower().startswith(task):
            continue
        kind = "false negative" if "negative" in title else "false positive"
        for line in block.splitlines():
            m = re.match(r"\| (AK[0-9A-F]+) \| (\d{4}-\d{2}-\d{2}) \|", line)
            if m:
                out.append({"member_id": m.group(1), "index_date": m.group(2), "kind": kind})
    return pd.DataFrame(out, columns=["member_id", "index_date", "kind"])


def explain_task(task: str, f: dict, s: dict, args) -> tuple[list[str], pd.DataFrame]:
    dev = development_rows(task, args.splits, args.cohorts, args.features)
    test = test_rows(task, args.splits, args.cohorts, args.features)
    saved = joblib.load(ROOT / f["main"]["files"]["model"])
    platt = f["main"]["platt"]
    e_dev = C.logistic(saved, dev)
    e_test = explain_test(saved, dev, test)
    scaled = e_dev.scaled(platt)
    risk_dev = platt_apply(saved["model"].predict_proba(dev[saved["columns"]])[:, 1], platt)
    gb_path = ROOT / f["secondary"]["files"]["model"]
    gb_cols = yaml.safe_load(gb_path.with_suffix(".columns.yaml").read_text(encoding="utf-8"))
    gb = C.lightgbm(lgb.Booster(model_file=str(gb_path)), boosting.features(dev, gb_cols))

    out = [f"## {task.capitalize()}\n"]
    out.append(table(["Exactness check", "Result"], [
        ("Development rows explained", num(len(dev))),
        ("Test rows explained (read only)", num(len(test))),
        ("Largest gap, base plus contributions against the model's log-odds (development)", f"{e_dev.gap():.1e}"),
        ("Largest gap, the same on the test rows", f"{e_test.gap():.1e}"),
        ("Largest gap from the slow definition (20 rows, 200 background rows, every feature)",
         f"{C.brute_force_gap(saved, dev, e_dev):.1e}"),
        ("Largest gap, LightGBM's TreeSHAP values against its log-odds", f"{gb.gap():.1e}"),
        ("Base value as a risk (recalibrated)", f"{1 / (1 + np.exp(-scaled.base)):.5f}"),
        ("Mean and median recalibrated development risk", f"{risk_dev.mean():.5f} and {np.median(risk_dev):.5f}")])
        + "\n")

    imp = C.importance(scaled.contributions)
    gb_rank = {feat: i + 1 for i, feat in enumerate(C.importance(gb.contributions).index)}
    out.append("Features of the main model by mean absolute contribution (recalibrated log-odds; development rows), "
               "with LightGBM's rank as a rough cross-check:\n")
    out.append(table(["Rank", "Feature", "Mean absolute contribution", "Share", "LightGBM rank"],
                     [(i + 1, feat, f"{v:.3f}", f"{v / imp.sum():.3f}", gb_rank.get(feat, "not in it"))
                      for i, (feat, v) in enumerate(imp.items())]) + "\n")
    shared = len(set(imp.head(10).index) & set(C.importance(gb.contributions).head(10).index))
    out.append(f"Top-10 features shared with LightGBM: {shared} of {min(10, len(imp))}.\n")
    g = grouped(scaled.contributions, s["groups"])
    g_imp = C.importance(g)
    out.append("Groups (K4), mean absolute contribution of the group's summed contributions:\n")
    out.append(table(["Group", "Mean absolute contribution"], [(k, f"{v:.3f}") for k, v in g_imp.items()]) + "\n")

    result = K.phase8_check(saved, platt, dev, test, e_dev.contributions, e_test.contributions,
                            s["declarations"][task], s["families"], s)
    unit_rows = result[result["family"] == ""]
    judged = unit_rows[unit_rows["judged"]]
    n_members = int((result["family"] != "").sum())
    out.append(f"### The Phase 8 check\n\n{len(judged)} judged units, {int((judged['verdict'] == 'pass').sum())} "
               f"pass, {int((judged['verdict'] == 'mismatch').sum())} mismatch; {len(unit_rows) - len(judged)} units "
               f"reported only (below the floor of {s['floor']:g}, or declared none or ambiguous). Each family is "
               f"followed by its members, reported one by one and never judged ({n_members} rows, marked \"member "
               "of\"). Directions are the sign of the rank correlation with the feature (a family: with its anchors; "
               "a member: its value against its own contribution), +1 or -1. The clipped share is the share of the "
               "perturbed rows where the frozen clipping changed the moved-up or the moved-down value.\n")
    out.append(table(["Unit", "Expected", "Mechanism in the generator", "Size", "Judged", "Direction (development)",
                      "Direction (test)", "Curve against", "Perturbation", "Clipped share", "Verdict", "Problems"],
                     [(r.unit if not r.family else f"{r.unit} (member of {r.family})", r.expected, r.mechanism,
                       f"{r.size:.3f}", "yes" if r.judged else "no", r.direction_dev, r.direction_test,
                       "" if r.against_share is None or pd.isna(r.against_share) else f"{r.against_share:.2f}",
                       "" if pd.isna(r.perturbation_change) else f"{r.perturbation_change:+.5f}",
                       "" if pd.isna(r.clipped_share) else f"{r.clipped_share:.3f}", r.verdict, r.problems)
                      for r in result.itertuples()]) + "\n")
    mvm = K.missing_vs_measured(e_dev.contributions, dev, platt)
    if len(mvm):
        out.append("Mean contribution (recalibrated) of rows where a feature was missing against rows where it was "
                   "measured (\"no rows\": the feature was never missing, or never measured):\n")
        out.append(table(["Feature", "Missing share", "Mean when missing", "Mean when measured"],
                         [(r.feature, f"{r.missing_share:.3f}", fmt_or(r.mean_when_missing, "+.3f", "no rows"),
                           fmt_or(r.mean_when_measured, "+.3f", "no rows")) for r in mvm.itertuples()]) + "\n")

    bands = evaluation_settings()["subgroups"]["age_bands"]
    ref = reference_risks(risk_dev, dev["demo_age"], dev["demo_male"], bands, s["reference_min_rows"])
    out.append("### The reference risk (K8): median development risk by age band and sex\n")
    out.append(f"A cell with fewer than {s['reference_min_rows']} development rows uses its age band with both "
               "sexes (and a band below that, every row).\n")
    out.append(table(["Age band", "Sex", "Reference risk", "Development rows in the cell", "From"],
                     [(r.age_band, r.sex, f"{r.median_risk:.5f}", num(r.rows), r.source)
                      for r in ref.itertuples()]) + "\n")

    cases = review_cases(SAMPLES.read_text(encoding="utf-8"), task)
    pick = match_cases(test, cases)
    in_model = set(e_dev.contributions.columns)
    uncovered = text_coverage(list(e_dev.contributions.columns), s, task)
    if uncovered:
        raise ValueError(f"model features with no reason-text part and not listed as left out: {uncovered}")
    left_out = s.get("left_out_of_reason_texts", {}).get(task, [])
    if args.chunks:
        times = available_times(args.chunks, pick["member_id"].tolist(), sources_of(list(in_model)))
        as_of = data_as_of(test.loc[pick["index"], ["member_id", "index_time"]].reset_index(drop=True), times)
        dated = [f for f in e_dev.contributions.columns if f in DATED]
        when = measured_on(load_tables(args.chunks, pick["member_id"].tolist()),
                           test.loc[pick["index"]].reset_index(drop=True), dated)
    else:
        as_of = pd.Series(pd.NaT, index=range(len(pick)))
        when = pd.DataFrame(index=range(len(pick)))
    out.append(f"### Local explanations of step 7d's review samples ({len(pick)} of {len(cases)} found)\n")
    out.append("Index dates are UTC dates, as step 7d wrote them. \"Data as of\" is the UTC date of the latest "
               "available time, at or before the index time, among the canonical rows of the sources the model reads "
               "(labs, kiosk vitals, home BP vitals, prescriptions, diagnoses; design section 7)"
               + ("" if args.chunks else "; not computed in this run (no --chunks)") + ". The date after "
               "a latest value is the Indian calendar day it was measured, from the very row the feature read (step "
               "8c; checked against the feature's value). Model features without a "
               f"reason-text part: {', '.join(f'`{x}`' for x in left_out) if left_out else 'none'} (their "
               "contribution still counts in their group's size and direction).\n")
    t_scaled = e_test.scaled(platt)
    tg = grouped(t_scaled.contributions, s["groups"])
    tops = top_factors(tg.loc[pick["index"]], s["top_factors"])
    risk_test = platt_apply(saved["model"].predict_proba(test[saved["columns"]])[:, 1], platt)
    refs = reference_for(ref, test["demo_age"], test["demo_male"], bands)
    rows = []
    for k_case, c in pick.iterrows():
        i = c["index"]
        factors = tops[tops["row"] == i]
        dates = {f: day_text(when.loc[k_case, f]) for f in when.columns}
        texts = [reason_text(r.group, r.direction, test.loc[i], s["reason_texts"], in_model, s["when_none"], dates,
                             s["missing_because"]) for r in factors.itertuples()]
        seen = as_of.iloc[k_case]
        rows.append((c["member_id"], c["index_date"], c["kind"], f"{risk_test[i]:.4f}",
                     fmt_or(refs.loc[i], ".4f", "no reference"),
                     "" if pd.isna(seen) else seen.tz_convert("UTC").strftime("%Y-%m-%d"),
                     "<br>".join(f"{k + 1}. {t}" for k, t in enumerate(texts))))
    out.append(table(["Case", "Index date", "Kind", "Risk", "Typical for age and sex", "Data as of", "Top factors"],
                     rows) + "\n")
    return out, result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--cohorts", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--frozen", type=Path, default=FROZEN)
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "study" / "explanations_8b.md")
    ap.add_argument("--chunks", type=Path, nargs="*", default=[],
                    help="population chunk folders (each with canonical/), for the 'data as of' column")
    args = ap.parse_args(argv)
    frozen = yaml.safe_load(args.frozen.read_text(encoding="utf-8"))
    s = settings()
    out = ["# Explanations and the Phase 8 check (step 8b)\n",
           "Generated by `scripts/explain_models.py`; do not edit by hand. The models frozen in step 7b, nothing "
           "fitted or changed; contributions on the recalibrated log-odds scale; the development rows are the "
           "background; the test rows are only read. Factors are associated with a higher or lower predicted risk; "
           "they do not say what caused it.\n"]
    verdicts = []
    for task, f in frozen["tasks"].items():
        lines, result = explain_task(task, f, s, args)
        out += lines
        units_ = result[result["family"] == ""]
        verdicts.append((task, int(units_["judged"].sum()), int((units_["verdict"] == "mismatch").sum())))
    out.insert(2, table(["Task", "Judged units", "Mismatches"], verdicts) + "\n")
    args.report.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
