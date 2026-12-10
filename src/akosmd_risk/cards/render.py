"""Step 8c: one model card per task, in the sections of guide Appendix B (design section 8, K9).

`render_card` only assembles: the fixed words come from `configs/model_cards.yaml`, the settings from the frozen
record and the configs, the test-side results are copied cell for cell from the step 7c and 7d reports, the
explanation results from the step 8b report, and the development-row summaries and plots are computed by
scripts/make_model_cards.py and passed in. It types no number itself.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd
import yaml

from akosmd_risk.cards import sources as S
from akosmd_risk.evaluation.report import evaluation_settings, num, table
from akosmd_risk.features.catalogue import load_catalogue
from akosmd_risk.labels import hypertension as H
from akosmd_risk.labels.lists import settings as label_settings
from akosmd_risk.models.data import model_settings


@dataclass
class Computed:
    """What the card script computes from development rows with the committed models."""
    features: list[str]                 # the main model's features, in the model's order
    importance: pd.Series               # mean absolute contribution by feature (recalibrated log-odds)
    groups: pd.Series                   # the same by group
    group_of: dict                      # feature -> group
    dependence: dict = field(default_factory=dict)    # feature -> binned table (plots.binned)
    plots: dict = field(default_factory=dict)         # "summary" or a feature -> path relative to docs/
    curves: dict = field(default_factory=dict)        # feature -> its curve against its declaration (curve_note)


def curve_note(expected: str, share, spline: bool, family: str | None, flag_share: float, percentiles: list) -> str:
    """One sentence under a dependence plot: the declared direction and, for a spline feature with a declared
    direction, the share of its percentile range over which the curve slopes against it (explain/check.against_share).
    `family` is the family the Phase 8 check judges it in (two or more members in the model), else None."""
    if not spline:
        return f"Declared direction: {expected}. Not a spline feature, so no curve is read."
    if share is None:
        return f"Declared direction: {expected}, so there is no direction to read the curve against."
    judged = (f"it is judged only with its family, {family}, so the check reads no curve for it alone" if family
              else "it is judged alone")
    over = " (more than the flag share)" if share > flag_share else ""
    return (f"Declared direction: {expected}. Between percentiles {percentiles[0]} and {percentiles[1]} of its "
            f"development values, the curve slopes against that over a share of {share:.2f}{over}; the Phase 8 "
            f"check flags a share above {flag_share:g} for a feature judged alone, and {judged}.")


@dataclass
class Inputs:
    task: str
    template: dict                      # configs/model_cards.yaml
    frozen: dict                        # configs/frozen_7b.yaml
    signoff: dict
    unlock: dict
    rebuild: dict                       # configs/frozen_rebuild_8.yaml
    report_7c: str
    report_7d: str
    report_8b: str
    horizon_days: int
    min_age: int
    data_start: str
    extract_date: str
    test_from: str
    population: dict                    # configs/splits.yaml `population`
    operating_rule: dict                # configs/evaluation.yaml `operating_threshold[task]`
    logistic: dict                      # configs/models.yaml `logistic`
    n_folds: int                        # configs/models.yaml `folds`
    sensitivity_gap: float              # configs/evaluation.yaml `subgroups`
    rules: dict                         # the label rules' numbers the template's placeholders name
    report_7a: str                      # the development out-of-fold report (step 7a)
    dropped: list[str]                  # catalogue features of the task left out of every model (J3)
    other_features: list[str]           # the task's other catalogue features not in the main model
    computed: Computed
    fingerprints: list[tuple[str, str]]


def model_features(task: str, feature_set: str) -> list[str]:
    """The main model's features in the model's order, from the settings (no model file needed: a saved model
    loads only with the locked library versions): the core set (configs/models.yaml), or every catalogue feature of
    the task but the J3 drop list."""
    if feature_set == "core set":
        return list(model_settings()["logistic"]["core"][task])
    drop = evaluation_settings()["drop_features"]
    return [e["name"] for e in load_catalogue()["features"] if task in e["tasks"] and e["name"] not in drop]


def load_inputs(task: str, computed: Computed, root=S.ROOT) -> Inputs:
    """Everything a card needs besides the development-row summaries, read from the records, reports and configs."""
    def read(name):
        return (root / name).read_text(encoding="utf-8")

    labels, splits, ev = label_settings(), yaml.safe_load(read("configs/splits.yaml")), evaluation_settings()
    horizons = {"diabetes": labels["diabetes"]["window_days"], "hypertension": H.WINDOW_DAYS}
    in_task = [e["name"] for e in load_catalogue()["features"] if task in e["tasks"]]
    rules = {**labels["diabetes"], "min_age_years": labels["min_age_years"], "horizon_days": horizons[task],
             "treated_days": H.TREATED_DAYS, "control_days": H.CONTROL_DAYS, "kiosk_gap_days": H.KIOSK_GAP_DAYS,
             "home_window_days": H.HOME_WINDOW_DAYS, "home_min_sessions": H.HOME_MIN_SESSIONS}
    return Inputs(
        task=task, template=yaml.safe_load(read("configs/model_cards.yaml")), frozen=yaml.safe_load(read(S.FROZEN)),
        signoff=yaml.safe_load(read(S.SIGNOFF)), unlock=yaml.safe_load(read(S.UNLOCK)),
        rebuild=yaml.safe_load(read("configs/frozen_rebuild_8.yaml")), report_7c=read(S.REPORT_7C),
        report_7d=read(S.REPORT_7D), report_8b=read(S.REPORT_8B), horizon_days=horizons[task],
        min_age=labels["min_age_years"], data_start=labels["data_start"][:10],
        extract_date=labels["extract_date"][:10], test_from=splits["test_from"][task][:10],
        population=splits["population"], operating_rule=ev["operating_threshold"][task],
        logistic=model_settings()["logistic"], n_folds=model_settings()["folds"]["n_folds"],
        sensitivity_gap=ev["subgroups"]["sensitivity_gap"], rules=rules, report_7a=read(S.REPORT_7A),
        dropped=[n for n in in_task if n in ev["drop_features"]],
        other_features=[n for n in in_task if n not in computed.features and n not in ev["drop_features"]],
        computed=computed, fingerprints=S.fingerprints(root))


def _rows_of(df: pd.DataFrame, column: str, value: str) -> pd.DataFrame:
    return df[df[column] == value].reset_index(drop=True)


def _test_line(section_7c: str) -> str:
    found = [x for x in section_7c.splitlines() if re.match(r"[\d,]+ test index dates of [\d,]+ members", x)]
    if len(found) != 1:
        raise ValueError("the step 7c report has no single line of test counts for this task")
    return found[0]


def _bullets(items) -> str:
    return "\n".join(f"- {x}" for x in items)


def _names(features: list[str]) -> str:
    return ", ".join(f"`{n}`" for n in features)


def _rule_text(rule: dict) -> str:
    [(kind, value)] = rule.items()
    return {"sensitivity": f"the risk at which development sensitivity is {value:g}",
            "share_flagged": f"the risk above which {value:.0%} of development index dates are flagged"}[kind]


def render_card(x: Inputs) -> str:
    t, f = x.template["tasks"][x.task], x.frozen["tasks"][x.task]
    main, shared = f["main"], x.template["shared"]
    def fill(text: str) -> str:
        return text.format(**x.rules)

    title = fill(t["title"])
    c7 = S.section(x.report_7c, x.task.capitalize())
    main7 = S.before(c7, "### The secondary model")
    d7 = x.report_7d
    e8 = S.section(x.report_8b, x.task.capitalize())
    out = [f"# Model card: {title}\n",
           "Generated by `scripts/make_model_cards.py` from the frozen record, the step 7c, 7d and 8b reports and "
           "`configs/model_cards.yaml`; do not edit by hand. A research prototype on synthetic data: not for use "
           "with real members.\n"]

    # 1. name and version
    rb = x.rebuild["tasks"][x.task]["main"]
    out += ["## Model name and version\n", table(["Item", "Value"], [
        ("Name", f"`{fill(t['name'])}`"), ("Version", x.template["version"]),
        ("Frozen on", x.frozen["frozen_on"]),
        ("Validation plan signed", f"{x.signoff['signed_on']} by {x.signoff['signed_by']}"),
        ("Test set opened (once)", f"{x.unlock['opened_on']} at commit `{x.unlock['commit'][:10]}`"),
        ("Model files", f"rebuilt on {x.rebuild['frozen_on']} with the same settings (`configs/frozen_rebuild_8.yaml`); "
                        f"Platt slope {rb['platt']['slope']:.6f} against the frozen {main['platt']['slope']:.6f}"),
        ("Owner", x.template["owner"])]) + "\n"]

    # 2 and 3. use
    out += ["## Intended use\n", table(["Item", "Value"], [("Decision supported", t["decision"]),
                                                          ("Users", t["users"]),
                                                          ("Setting", "AkosMD teleconsults and care management")]) + "\n",
            "## Out-of-scope uses\n", _bullets(fill(u) for u in shared["out_of_scope"]) + "\n"]

    # 4. target
    out += ["## Target and horizon\n", table(["Item", "Value"], [
        ("Outcome", fill(t["target"])),
        ("Horizon", f"{x.horizon_days} days after the index time, (T, T + {x.horizon_days} days]"),
        ("Index date", fill(t["index_date"])), ("Minimum age", f"{x.min_age} years at the index time")]) + "\n"]

    # 5. data
    pop = x.population
    clients = ", ".join(_rows_of(S.first_table(S.section(main7, "Subgroups (J8)")), "Dimension", "Client")["Group"])
    cities = ", ".join(_rows_of(S.first_table(S.section(main7, "Subgroups (J8)")), "Dimension", "City")["Group"])
    out += ["## Training data\n", table(["Item", "Value"], [
        ("Source", f"synthetic AkosMD-shaped exports: {num(pop['members_per_chunk'] * len(pop['seeds']))} members in "
                   f"{len(pop['seeds'])} independent chunks (seeds {pop['seeds'][0]} to {pop['seeds'][-1]}), through the "
                   "adapter into the canonical tables"),
        ("Data window", f"{x.data_start} to {x.extract_date} (Indian time)"),
        ("Development side", f"{num(f['rows'])} index dates of {num(f['members'])} members, {num(f['events'])} events; "
                             f"index dates before {x.test_from} (Indian time)"),
        ("Test side (held out by member and by time)", _test_line(c7)),
        ("Clients (as in the test subgroup table)", clients), ("Cities (as in the test subgroup table)", cities)])
            + "\n"]

    # 6. features
    cm = x.computed
    out += ["## Features\n",
            f"{len(cm.features)} features in the main model ({main['set']}), {main['columns']} model columns with the "
            "missing indicators. Every feature is computed as of the index time from rows available by then (the "
            "two-timestamp rule).\n",
            table(["Feature", "Group"], [(f"`{n}`", cm.group_of[n]) for n in cm.features]) + "\n",
            "Left out, with the reason:\n",
            _bullets([f"{_names(x.dropped)}: left out of every model, the main and the secondary (J3, "
                      "`configs/evaluation.yaml` `drop_features`: a clock, not a risk factor)."] * bool(x.dropped)
                     + [f"{_names(x.other_features)}: not in the main model's core set, chosen in step 6c; the "
                        "secondary model reads them."] * bool(x.other_features)
                     + ["Every label and cohort column (`src/akosmd_risk/labels/banned.py`): they describe the outcome "
                        "or repeat a cohort decision.",
                        "The client, the city, the member ID and the name: no model reads them."]) + "\n"]

    # 7. model
    lg = x.logistic
    op = main["operating"]
    out += ["## Model\n", table(["Item", "Value"], [
        ("Algorithm", f"{main['model']}, L2 penalty C = {main['C']:g}; continuous features as cubic splines with "
                      f"{lg['n_knots']} knots, clipped at the {lg['clip_quantiles'][0]:.0%} and "
                      f"{lg['clip_quantiles'][1]:.0%} quantiles"),
        ("Calibration", f"Platt recalibration on out-of-fold predictions: slope {main['platt']['slope']:.4f}, "
                        f"intercept {main['platt']['intercept']:.4f}"),
        ("Operating threshold", f"{main['operating_threshold']:.4f}: {_rule_text(x.operating_rule)}"),
        ("At that threshold (development)", f"sensitivity {op['sensitivity']:.3f}, specificity "
                                            f"{op['specificity']:.3f}, PPV {op['ppv']:.3f}, share flagged "
                                            f"{op['flagged']:.3f}"),
        (f"Development AUROC (mean of {x.n_folds} folds)", f"{main['fold_mean_auroc']:.4f}"),
        ("Risk tiers", "none: one threshold (see Limitations)"),
        ("Secondary model", f"{f['secondary']['model']} on every catalogue feature but the J3 drop list, declared in "
                            "advance; it cannot replace the main model")]) + "\n"]

    # 8. performance
    out += ["## Performance\n",
            "The test set was opened once; the tables are copied from `docs/study/test_report_7c.md`.\n",
            "The pass criteria of the signed validation plan:\n",
            S.as_markdown(S.first_table(S.section(c7, "The pass criteria of the signed plan (J7)"))) + "\n",
            "Guide 15.8, the results rows: the test set, and the development rows out of fold (from "
            "`docs/study/evaluation_dev_7a.md`, before step 7b's recalibration, so its calibration slope is the raw "
            "model's):\n",
            S.as_markdown(pd.concat([S.first_table(S.section(main7, "Guide 15.8, the results row")),
                                     S.first_table(S.section(S.section(x.report_7a, x.task.capitalize()),
                                                             "Guide 15.8, the results row"))], ignore_index=True))
            + "\n",
            "With member-level 95% intervals (main model and comparisons):\n",
            S.as_markdown(S.first_table(S.section(main7, "Discrimination, calibration and comparisons, with member-level "
                                                       "95% intervals"))) + "\n",
            "Calibration by tenths of risk:\n",
            S.as_markdown(S.first_table(S.section(main7, "Calibration by tenths of risk"))) + "\n",
            "Thresholds:\n",
            S.as_markdown(S.first_table(S.section(main7, "Thresholds"))) + "\n"]

    # 9. subgroups
    sub = S.section(main7, "Subgroups (J8)")
    subs = S.tables(sub)
    out += ["## Subgroup performance\n", S.paragraph(sub, "Overall AUROC") + "\n", S.as_markdown(subs[0]) + "\n"]
    if len(subs) > 1:
        out += ["Sensitivity gaps between judged groups:\n", S.as_markdown(subs[1]) + "\n"]

    # 10. robustness
    stress = _rows_of(S.first_table(S.section(d7, "2. Stress tests (J9; guide 16.5)")), "Task", x.task)
    incidence = _rows_of(S.first_table(S.section(d7, "Incidence shift")), "Task", x.task)
    extreme_section = S.section(d7, "Extreme inputs and invariance")
    extreme = _rows_of(S.first_table(extreme_section), "Task", x.task)
    out += ["## Robustness\n", "Copied from `docs/study/test_check_7d.md`; only the main model is judged.\n",
            S.as_markdown(stress) + "\n", "Incidence shift (described, not judged):\n", S.as_markdown(incidence) + "\n",
            "Extreme inputs:\n", S.as_markdown(extreme) + "\n", S.paragraph(extreme_section, "Invariance:") + "\n"]

    # explanations (guide 17.1 and the Phase 8 check)
    check = S.first_table(S.section(e8, "The Phase 8 check"))
    judged = _rows_of(check, "Judged", "yes")
    mismatched = judged.loc[judged["Verdict"] == "mismatch", "Unit"].tolist()
    if sorted(mismatched) != sorted(t["mismatch_causes"]):
        raise ValueError(f"the template's mismatch causes {sorted(t['mismatch_causes'])} are not the step 8b "
                         f"report's mismatches {sorted(mismatched)}")
    out += ["## Explanations\n",
            "Exact contributions of the main model (its weights times the centred columns), on the recalibrated "
            "log-odds scale, over the development rows; they describe the model, not the member's biology.\n",
            f"![Mean absolute contribution by feature]({cm.plots['summary']})\n",
            table(["Rank", "Feature", "Group", "Mean absolute contribution"],
                  [(i + 1, f"`{n}`", cm.group_of[n], f"{v:.3f}") for i, (n, v) in enumerate(cm.importance.items())]) + "\n",
            "By group (the contributions of a group's features summed first):\n",
            table(["Group", "Mean absolute contribution"], [(g, f"{v:.3f}") for g, v in cm.groups.items()]) + "\n"]
    for n, bins in cm.dependence.items():
        out += [f"### `{n}`\n", f"![Contribution against {n}]({cm.plots[n]})\n", cm.curves[n] + "\n",
                table(["Bin", "Rows", "From", "To", "Mean value", "Mean contribution"],
                      [(b.bin, num(b.rows), "" if pd.isna(b.low) else f"{b.low:.4g}", "" if pd.isna(b.high) else f"{b.high:.4g}",
                        "" if pd.isna(b.mean_value) else f"{b.mean_value:.4g}", f"{b.mean_contribution:+.3f}")
                       for b in bins.itertuples()]) + "\n"]
    out += ["### The Phase 8 check (clinical sense)\n",
            f"{len(judged)} judged units, {int((judged['Verdict'] == 'pass').sum())} pass, {len(mismatched)} mismatch "
            "(from `docs/study/explanations_8b.md`, which reports every unit).\n",
            S.as_markdown(judged[["Unit", "Expected", "Size", "Direction (development)", "Direction (test)",
                                  "Verdict"]]) + "\n"]
    if mismatched:
        out += ["Causes, shown by code and signed off by the user (`docs/study/mismatch_causes_8b.md`):\n",
                table(["Unit", "Cause"], list(t["mismatch_causes"].items())) + "\n"]
    out += ["### The reference risk shown beside an explanation\n",
            S.as_markdown(S.first_table(S.section(e8, "The reference risk (K8): median development risk by age band "
                                                      "and sex"))) + "\n"]
    samples = re.findall(r"^### (Local explanations of step 7d's review samples.*)$", e8, re.M)
    if len(samples) != 1:
        raise ValueError("the step 8b report has no single heading of local explanations for this task")
    example = S.first_table(S.section(e8, samples[0])).iloc[0]
    out += ["### One explanation as a clinician would see it\n",
            f"The first of step 7d's review samples ({example['Kind']}), from `docs/study/explanations_8b.md`:\n",
            f"- Risk {example['Risk']}; typical for age and sex {example['Typical for age and sex']}; data as of "
            f"{example['Data as of']} (a UTC date; the measurement dates below are Indian days)",
            "", *example["Top factors"].split("<br>"), ""]

    # 11 to 15. limitations, ethics, monitoring, regulatory, history
    failed = [f"Pass criterion not met: {r['Criterion']} ({r['Result']})."
              for _, r in S.first_table(S.section(c7, "The pass criteria of the signed plan (J7)")).iterrows()
              if r["Passed"] != "yes"]
    failed += [f"Stress test failed: {r['Test']} ({r['AUROC as tested']} to {r['AUROC under stress']}, {r['Change']}; "
               f"pass if {r['Pass if']})." for _, r in stress.iterrows() if r["Model"] == main["model"] and r["Passed"] == "no"]
    if len(subs) > 1:
        failed += [f"Sensitivity gap by {r['Dimension']}: {r['Gap']} (at most {x.sensitivity_gap:g} in the plan)."
                   for _, r in subs[1].iterrows() if r["Passed"] == "no"]
    few = subs[0][subs[0]["Status"] == "counts only"]
    limited = ", ".join(f"{r['Dimension'].lower()} {r['Group']} ({r['Events']} event{'' if r['Events'] == '1' else 's'})"
                        for _, r in few.iterrows())
    if mismatched:
        failed += [f"The Phase 8 check's mismatches ({', '.join(mismatched)}; Explanations, above) are to be checked "
                   "again on real data."]
    out += ["## Limitations\n", _bullets(failed + t["readings"] + t["limitations"] + shared["limitations"]
                                         + ([f"Groups with limited evidence (counts only): {limited}."] if limited else [])
                                         + [f"Not done: {n}" for n in shared["not_done"]]) + "\n",
            "## Ethical considerations\n", _bullets(shared["ethics"]) + "\n",
            "## Monitoring\n", shared["monitoring"]["status"] + " What would be monitored:\n",
            _bullets(shared["monitoring"]["would_monitor"]) + "\n",
            "## Regulatory status\n", shared["regulatory"] + "\n",
            "## Change history\n", table(["Version", "Date", "Change"], x.template["change_history"]) + "\n",
            "## Sources\n", "The files this card was built from (a test fails when a committed card no longer matches "
            "them):\n", table(["File", "sha256"], [(f"`{n}`", h) for n, h in x.fingerprints]) + "\n"]
    return "\n".join(out)
