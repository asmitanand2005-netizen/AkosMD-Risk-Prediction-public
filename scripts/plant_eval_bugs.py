"""Step 7a: plant bugs in the evaluation module and check its tests catch every one (tests/evaluation). The runner is
scripts/plant_leakage_bugs.py's.

Usage:  python scripts/plant_eval_bugs.py [--only name1,name2] [--jobs 4]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plant_leakage_bugs import main   # noqa: E402

M = "src/akosmd_risk/evaluation/metrics.py"
B = "src/akosmd_risk/evaluation/bootstrap.py"
R = "src/akosmd_risk/evaluation/report.py"
F = "src/akosmd_risk/evaluation/freeze.py"
U = "src/akosmd_risk/evaluation/unlock.py"
ST = "src/akosmd_risk/evaluation/stress.py"
TS = "scripts/test_side_check.py"

BUGS = {
    "slope read from the intercept": (M, "return float(_logistic_fit(y, logit(p), np.zeros(len(y)))[1])",
                                      "return float(_logistic_fit(y, logit(p), np.zeros(len(y)))[0])"),
    "calibration-in-the-large without the offset": (M, "return float(_logistic_fit(y, None, logit(p))[0])",
                                                    "return float(_logistic_fit(y, None, np.zeros(len(y)))[0])"),
    "observed over expected upside down": (M, '"o_e": y.sum() / p.sum()', '"o_e": p.sum() / y.sum()'),
    "Brier score as absolute error": (M, "np.mean((p - y) ** 2)", "np.mean(np.abs(p - y))"),
    "plain interval instead of Wilson": (M, "    centre = (phat + z * z / (2 * n)) / (1 + z * z / n)", "    centre = phat"),
    "sensitivity threshold rounded down": (M, "k = int(np.ceil(target * y.sum()))", "k = int(np.floor(target * y.sum()))"),
    "threshold flags strictly above": (M, "    flag = p >= t\n    tp, fp = int(", "    flag = p > t\n    tp, fp = int("),
    "share threshold one rank low": (M, "return float(p[max(int(share * len(p)), 1) - 1])",
                                     "return float(p[max(int(share * len(p)), 1)])"),
    "net benefit weight inverted": (M, "n, w = len(y), t / (1 - t)", "n, w = len(y), (1 - t) / t"),
    "treat everyone without its false positives": (M, '"treat_all": prev - (1 - prev) * w', '"treat_all": prev'),
    "useful range ignores treating everyone": (M, 'np.maximum(curve["treat_all"], curve["treat_none"])',
                                               'curve["treat_none"]'),
    "non-event reclassification reversed": (M, '"non_events": float((~a[ne] & b[ne]).mean() - (a[ne] & ~b[ne]).mean())',
                                            '"non_events": float((a[ne] & ~b[ne]).mean() - (~a[ne] & b[ne]).mean())'),
    "rows resampled instead of members": (B, "rows, rng, out = member_rows(member_id),",
                                          "rows, rng, out = member_rows(np.arange(len(y))),"),
    "member rows not grouped": (B, 'order = np.argsort(codes, kind="stable")', "order = np.arange(len(codes))"),
    "one-class resamples kept": (B, "        if len(np.unique(y[idx])) < 2:", "        if False:"),
    "interval at the 5th and 95th percentile": (B, "return float(values.quantile(0.025)), float(values.quantile(0.975))",
                                                "return float(values.quantile(0.05)), float(values.quantile(0.95))"),
    "rule scored with the model's risks": (R, 'out[f"{name}|auroc"] = roc_auc_score(yy, p)',
                                           'out[f"{name}|auroc"] = roc_auc_score(yy, sc[main])'),
    "no convergence check": (M, "        if np.max(np.abs(step)) < 1e-10:\n            return beta\n    return np.full(X.shape[1], np.nan)",
                             "        if np.max(np.abs(step)) < 1e-10:\n            return beta\n    return beta"),
    "ties split by average rank": (M, 'rank(method="first")', 'rank(method="average")'),
    "a tie with treating everyone counted as better": (M, 'better = curve["model"] > np.maximum(',
                                                       'better = curve["model"] >= np.maximum('),
    "zero-event sensitivity target let through": (M, "    if k < 1:\n        raise", "    if False:\n        raise"),
    "a calibration measure left out of the summary": (R, 'MODEL_MEASURES = ("auroc", "auprc", "brier", "cal_slope", "cal_intercept", "o_e")',
                                                      'MODEL_MEASURES = ("auroc", "auprc", "brier", "cal_slope", "o_e")'),
    "NRI against the model at 0.5": (R, "r = metrics.nri(yy, sc[main] >= threshold, sc[rule] >= 0.5)",
                                     "r = metrics.nri(yy, sc[main] >= 0.5, sc[rule] >= 0.5)"),
    "differences not paired": (R, 'out[f"{main} minus {name}|auroc_difference"] = out[f"{main}|auroc"] - out[f"{name}|auroc"]',
                               'out[f"{main} minus {name}|auroc_difference"] = out[f"{main}|auroc"] - 0.5'),
    "useful range bound not marked": (R, 'if hi == last else', 'if False else'),
    "risk band last edge open": (M, "((p < hi) if i < len(edges) - 2 else (p <= hi))", "(p < hi)"),
    "operating rule read the wrong way": (R, '    if "sensitivity" in rule:', '    if "share_flagged" in rule:'),
    "decision curve one threshold short": (R, 'n = int(round((d["to"] - d["from"]) / d["step"])) + 1',
                                           'n = int(round((d["to"] - d["from"]) / d["step"]))'),
    # step 7b: the freeze
    "Platt slope and intercept swapped": (F, "    intercept, slope = _logistic_fit(", "    slope, intercept = _logistic_fit("),
    "Platt without its intercept": (F, 'z = coef["slope"] * logit(p) + coef["intercept"]', 'z = coef["slope"] * logit(p)'),
    "Platt with no answer let through": (F, "    if np.isnan(slope):", "    if False:"),
    "reference pooled instead of the fold mean": (F, "return float(np.mean([roc_auc_score(y[fold == k], p[fold == k]) for k in np.unique(fold)]))",
                                            "return float(roc_auc_score(y, p))"),
    "feature list hashed without its order": (F, 'return text_sha256("\\n".join(cols))', 'return text_sha256("\\n".join(sorted(cols)))'),
    "reload difference not checked": (F, "    if not diff <= tolerance:", "    if False:"),
    "NaN let through the reload check": (F, "    if not diff <= tolerance:", "    if diff > tolerance:"),
    "operating threshold on the raw risks": (F, "t_op = operating_threshold(y, recal, operating_rule)",
                                             "t_op = operating_threshold(y, oof, operating_rule)"),
    "table thresholds on the raw risks": (F, "float(operating_threshold(y, recal, r))", "float(operating_threshold(y, oof, r))"),
    "spread ratio upside down": (F, "return float(np.std(logit(final_risk)) / np.std(logit(oof)))",
                                 "return float(np.std(logit(oof)) / np.std(logit(final_risk)))"),
    "reloaded rows not checked": (F, '    if not (saved["member_id"].equals(rescored["member_id"])', '    if False and not (saved["member_id"].equals(rescored["member_id"])'),
    # step 7c: the single look at the test set
    "a changed plan let through": (U, 'if file_sha256(root / "docs" / "validation_plan_7.md") != signoff["sha256"]["validation_plan"]:',
                                   "if False:"),
    "a changed settings file let through": (U, 'if file_sha256(root / path) != frozen["sha256"][key]:', "if False:"),
    "an earlier unlock ignored": (U, "    if unlock_record.exists():\n        problems.append", "    if False:\n        problems.append"),
    "the unlock record overwritten": (U, "    if path.exists():\n        raise SystemExit", "    if False:\n        raise SystemExit"),
    "a changed feature file let through": (U, 'if file_sha256(feature_file) != f["sha256"]["feature_file"]:', "if False:"),
    "test rows read before the record": (U, '    if not record.exists():\n        raise SystemExit("the unlock must be recorded before a test row',
                                         '    if False:\n        raise SystemExit("the unlock must be recorded before a test row'),
    "a test row without features let through": (U, '    if out[feature_cols].isna().all(axis=1).any():\n        raise ValueError("a test row',
                                                 '    if False:\n        raise ValueError("a test row'),
    "the lock left to after the unlock": (U, "if problem := lock_problem(split, task, s):", "if problem := None:"),
    "missing test rows left to after the unlock": (U, "            if absent:", "            if False:"),
    "a needed column not checked": (U, '"diabetes": ["demo_age", "demo_male", "lab_glucose_tests_n"],', '"diabetes": ["demo_age", "demo_male"],'),
    "uncommitted changes let through": (U, '(["tracked files have changes not committed"] if dirty.stdout.strip() else [])', "[]"),
    "diabetes subgroups judged": (U, 'judge=task != "diabetes")', "judge=True)"),
    "secondary given the main thresholds": (U, 'f["secondary"]["operating_threshold"], None, None, s, task,',
                                            'f["main"]["operating_threshold"], None, None, s, task,'),
    "sex not recorded counted as female": (U, '.fillna("not recorded")', '.fillna("female")'),
    "fixed thresholds ignored": (R, "thresholds = fixed if fixed is not None else", "thresholds = fixed if False else"),
    "development rows taken as test rows": (U, 'rows = split.loc[split["set"] == "test"', 'rows = split.loc[split["set"] != "external"'),
    "test risks without the frozen recalibration": (U, 'return platt_apply(raw_risk(model, rows, root), model["platt"])',
                                                    "return raw_risk(model, rows, root)"),
    "slope judged on its point estimate": (U, 'slope["lo"] <= hi and slope["hi"] >= lo', 'lo <= slope["value"] <= hi'),
    "rule beaten by the point estimate": (U, 'diff["lo"] > 0),', 'diff["value"] > 0),'),
    "subgroups judged from the counts-only line": (U, 'judged = judge and events >= sg["judged_from"]',
                                                   'judged = judge and events >= sg["counts_only_below"]'),
    "sensitivity gap over described groups too": (U, 'j = d[d["status"].isin(["passed", "failed"])]', 'j = d[d["status"] != "counts only"]'),
    "dropped feature's indicator kept": (R, 'return [c for c in cols if c.removesuffix("_missing") not in drop]',
                                         "return [c for c in cols if c not in drop]"),
    # step 7d: the test-side check
    "a failed unlock run let through": (ST, 'if "failed" in record or "passed" not in record:', 'if "passed" not in record:'),
    "a changed plan let through after the unlock": (ST, 'if file_sha256(root / "docs" / "validation_plan_7.md") != record["plan_sha256"]:', "if False:"),
    "changed test predictions let through": (ST, "if not path.exists() or file_sha256(path) != sha:", "if not path.exists():"),
    "latest lab taken among invisible results": (ST, 'seen = visible_rows(pairs[IDS].rename(columns={"index_time": "as_of"}), lab_results)',
                                                 'seen = lab_results.merge(pairs[["member_id"]], on="member_id")'),
    "latest lab per member and not per test": (ST, 'latest = seen.groupby(["member_id", "loinc"], as_index=False)["event_time"].max()',
                                            'latest = seen.sort_values("event_time").drop_duplicates("member_id", keep="last")[["member_id", "loinc", "event_time"]]'),
    "two index dates of a member in one round": (ST, '    if pairs["member_id"].duplicated().any():\n        raise ValueError("one pair',
                                                 '    if False:\n        raise ValueError("one pair'),
    "rounds latest first": (ST, '["index_time"].rank(method="first")', '["index_time"].rank(method="first", ascending=False)'),
    "recomputed rows left in round order": (ST, 'return out.loc[order["index"].to_numpy()].reset_index(drop=True)', "return out"),
    "the round's change ignored": (ST, "t = change(tables, sub) if change else tables", "t = tables"),
    "noise of 1 mmHg": (ST, "rng.normal(0.0, sd, len(out))", "rng.normal(0.0, 1.0, len(out))"),
    "noise written into the test rows": (ST, "    out = rows.copy()\n    for c in columns:", "    out = rows\n    for c in columns:"),
    "raised incidence with the wrong number of non-events": (ST, "n_ne = int(round(len(ev) * (1 - target) / target))",
                                                            "n_ne = int(round(len(ev) / target))"),
    "an impossible event rate let through": (ST, "    if not 0 < target < 1:", "    if False:"),
    "schema limits whatever the unit": (ST, "m is not None and m.unit == e.get(\"unit\") and", "m is not None and"),
    "schema limits for spreads too": (ST, "c.endswith(tuple(suffixes))", "True"),
    "extreme value left marked missing": (ST, '                out[f"{n}_missing"] = 0', "                pass"),
    "risk of events taken over the whole group": (ST, '"risk_events": p[m & (y == 1)].mean()', '"risk_events": p[m].mean()'),
    "a risk at the threshold not a false positive": (ST, "np.flatnonzero((y == 0) & (p >= t))", "np.flatnonzero((y == 0) & (p > t))"),
    "error samples not sorted by risk": (ST, 'return pick[np.argsort(p[pick], kind="stable")]', "return pick"),
    "a changed tolerance let through after the unlock": (ST, '            if file_sha256(root / path) != frozen["sha256"][key]:', "            if False:"),
    "a changed split setting let through after the unlock": (ST, 'if file_sha256(root / "configs" / "splits.yaml") != record["splits_yaml_sha256"]:', "if False:"),
    "test outcomes read before the record": (U, '    if not record.exists():\n        raise SystemExit("the unlock must be recorded before a test outcome',
                                             '    if False:\n        raise SystemExit("the unlock must be recorded before a test outcome'),
    "test outcomes with development rows": (U, 'split.loc[split["set"].eq("test"), list(IDENTIFIERS)]', "split[list(IDENTIFIERS)]"),
    "a value missing on one side let through": (TS, "        if (np.isnan(x) != np.isnan(y)).any():", "        if False:"),
    "stressed features written into the test rows": (TS, "    out = rows.copy()\n    cols = [c for c", "    out = rows\n    cols = [c for c"),
}

if __name__ == "__main__":
    main(bugs=BUGS, tests="tests/evaluation")
