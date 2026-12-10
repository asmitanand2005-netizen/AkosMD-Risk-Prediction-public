"""Step 7a: the standard evaluation report (guide 15.1), assembled from `metrics` and `bootstrap` and rendered as
markdown, so the development report of 7a and the single test report of 7c run the same tested code.

`evaluate_task` computes every piece for one task: the summary with member-level 95% intervals (each score's
discrimination and calibration, the paired differences against the main model, sensitivity, specificity, PPV and
share flagged at the operating threshold, and the NRI against the rule), the threshold table, calibration by tenths
and by risk band, and the decision curve. Thresholds are always passed in or chosen on `fit_y` and `fit_p`, never on
the rows being scored. `render_task` turns the result into the report's markdown.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from akosmd_risk.evaluation import metrics
from akosmd_risk.evaluation.bootstrap import bootstrap, interval

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "evaluation.yaml"

MODEL_MEASURES = ("auroc", "auprc", "brier", "cal_slope", "cal_intercept", "o_e")
THRESHOLD_MEASURES = ("sensitivity", "specificity", "ppv", "flagged")
NAMES = {"auroc": "AUROC", "auprc": "AUPRC", "brier": "Brier score", "cal_slope": "Calibration slope",
         "cal_intercept": "Calibration-in-the-large", "o_e": "Observed over expected events",
         "sensitivity": "Sensitivity at the operating threshold", "specificity": "Specificity at the operating threshold",
         "ppv": "PPV at the operating threshold", "flagged": "Share flagged at the operating threshold",
         "auroc_difference": "AUROC difference (paired)", "nri_events": "NRI, events (sensitivity difference)",
         "nri_non_events": "NRI, non-events (specificity difference)"}


def evaluation_settings(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def without_dropped(cols: list[str], drop: list[str]) -> list[str]:
    """The model's columns less the features J3 drops, with their `_missing` indicators."""
    return [c for c in cols if c.removesuffix("_missing") not in drop]


def operating_threshold(y, p, rule: dict) -> float:
    """J4: the threshold of the task's rule, from the risks it is fitted on (development, never test)."""
    if "sensitivity" in rule:
        return metrics.threshold_for_sensitivity(y, p, rule["sensitivity"])
    return metrics.threshold_for_share(p, rule["share_flagged"])


def is_rule(p) -> bool:
    """A score that is only 0 or 1 is a rule: it has an AUROC but no calibration."""
    return set(np.unique(np.asarray(p, dtype=float))) <= {0.0, 1.0}


def summary(member_id, y, scores: dict, main: str, s: dict, threshold: float | None = None,
            rule: str | None = None) -> pd.DataFrame:
    """Each measure with its point value, member-level 95% interval, and the number of resamples where it could not
    be computed (`missing`; a calibration fit with no answer). Every score is scored on the same resampled members,
    so the differences against `main` are paired. Rows: `score` (a score's name, "main minus other", or
    "main against rule"), `measure`, `value`, `lo`, `hi`, `missing`."""
    y = np.asarray(y)
    scores = {k: np.asarray(v, dtype=float) for k, v in scores.items()}
    rules = {k for k, v in scores.items() if is_rule(v)}

    def stat(yy, sc):
        out = {}
        for name, p in sc.items():
            if name in rules:
                out[f"{name}|auroc"] = roc_auc_score(yy, p)
            else:
                m = metrics.point_metrics(yy, p)
                out.update({f"{name}|{k}": m[k] for k in MODEL_MEASURES})
        for name in sc:
            if name != main:
                out[f"{main} minus {name}|auroc_difference"] = out[f"{main}|auroc"] - out[f"{name}|auroc"]
        if threshold is not None:
            row = metrics.threshold_row(yy, sc[main], threshold)
            out.update({f"{main}|{k}": row[k] for k in THRESHOLD_MEASURES})
            if rule is not None:
                r = metrics.nri(yy, sc[main] >= threshold, sc[rule] >= 0.5)
                out[f"{main} against {rule}|nri_events"] = r["events"]
                out[f"{main} against {rule}|nri_non_events"] = r["non_events"]
        return out

    point = stat(y, scores)
    res = bootstrap(member_id, y, scores, stat, s["bootstrap"]["n_boot"], s["bootstrap"]["seed"])
    rows = []
    for key, value in point.items():
        score, measure = key.split("|")
        lo, hi = interval(res[key])
        rows.append({"score": score, "measure": measure, "value": value, "lo": lo, "hi": hi,
                     "missing": int(res[key].isna().sum())})
    out = pd.DataFrame(rows)
    out.attrs["kept"] = res.attrs["kept"]
    return out


def threshold_table(y, p, fit_y, fit_p, s: dict, fixed: dict | None = None) -> pd.DataFrame:
    """The threshold table (guide 15.3) on (y, p). Each rule's threshold is taken from `fixed` (rule name to risk:
    the frozen thresholds of step 7b, used on the test set) or, without it, chosen on (fit_y, fit_p) (the
    development report of 7a)."""
    from akosmd_risk.evaluation.freeze import table_rules
    rules = table_rules(s)
    thresholds = fixed if fixed is not None else {n: operating_threshold(fit_y, fit_p, r) for n, r in rules.items()}
    if set(thresholds) != set(rules):
        raise ValueError("the fixed thresholds do not match the table's rules")
    return pd.DataFrame([{"rule": name, **metrics.threshold_row(y, p, thresholds[name])} for name in rules])


def decision_thresholds(s: dict, task: str) -> np.ndarray:
    d = s["decision_curve"][task]
    n = int(round((d["to"] - d["from"]) / d["step"])) + 1
    return np.round(d["from"] + d["step"] * np.arange(n), 6)


def useful_range_text(curve: pd.DataFrame) -> str:
    """The range where the model beats both references, in words; an end that is also the end of the thresholds
    tried is only a bound ("at least"), since the benefit may go on beyond it."""
    rng = metrics.useful_range(curve)
    if rng is None:
        return "The model never beats both treating everyone and treating no one at the thresholds tried"
    lo, hi = rng
    first, last = curve["threshold"].min(), curve["threshold"].max()
    start = f"at least from {lo:g} (the lowest tried)" if lo == first else f"from {lo:g}"
    end = f"at least up to {hi:g} (the highest tried)" if hi == last else f"up to {hi:g}"
    return f"The model's net benefit beats treating everyone and treating no one {start} {end}"


def evaluate_task(member_id, y, scores: dict, main: str, rule: str, t_op: float, fit_y, fit_p, s: dict,
                  task: str, table_thresholds: dict | None = None) -> dict:
    """Every piece of one task's report. `scores` holds the main model's risks under `main`, the rule's 0 or 1 flags
    under `rule`, and any other model; `t_op` is the operating threshold, fixed beforehand; `fit_y` and `fit_p` are
    the predictions the table's thresholds are chosen on, unless `table_thresholds` fixes them (step 7c)."""
    y = np.asarray(y)
    p = np.asarray(scores[main], dtype=float)
    flags = np.asarray(scores[rule], dtype=float)
    curve = metrics.decision_curve(y, p, decision_thresholds(s, task))
    return {"summary": summary(member_id, y, scores, main, s, threshold=t_op, rule=rule),
            "threshold_table": threshold_table(y, p, fit_y, fit_p, s, fixed=table_thresholds),
            "operating": metrics.threshold_row(y, p, t_op), "rule_row": metrics.threshold_row(y, flags, 0.5),
            "calibration": metrics.calibration_table(y, p, s["calibration_bins"]),
            "bands": metrics.risk_band_table(y, p, s["risk_bands"][task]),
            "curve": curve, "useful": useful_range_text(curve), "t_op": t_op, "main": main, "rule": rule,
            "n_rows": len(y), "n_members": pd.Series(member_id).nunique(), "events": int(y.sum())}


# ---------------------------------------------------------------- rendering

def num(x) -> str:
    return f"{x:,}"


def fmt(x, d=3) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def guide_row(res: dict, dataset: str) -> tuple:
    """The row of guide 15.8's results table, from the summary."""
    sm = res["summary"].set_index(["score", "measure"])
    au = sm.loc[(res["main"], "auroc")]
    return (dataset, num(res["n_members"]), num(res["events"]),
            f"{au['value']:.3f} ({au['lo']:.3f} to {au['hi']:.3f})", fmt(sm.loc[(res["main"], "auprc"), "value"]),
            fmt(sm.loc[(res["main"], "cal_slope"), "value"], 2), fmt(res["operating"]["sensitivity"]),
            fmt(res["operating"]["ppv"]))


def render_task(res: dict, dataset: str) -> list[str]:
    """The markdown sections of one task's report."""
    y_rate = res["events"] / res["n_rows"]
    rr = res["rule_row"]
    return ["### Guide 15.8, the results row\n",
            table(["Dataset", "Members", "Events", "AUROC (95% CI)", "AUPRC", "Calibration slope",
                   "Sensitivity at the operating threshold", "PPV"], [guide_row(res, dataset)]) + "\n",
            "### Discrimination, calibration and comparisons, with member-level 95% intervals\n",
            table(["Score", "Measure", "Value", "95% interval", "Resamples without an answer"],
                  [(r["score"], NAMES[r["measure"]], fmt(r["value"], 4), f"{fmt(r['lo'], 4)} to {fmt(r['hi'], 4)}",
                    r["missing"]) for _, r in res["summary"].iterrows()]) + "\n",
            f"Resamples kept (both outcomes present): {num(res['summary'].attrs['kept'])}. AUPRC is read against the "
            f"event rate {y_rate:.4f}, its value for a model that knows nothing. The NRI compares the model at the "
            "operating threshold with the rule's flags.\n",
            "### Calibration by tenths of risk\n",
            table(["Tenth", "Index dates", "Mean predicted risk", "Observed rate", "95% interval", "Events"],
                  [(int(r["group"]), num(int(r["n"])), fmt(r["mean_risk"], 4), fmt(r["observed"], 4),
                    f"{fmt(r['observed_lo'], 4)} to {fmt(r['observed_hi'], 4)}", int(r["events"]))
                   for _, r in res["calibration"].iterrows()]) + "\n",
            "### Risk bands: the histogram of risks and calibration in the tail\n",
            table(["Risk band", "Index dates", "Share", "Mean predicted risk", "Observed rate", "95% interval",
                   "Events"],
                  [(f"{r['band_lo']:g} to {r['band_hi']:g}", num(int(r["n"])), fmt(r["share"]),
                    fmt(r["mean_risk"], 4), fmt(r["observed"], 4),
                    f"{fmt(r['observed_lo'], 4)} to {fmt(r['observed_hi'], 4)}", int(r["events"]))
                   for _, r in res["bands"].iterrows()]) + "\n",
            "### Thresholds\n",
            f"Operating threshold: risk {res['t_op']:.4f}, fixed beforehand.\n",
            table(["Rule", "Threshold", "Sensitivity", "Specificity", "PPV", "NPV", "Alerts per 1,000",
                   "Alerts per true case"],
                  [(r["rule"], fmt(r["threshold"], 4), fmt(r["sensitivity"]), fmt(r["specificity"]), fmt(r["ppv"]),
                    fmt(r["npv"]), fmt(r["alerts_per_1000"], 0), fmt(r["alerts_per_true_case"], 1))
                   for _, r in res["threshold_table"].iterrows()]
                  + [(f"Rule: {res['rule']}", "", fmt(rr["sensitivity"]), fmt(rr["specificity"]), fmt(rr["ppv"]),
                      fmt(rr["npv"]), fmt(rr["alerts_per_1000"], 0), fmt(rr["alerts_per_true_case"], 1))]) + "\n",
            "### Decision curve (guide 15.4)\n",
            res["useful"] + ".\n",
            table(["Threshold probability", "Model", "Treat everyone", "Treat no one"],
                  [(f"{r['threshold']:g}", fmt(r["model"], 4), fmt(r["treat_all"], 4), fmt(r["treat_none"], 4))
                   for _, r in res["curve"].iterrows()]) + "\n"]
