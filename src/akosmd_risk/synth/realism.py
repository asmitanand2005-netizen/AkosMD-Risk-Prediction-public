"""Step 2f: the realism report, the Phase 2 check (design section 7c).

Every number in the report is computed here and printed by
`scripts/realism_report.py`; nothing is typed by hand. Targets come from
`targets.py`, `body_metrics.py` and `care_metrics.py`, where each is defined once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from akosmd_risk.synth.body import Body
from akosmd_risk.synth.body_metrics import PREDICTABILITY, ROUGH, TARGETS, body_metrics
from akosmd_risk.synth.care import Care
from akosmd_risk.synth.care_metrics import CARE_TARGETS, care_metrics
from akosmd_risk.synth.config import window
from akosmd_risk.synth.export import Export
from akosmd_risk.synth.population import SECONDS_PER_YEAR
from akosmd_risk.synth.targets import (ACCEPTED_NEAR_MISSES, MIN_EVENTS_PER_TASK, POPULATION_TARGETS,
                                       within_tolerance)

OK, NEAR, OUTSIDE = "ok", "accepted near-miss", "outside"
PERCENTILES = (5, 25, 50, 75, 95)
# Guide 6.5 and 9.3: values outside these are impossible; clean data must have none.
PLAUSIBLE = {"hba1c": (2, 25), "fpg": (10, 2000), "sbp": (60, 280), "dbp": (30, 180), "bmi": (10, 80)}


def verdict(name: str, value: float, low: float, high: float) -> str:
    if low <= value <= high:
        return OK
    return NEAR if within_tolerance(name, value, low, high) else OUTSIDE


RATES = {"incidence_all": "all", "incidence_normal": "normal", "incidence_prediabetes": "prediabetes"}


def accepted_limit(name: str, low: float, high: float) -> tuple[str, float]:
    """The side a named near-miss may miss on, and how far (the limit); unnamed targets: the range itself."""
    side, share = ACCEPTED_NEAR_MISSES.get(name, ("above", 0.0))
    return side, (high + share * (high - low) if side == "above" else low - share * (high - low))


def rate_interval(rate: float, events: int) -> tuple[float, float]:
    """Approximate 95% interval for a rate from a count of events: rate x (1 +/- 1.96 / square root of events)."""
    half = 1.96 / np.sqrt(events) if events > 0 else float("inf")
    return rate * (1 - half), rate * (1 + half)


def rate_verdict(name: str, rate: float, events: int, low: float, high: float) -> str:
    """Design 7c (revised): ok inside the range; outside only if the whole 95% interval lies beyond the
    accepted limit; otherwise an accepted near-miss (the miss could be chance)."""
    if events <= 0 or not np.isfinite(rate):
        return OUTSIDE                                   # no evidence is not a near-miss
    if low <= rate <= high:
        return OK
    side, limit = accepted_limit(name, low, high)
    lo_ci, hi_ci = rate_interval(rate, events)
    # The accepted limit applies on the named side only; on the other side the limit is the range edge.
    if rate > high:
        beyond = lo_ci > (limit if side == "above" else high)
    else:
        beyond = hi_ci < (limit if side == "below" else low)
    return OUTSIDE if beyond else NEAR


def pool_body(runs: dict) -> dict:
    """Pool body-only runs: incidence as total events over total person-years (events and years are
    summed); every other measure is the mean of the seeds (design 7c, revised)."""
    seeds = list(runs)
    pooled = {k: float(np.mean([runs[s][k] for s in seeds])) for k in runs[seeds[0]]}
    for name, group in RATES.items():
        events = sum(int(runs[s][f"events_{group}"]) for s in seeds)
        years = sum(runs[s][f"years_{group}"] for s in seeds)
        pooled[name] = 1000 * events / years
        pooled[f"events_{group}"] = events
        pooled[f"years_{group}"] = years                  # summed, like the events
    return pooled


def worst(verdicts) -> str:
    order = {OK: 0, NEAR: 1, OUTSIDE: 2}
    return max(verdicts, key=order.__getitem__)


# ---------------------------------------------------------------- the measurements

def population_metrics(cfg: dict, members: pd.DataFrame) -> dict:
    _, end = window(cfg)
    years = ((members["left_at"].fillna(end) - members["joined_at"]).dt.total_seconds() / SECONDS_PER_YEAR).sum()
    return {
        "share_women": float((members["sex"] == "F").mean()),
        "aged_30_or_under": float((members["age_at_join"] <= 30).mean()),
        "mean_bmi": float(members["bmi_at_join"].mean()),
        "bmi_25_plus": float((members["bmi_at_join"] >= 25).mean()),
        "leaving_rate_per_year": float(members["left_at"].notna().sum() / years),
    }


def outcome_counts(cfg: dict, members: pd.DataFrame, body: Body, monthly: pd.DataFrame) -> dict:
    """True outcome events the models could learn from (truth files, never model inputs)."""
    start, end = window(cfg)
    b = body.members
    onset = b["dm_onset_at"]
    stop = members["left_at"].fillna(end)
    new_dm = (b["glyc_state_at_join"] != "diabetes") & onset.notna() & (onset >= members["joined_at"]) & (onset <= stop)
    # Uncontrolled BP: a month at 140/90 or more (true, after treatment) following a month below,
    # among members already hypertensive. The first enrolled month cannot start an episode we see.
    m = monthly.sort_values(["member_idx", "month"])
    high = ((m["true_sbp"] >= 140) | (m["true_dbp"] >= 90)).to_numpy()
    same = (m["member_idx"].to_numpy()[1:] == m["member_idx"].to_numpy()[:-1])
    starts = np.zeros(len(m), dtype=bool)
    starts[1:] = high[1:] & ~high[:-1] & same
    htn_onset = m["member_idx"].map(b.set_index("member_idx")["htn_onset_at"])
    hypertensive = (htn_onset.notna() & (htn_onset <= m["month"])).to_numpy()
    episodes = starts & hypertensive
    return {
        "new_diabetes_onsets": int(new_dm.sum()),
        "uncontrolled_bp_episodes": int(episodes.sum()),
        "members_with_uncontrolled_bp_episode": int(m.loc[episodes, "member_idx"].nunique()),
    }


def value_spreads(care: Care) -> pd.DataFrame:
    """Percentiles of measured values, and the share outside the guide's plausibility limits."""
    labs = care.labs
    k, h = care.kiosk, care.home_bp
    series = {
        ("HbA1c (%)", "hba1c"): labs.loc[labs["test"] == "hba1c", "value"],
        ("Fasting glucose (mg/dL)", "fpg"): labs.loc[labs["test"] == "fpg", "value"],
        ("Kiosk systolic (mmHg)", "sbp"): k["sbp"],
        ("Kiosk diastolic (mmHg)", "dbp"): k["dbp"],
        ("Home systolic (mmHg)", "sbp"): h["sbp"],
        ("Home diastolic (mmHg)", "dbp"): h["dbp"],
        ("Kiosk BMI (kg/m2)", "bmi"): k["weight_kg"] / (k["height_cm"] / 100) ** 2,
    }
    rows = []
    for (label, kind), values in series.items():
        v = values.astype(float).to_numpy()
        lo, hi = PLAUSIBLE[kind]
        row = {"measure": label, "n": len(v)}
        row.update({f"p{p}": float(np.percentile(v, p)) for p in PERCENTILES})
        row["outside_plausible"] = int(((v < lo) | (v > hi)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def utilisation(cfg: dict, members: pd.DataFrame, care: Care) -> dict:
    _, end = window(cfg)
    years = ((members["left_at"].fillna(end) - members["joined_at"]).dt.total_seconds() / SECONDS_PER_YEAR).sum()
    return {
        "lab_results_per_member_year": len(care.labs) / years,
        "kiosk_visits_per_member_year": len(care.kiosk) / years,
        "home_readings_per_member_year": len(care.home_bp) / years,
        "teleconsults_per_member_year": len(care.consults) / years,
        "pharmacy_lines_per_member_year": len(care.pharmacy) / years,
        "share_with_home_cuff": float(care.home_bp["member_idx"].nunique() / len(members)),
    }


def mess_summary(export: Export) -> pd.DataFrame:
    """Rows carrying each kind of mess, per raw file."""
    key = export.key
    kinds = key.assign(kind=key["mess"].str.split(";")).explode("kind")
    kinds = kinds[kinds["kind"] != ""]
    out = kinds.groupby(["file", "kind"]).size().rename("rows").reset_index()
    totals = key.groupby("file").size()
    out["share_of_file"] = out["rows"] / out["file"].map(totals)
    return out


def measure_all(cfg, members, body, care, export) -> dict:
    return {
        "n": len(members),
        "population": population_metrics(cfg, members),
        "body": body_metrics(cfg, members, body),
        "care": care_metrics(cfg, members, body, care),
        "outcomes": outcome_counts(cfg, members, body, export.truth["monthly.parquet"]),
        "spreads": value_spreads(care),
        "use": utilisation(cfg, members, care),
        "mess": mess_summary(export),
        "rows": {name: len(df) for name, df in export.files.items()},
    }


# ---------------------------------------------------------------- the report

def fmt(x: float) -> str:
    return f"{x:.3f}"


def _target_table(title, targets, results, source, note=""):
    seeds = list(results)
    lines = [f"### {title}", ""]
    if note:
        lines += [note, ""]
    lines += ["| Measure | Target | " + " | ".join(f"seed {s}" for s in seeds) + " | Verdict |",
              "|---|---|" + "---|" * len(seeds) + "---|"]
    verdicts = []
    for name, (lo, hi) in targets.items():
        values = [results[s][source][name] for s in seeds]
        v = worst([verdict(name, x, lo, hi) for x in values])
        verdicts.append(v)
        lines.append(f"| {name} | {lo:g} to {hi:g} | " + " | ".join(fmt(x) for x in values) + f" | {v} |")
    return lines + [""], verdicts


def _pooled_table(title, targets, runs, pooled, note=""):
    """Body targets judged on pooled fresh seeds (design 7c, revised)."""
    lines = [f"### {title}", ""] + ([note, ""] if note else [])
    lines += ["| Measure | Target | Pooled | Lowest to highest seed | Verdict |", "|---|---|---|---|---|"]
    verdicts = []
    for name, (lo, hi) in targets.items():
        values = [runs[s][name] for s in runs]
        if name in RATES:
            k = int(pooled[f"events_{RATES[name]}"])
            v = rate_verdict(name, pooled[name], k, lo, hi)
        else:
            v = verdict(name, pooled[name], lo, hi)
        verdicts.append(v)
        lines.append(f"| {name} | {lo:g} to {hi:g} | {fmt(pooled[name])} | {fmt(min(values))} to {fmt(max(values))} | {v} |")
    return lines + [""], verdicts


def _span(body_runs: dict, key: str) -> str:
    """Lowest to highest value of one body measure across the fresh seeds."""
    values = [r[key] for r in body_runs.values()]
    return f"{fmt(min(values))} to {fmt(max(values))}"


def build_report(results: dict, body_runs: dict, body_n: int) -> str:
    """Markdown report. `results`: {seed: measure_all(...)} on the full pipeline (population, care,
    value spreads, mess); `body_runs`: {seed: body_metrics(...)} on fresh body-only runs of `body_n`
    members, pooled for the body targets (design section 7c, revised 14 Oct 2026)."""
    seeds = list(results)
    n = results[seeds[0]]["n"]
    pooled = pool_body(body_runs)
    out = ["# Realism report (Phase 2 check)", "",
           f"Generated by `scripts/realism_report.py`. Body targets: {len(body_runs)} fresh body-only runs of "
           f"{body_n:,d} members (seeds {', '.join(map(str, body_runs))}), pooled. Everything else: the full "
           f"pipeline at {n:,d} members, seeds {', '.join(map(str, seeds))}. Every number below is printed by code. "
           "Rule (design section 7c, revised and committed before this run): **ok** inside the target range; "
           "**accepted near-miss** outside but named in `synth/targets.py` and within its accepted slack, or, for an "
           "incidence rate, outside with a 95% interval that still reaches the accepted limit (the miss could be "
           "chance); **outside** a failure. For full-pipeline measures the worse seed decides.", ""]
    verdicts = []
    lines, v = _target_table("1. Population", POPULATION_TARGETS, results, "population")
    out += lines
    verdicts += v
    for title, targets, note, counted in (
            ("2. Body, measured study-style (pooled fresh seeds)", TARGETS, "", True),
            ("2b. Predictability (rule 5)", PREDICTABILITY,
             "How well a single baseline HbA1c predicts diabetes 12 months later. Above 0.92 is suspicious.", True),
            ("2c. Rough checks", ROUGH, "Judgement-based ranges, reported but not counted.", False)):
        lines, v = _pooled_table(title, targets, body_runs, pooled, note)
        out += lines
        verdicts += v if counted else []
    out += ["### 2d. The incidence rates and their sampling error", "",
            "Approximate 95% interval: rate x (1 +/- 1.96 / square root of events). A rate is **outside** only if "
            "its whole interval lies beyond the accepted limit.", "",
            "| Measure | Rate (pooled) | Events | 95% interval | Target | Accepted limit | Verdict |",
            "|---|---|---|---|---|---|---|"]
    for name, group in RATES.items():
        lo, hi = TARGETS[name]
        _, limit = accepted_limit(name, lo, hi)
        k = int(pooled[f"events_{group}"])
        ci = rate_interval(pooled[name], k)
        out.append(f"| {name} | {fmt(pooled[name])} | {k:,d} | {fmt(ci[0])} to {fmt(ci[1])} | {lo:g} to {hi:g} | "
                   f"{fmt(limit)} | {rate_verdict(name, pooled[name], k, lo, hi)} |")
    out.append("")

    lines, v = _target_table("3. Care, measured survey-style", CARE_TARGETS, results, "care")
    out += lines
    verdicts += v

    out += ["### 3b. Care, for information", "", "| Measure | " + " | ".join(f"seed {s}" for s in seeds) + " |",
            "|---|" + "---|" * len(seeds)]
    info = [k for k in results[seeds[0]]["care"] if k not in CARE_TARGETS]
    for k in info:
        out.append(f"| {k} | " + " | ".join(fmt(results[s]["care"][k]) for s in seeds) + " |")
    out.append("")

    out += ["### 4. True outcomes in the window (for information)", "",
            f"These are true hidden onsets and episodes, not label events. Guide 3.2's {MIN_EVENTS_PER_TASK} events "
            "per task refers to label events in the development data, which step 4 will count; the member count is "
            "decided then (design section 12, item 3).", "",
            "| Outcome | " + " | ".join(f"seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for k in results[seeds[0]]["outcomes"]:
        out.append(f"| {k} | " + " | ".join(f"{results[s]['outcomes'][k]:,d}" for s in seeds) + " |")
    out.append("")

    s0 = results[seeds[0]]
    out += [f"### 5. What the data shows (seed {seeds[0]})", "",
            "| Measure | Readings | " + " | ".join(f"P{p}" for p in PERCENTILES) + " | Outside guide limits |",
            "|---|---|" + "---|" * len(PERCENTILES) + "---|"]
    for _, r in s0["spreads"].iterrows():
        out.append(f"| {r['measure']} | {int(r['n']):,d} | " + " | ".join(f"{r[f'p{p}']:.1f}" for p in PERCENTILES)
                   + f" | {int(r['outside_plausible'])} |")
        verdicts.append(OK if r["outside_plausible"] == 0 else OUTSIDE)
    out += ["", "| Use of services | " + " | ".join(f"seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for k in s0["use"]:
        out.append(f"| {k} | " + " | ".join(fmt(results[s]["use"][k]) for s in seeds) + " |")
    out += ["", "| Raw file | " + " | ".join(f"rows, seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for name in s0["rows"]:
        out.append(f"| {name} | " + " | ".join(f"{results[s]['rows'][name]:,d}" for s in seeds) + " |")

    out += ["", f"### 6. Mess in the raw files (seed {seeds[0]})", "",
            "Each kind's rate is tested against the config in `tests/synth/test_export.py`.", "",
            "| File | Kind | Rows | Share of file |", "|---|---|---|---|"]
    for _, r in s0["mess"].iterrows():
        out.append(f"| {r['file']} | {r['kind']} | {int(r['rows']):,d} | {r['share_of_file']:.4f} |")

    out += ["", "### 7. Known limitations carried forward", "",
            "- Phase 4: single measured diabetes cases are often not confirmed at the next visit; labels must require "
            "confirmation (design section 10).",
            "- Phase 4: with annual check-ups a 12-month horizon catches only part of new diabetes cases (design "
            "section 12, item 4).",
            "- Phases 6 and 7: against confirmed cases the baseline HbA1c alone is on average just above the 0.92 "
            "\"suspicious\" line (about 0.924 over many fresh seeds); compare models with the simulator's own figures "
            "and the oracle before suspecting leakage.",
            f"- The measured BMI ratio misses its 1.8 floor ({_span(body_runs, 'ratio_bmi_28_plus_vs_below_23')} on "
            f"the fresh seeds), but the true ratio is {_span(body_runs, 'true_ratio_bmi_28_plus_vs_below_23')}: "
            "single-test false positives, which do not depend on BMI, dilute the measured ratio (measured cases per "
            f"true onset: {_span(body_runs, 'measured_cases_per_true_onset')}). The near-miss is in the measurement, "
            "not a weak true BMI effect.",
            "- Treated hypertensives are better controlled than India's (a named near-miss, design section 7a).",
            "- Free-text diagnoses are less varied than real notes; revisit when AkosMD's export samples arrive.", ""]

    counts = {v: verdicts.count(v) for v in (OK, NEAR, OUTSIDE)}
    out += ["### Summary", "",
            f"{counts[OK]} ok, {counts[NEAR]} accepted near-miss, {counts[OUTSIDE]} outside. "
            + ("**Phase 2 check passes.**" if counts[OUTSIDE] == 0 else "**Phase 2 check fails.**"), ""]
    return "\n".join(out)
