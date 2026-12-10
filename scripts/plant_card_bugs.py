"""Step 8c: plant bugs in the measurement dates and the model cards and check their tests catch every one
(tests/cards and tests/explain). The runner is scripts/plant_leakage_bugs.py's: each bug in its own temporary copy,
the unbugged code first.

Usage:  python scripts/plant_card_bugs.py [--only name1,name2] [--jobs 4]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plant_leakage_bugs import main   # noqa: E402

D = "src/akosmd_risk/explain/dates.py"
R = "src/akosmd_risk/explain/reasons.py"
S = "src/akosmd_risk/cards/sources.py"
P = "src/akosmd_risk/cards/plots.py"
C = "src/akosmd_risk/cards/render.py"

BUGS = {
    # the measurement dates
    "the date is the available time": (D, '        when = asof.last(pairs, rows, "event_time")',
                                       '        when = asof.last(pairs, rows, "available_time")'),
    "the window ignored": (D, '    window = entry["window_days"]', "    window = None"),
    "a date never checked against its value": (D, "        if bad.any():", "        if False:"),
    "a computed value without a date allowed": (D, "            bad = value.notna().to_numpy() & ~dated",
                                                "            bad = np.zeros(len(value), dtype=bool)"),
    "a different value allowed": (D, "(dated & ~np.isclose(seen, value.to_numpy(), equal_nan=True))", "False"),
    "the UTC day shown": (D, '    d = pd.Timestamp(when).tz_convert(label_settings()["timezone"])',
                          '    d = pd.Timestamp(when).tz_convert("UTC")'),
    "BMI dated by its height": (D, '    measure = "weight_kg" if kind == "kiosk_weight" else entry["concept"]',
                                '    measure = "height_cm" if kind == "kiosk_weight" else entry["concept"]'),
    "the date on the next part": (R, "                dated[len(pieces) - 1] = dates[feature]",
                                  "                dated[len(pieces)] = dates[feature]"),
    # the sources
    "the step 7c report not checked": (S, '    if file_sha256(root / REPORT_7C) != unlock["report_sha256"]:', "    if False:"),
    "the signed frozen record not checked": (S, '    if frozen_sha != _yaml(root, SIGNOFF)["sha256"]["frozen_record"]:',
                                             "    if False:"),
    "the frozen lock pins not compared": (S, "                   if now.get(k) != v]", "                   if False]"),
    "a section runs past its end": (S, 'if re.match(r"#{1,%d} " % level, lines[i])), len(lines))',
                                    'if re.match(r"#{1,1} ", lines[i])), len(lines))'),
    "the header row kept as data": (S, "            out.append(pd.DataFrame(cells[2:], columns=cells[0]))",
                                    "            out.append(pd.DataFrame(cells[1:], columns=cells[0]))"),
    # the plots' tables
    "missing rows left out of the table": (P, "    if (~seen).any():", "    if False:"),
    "bins by range instead of quantile": (P, '        key = pd.qcut(v[seen], n_bins, duplicates="drop").cat.codes.reindex(v.index)',
                                       '        key = pd.cut(v[seen], n_bins).cat.codes.reindex(v.index)'),
    "the mean value shown as the contribution": (P, 'mean_value=("v", "mean"), mean_contribution=("c", "mean"))',
                                                 'mean_value=("v", "mean"), mean_contribution=("v", "mean"))'),
    # the cards
    "a failed criterion not listed": (C, '              if r["Passed"] != "yes"]', "              if False]"),
    "another task's stress tests": (C, '    stress = _rows_of(S.first_table(S.section(d7, "2. Stress tests (J9; guide 16.5)")), "Task", x.task)',
                                    '    stress = S.first_table(S.section(d7, "2. Stress tests (J9; guide 16.5)"))'),
    "the secondary model's tables": (C, '    main7 = S.before(c7, "### The secondary model")', "    main7 = c7"),
    "mismatch causes not compared": (C, '    if sorted(mismatched) != sorted(t["mismatch_causes"]):', "    if False:"),
    "the horizons swapped": (C, '    horizons = {"diabetes": labels["diabetes"]["window_days"], "hypertension": H.WINDOW_DAYS}',
                             '    horizons = {"hypertension": labels["diabetes"]["window_days"], "diabetes": H.WINDOW_DAYS}'),
    "no fingerprints": (C, "        computed=computed, fingerprints=S.fingerprints(root))",
                        "        computed=computed, fingerprints=[])"),
    "the operating threshold from the secondary model": (
        C, '        ("Operating threshold", f"{main[\'operating_threshold\']:.4f}: {_rule_text(x.operating_rule)}"),',
        '        ("Operating threshold", f"{f[\'secondary\'][\'operating_threshold\']:.4f}: {_rule_text(x.operating_rule)}"),'),
    # added after the independent review of step 8c
    "frozen model settings not checked": (S, '        if file_sha256(root / name) != frozen["sha256"][key]:', "        if False:"),
    "split settings not checked": (S, '    if file_sha256(root / SPLITS_YAML) != unlock["splits_yaml_sha256"]:', "    if False:"),
    "the development results row of the other task": (
        C, '                                     S.first_table(S.section(S.section(x.report_7a, x.task.capitalize()),',
        '                                     S.first_table(S.section(S.section(x.report_7a, "Hypertension"),'),
    "placeholders left unfilled": (C, "        return text.format(**x.rules)", "        return text"),
    "the J3 feature not listed": (C, '        dropped=[n for n in in_task if n in ev["drop_features"]],', "        dropped=[],"),
    "data as of not labelled UTC": (C, "(a UTC date; the measurement dates below are Indian days)", ""),
    "the folds typed by hand": (C, '        (f"Development AUROC (mean of {x.n_folds} folds)"', '        (f"Development AUROC (mean of 4 folds)"'),
    "the sensitivity gap typed by hand": (C, "(at most {x.sensitivity_gap:g} in the plan)", "(at most 0.2 in the plan)"),
    "eGFR missing reason ignored": (R, '                if why and _is_missing(values.get(why["feature"])):',
                                    "                if False:"),
    "a declared-ambiguous spline called not a spline": (C, "    if not spline:", "    if not spline or share is None:"),
}

if __name__ == "__main__":
    main(bugs=BUGS, tests="tests/cards tests/explain")
