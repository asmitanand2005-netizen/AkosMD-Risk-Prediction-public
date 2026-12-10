"""Steps 5b to 5e: plant bugs in the as-of engine and the feature families, and check the feature tests catch them (the runner of
scripts/plant_leakage_bugs.py, with this step's list). Each bug runs in its own temporary copy.

Usage:  python scripts/plant_asof_bugs.py [--only name1,name2] [--jobs 4]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plant_leakage_bugs import main   # noqa: E402

A = "src/akosmd_risk/features/asof.py"
B = "src/akosmd_risk/labels/bp.py"
C = "src/akosmd_risk/features/catalogue.py"
F = "configs/features.yaml"
H = "src/akosmd_risk/labels/hypertension.py"
L = "src/akosmd_risk/features/labs.py"
M = "src/akosmd_risk/features/meds.py"
V = "src/akosmd_risk/features/vitals.py"

BUGS = {
    # the author's list
    "visible by event_time": (A, 'keep = (j["available_time"] <= j["as_of"]) & (j["event_time"] <= j["as_of"])',
                              'keep = (j["event_time"] <= j["as_of"])'),
    "open window start": (A, 'keep &= j["event_time"] >= j["as_of"] - window_days * DAY', 'keep &= j["event_time"] > j["as_of"] - window_days * DAY'),
    "window on available_time": (A, 'keep &= j["event_time"] >= j["as_of"] - window_days * DAY',
                                 'keep &= j["available_time"] >= j["as_of"] - window_days * DAY'),
    "gap ignored": (A, 'return pairs.assign(as_of=pairs["index_time"] - gap_days * DAY)', 'return pairs.assign(as_of=pairs["index_time"])'),
    "every version counted": (A, '    return rows.drop_duplicates(["q", "event_time"], keep="last").reset_index(drop=True)',
                              '    return rows.reset_index(drop=True)'),
    "first version kept": (A, '    return rows.drop_duplicates(["q", "event_time"], keep="last").reset_index(drop=True)',
                           '    return rows.drop_duplicates(["q", "event_time"], keep="first").reset_index(drop=True)'),
    "sessions from all readings": (A, '    seen = visible_rows(pairs, home, window_days)',
                                   '    seen = visible_rows(pairs.assign(as_of=pairs["as_of"] + DAY), home, window_days)'),
    "manual kept": (A, '    if not include_manual:\n        home = home[home["entry_mode"] != "manual"]\n    seen', '    seen'),
    "last by available time": (A, 'r = rows.sort_values(["q", "event_time", "available_time"]).drop_duplicates("q", keep="last")',
                               'r = rows.sort_values(["q", "available_time"]).drop_duplicates("q", keep="last")'),
    "count missing when none": (A, 'return _per_pair(pairs, rows.groupby("q").size()).fillna(0).astype(int)',
                                'return _per_pair(pairs, rows.groupby("q").size())'),
    "no span check": (A, 'ok = (g.size() >= min_points) & (span >= min_span_days)', 'ok = (g.size() >= min_points)'),
    "slope per day": (A, 'years = (good["event_time"] - good.groupby("q")["event_time"].transform("min")) / DAY / YEAR_DAYS',
                      'years = (good["event_time"] - good.groupby("q")["event_time"].transform("min")) / DAY'),
    "population sd": (A, 'return _per_pair(pairs, good.groupby("q")[column].std(ddof=1))', 'return _per_pair(pairs, good.groupby("q")[column].std(ddof=0))'),
    "never-missing features get indicators": (A, '        if name not in never_missing:', '        if True:'),
    "left_at allowed": (A, '    if column == "left_at":\n        raise', '    if column == "never":\n        raise'),
    "label passed through": (A, '    pairs = cohort[["member_id", "index_time"]].reset_index(drop=True)', '    pairs = cohort.reset_index(drop=True)'),
    "missing index time allowed": (A, '    if pairs["index_time"].isna().any():\n        raise', '    if False:\n        raise'),
    # the reviewer's list
    "sessions grouped by member": (A, 'return home_sessions(seen, group="q")', 'return home_sessions(seen, group="member_id")'),
    "sessions built before the window cut": (A, '    seen = visible_rows(pairs, home, window_days)\n    return home_sessions(seen, group="q")',
                                             '    seen = visible_rows(pairs, home, None)\n    out = home_sessions(seen, group="q")\n'
                                             '    if window_days is None:\n        return out\n'
                                             '    return out[out["start_time"] >= out["q"].map(pairs["as_of"]) - pd.Timedelta(days=window_days)]'),
    "days_since to the index time": (A, 'end = pairs["as_of"] if to is None', 'end = pairs["index_time"] if to is None'),
    "pairs keep the cohort index": (A, '    pairs = cohort[["member_id", "index_time"]].reset_index(drop=True)', '    pairs = cohort[["member_id", "index_time"]]'),
    "member values unaligned": (A, '    values = members.set_index("member_id")[column].reindex(pairs["member_id"].to_numpy())',
                                '    values = members.set_index("member_id")[column].sort_index().iloc[:len(pairs)]'),
    "versions ordered without release time": (A, '    rows = rows.sort_values(["q", "event_time", "available_time"])\n    return',
                                              '    rows = rows.sort_values(["q", "event_time"])\n    return'),
    "no window means an empty window": (A, '    if window_days is not None:\n        keep &=', '    if True:\n        window_days = window_days or 0\n        keep &='),
    "negative windows allowed": (C, 'e[f] >= 0', 'e[f] >= -1e9'),
    "duplicate names allowed": (C, 'if len(names) != len(set(names)):', 'if False:'),
    "no catalogue version needed": (C, '    if "catalogue_version" not in cat:', '    if False:'),
    "build_features drops the gap": (C, 'pairs = pairs_from(cohort, gap_days)', 'pairs = pairs_from(cohort, 0)'),
    "calculators see the index time": (C, 'seen = pairs[["member_id", "as_of"]]', 'seen = pairs[["member_id", "index_time", "as_of"]]'),
    "calculators see left_at": (C, '"members": tables["members"].drop(columns=["left_at"])', '"members": tables["members"]'),
    "orphan calculators allowed": (C, '    if orphans:\n        raise', '    if False:\n        raise'),
    "orphan check only without a catalogue": (C, '    if orphans:\n        raise', '    if catalogue is None and orphans:\n        raise'),
    "misaligned values allowed": (C, '        if not v.index.equals(pairs.index):', '        if False:'),
    "never_missing not enforced": (C, '        if e.get("never_missing") and v.isna().any():', '        if False:'),
    "tie rule removed": (H, 'X = latest_synced(kiosk[kiosk["available_time"] <= extract], ["member_id", "available_time"])',
                         'X = kiosk[kiosk["available_time"] <= extract]'),
    # step 5c: the lab features
    "lab rows without versions": (L, '    return asof.lab_samples(pairs, tables["lab_results"], loinc, window_days)',
                                  '    rows = tables["lab_results"]\n    rows = rows[rows["loinc"] == loinc]\n'
                                  '    return asof.visible_rows(pairs, rows, window_days)'),
    "lab window ignored": (L, '    return asof.lab_samples(pairs, tables["lab_results"], loinc, window_days)',
                           '    return asof.lab_samples(pairs, tables["lab_results"], loinc, None)'),
    "prediabetic upper bound included": (L, '(rows["value"] < diabetic)', '(rows["value"] <= diabetic)'),
    "prediabetic over the whole window": (L, '    rows = rows[rows["day"] == rows.groupby("q")["day"].transform("max")]\n', ''),
    "prediabetic on UTC days": (L, 'return times.dt.tz_convert(settings()["timezone"]).dt.tz_localize(None).dt.normalize()',
                                'return times.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()'),
    "diabetic ever inside the window": (L, '    rows = _glucose_samples(tables, pairs, None)\n    diabetic',
                                        '    rows = _glucose_samples(tables, pairs, 730)\n    diabetic'),
    "diabetic threshold exclusive": (L, '(rows["value"] >= threshold)', '(rows["value"] > threshold)'),
    "days between to the as-of time": (L, '    days = (index_day - previous).dt.days',
                                       '    days = (_indian_day(pairs["as_of"]).reindex(index_day.index) - previous).dt.days'),
    "days between counts the same day": (L, 'return index_day, rows[rows["day"] < rows["q"].map(index_day)]',
                                         'return index_day, rows[rows["day"] <= rows["q"].map(index_day)]'),
    "egfr age at the index": (L, 'age = age_years(birth, latest["event_time"], settings()["timezone"])',
                              'age = age_years(birth, latest["q"].map(pairs["as_of"]), settings()["timezone"])'),
    "egfr sexes swapped": (L, 'ckd_epi_2021(latest["value"], age, sex.eq("F"))', 'ckd_epi_2021(latest["value"], age, sex.eq("M"))'),
    "egfr guesses a missing sex": (L, '.where(sex.isin(["M", "F"]))', ''),
    "egfr exponent": (L, 'np.maximum(ratio, 1) ** -1.200', 'np.maximum(ratio, 1) ** -1.209'),
    "glucose count only hba1c": (L, '    rows = _glucose_samples(tables, pairs, entry["window_days"])\n    if rows.empty:\n        return asof.count(pairs, rows)',
                                 '    rows = _samples(tables, pairs, "4548-4", entry["window_days"])\n    if rows.empty:\n        return asof.count(pairs, rows)'),
    "glucose count includes the index day": (L, '    _, earlier = _before_index_day(rows)\n    return asof.count(pairs, earlier)',
                                             '    return asof.count(pairs, rows)'),
    # the reviewer's list, judged by a second agent
    "egfr from the first creatinine": (L, '.drop_duplicates("q", keep="last")', '.drop_duplicates("q", keep="first")'),
    "days between inside 730 days": (L, 'rows = _glucose_samples(tables, pairs, entry.get("window_days"))',
                                     'rows = _glucose_samples(tables, pairs, 730)'),
    "prediabetic day by release": (L, '    rows["day"] = _indian_day(rows["event_time"])\n    rows = rows[',
                                   '    rows["day"] = _indian_day(rows["available_time"])\n    rows = rows['),
    "prediabetic misaligned": (L, '    return flag.reindex(range(len(pairs))).set_axis(pairs.index)',
                               '    return flag.reset_index(drop=True).reindex(range(len(pairs))).set_axis(pairs.index)'),
    "prediabetic missing is 0": (L, '    return flag.reindex(range(len(pairs))).set_axis(pairs.index)',
                                 '    return flag.reindex(range(len(pairs)), fill_value=0.0).set_axis(pairs.index)'),
    "days between misaligned": (L, '    return days.reindex(range(len(pairs)))',
                                '    return days.reset_index(drop=True).reindex(range(len(pairs)))'),
    "egfr misaligned": (L, '.set_axis(latest["q"].to_numpy())', '.set_axis(range(len(latest)))'),
    "prediabetic over the last two days": (L, '    rows = rows[rows["day"] == rows.groupby("q")["day"].transform("max")]\n',
                                           '    rows = rows[rows["day"] >= rows.groupby("q")["day"].transform("max") - pd.Timedelta(days=1)]\n'),
    # step 5d: the vitals features
    "index reading by event time": (V, '    return _per_pair(pairs, latest_synced(seen, "q").set_index("q")[entry["concept"]])',
                                    '    return asof.last(pairs, seen, entry["concept"])'),
    # the 10-minute kiosk visit (user's decision, 22 Oct 2026)
    "visits ignore the 10 minutes": (V, 'limit=minutes * 60)', 'limit=0)'),
    "visit minutes read as seconds": (V, 'limit=minutes * 60)', 'limit=minutes)'),
    "visits chained not anchored": (V, 'rows["visit"] = session_numbers(rows["q"].to_numpy(), seconds.to_numpy(), limit=minutes * 60)',
                                     'gap = seconds.diff().fillna(0).to_numpy() > minutes * 60\n'
                                     '    rows["visit"] = (gap | (rows["q"] != rows["q"].shift()).to_numpy()).cumsum()'),
    "visits grouped per member not per pair": (V, 'session_numbers(rows["q"].to_numpy(),', 'session_numbers(rows["member_id"].to_numpy(),'),
    "visit timed at its last reading": (V, 'event_time=("event_time", "min")).reset_index(drop=True)',
                                        'event_time=("event_time", "max")).reset_index(drop=True)'),
    "own visit counted as previous": (V, 'previous = upto[upto["event_time"] < own]',
                                      'previous = upto[upto["event_time"] < upto["q"].map(index)]'),
    "kiosk pooled with home": (V, '    return asof.visible_rows(pairs, asof.kiosk_readings(tables["vitals"]), window_days)',
                               '    return asof.visible_rows(pairs, pd.concat([asof.kiosk_readings(tables["vitals"]), '
                               'bp_readings(tables["vitals"], "home_bp")]), window_days)'),
    # "visits counted per row" retired 22 Oct 2026: the 10-minute visit grouping puts rows of one moment in one visit
    "visits include home": (V, '    kiosk = tables["vitals"][tables["vitals"]["device_type"] == "kiosk"]', '    kiosk = tables["vitals"]'),
    "previous visit includes the index": (V, 'upto = visits[visits["event_time"] <= visits["q"].map(index)]',
                                          'upto = visits[visits["event_time"] < visits["q"].map(index)]'),
    "bmi from the last height": (V, 'heights.groupby("q")["value"].median()', 'heights.groupby("q")["value"].last()'),
    "bmi heights in the window": (V, 'heights = _kiosk(tables, pairs, "height_cm", None)',
                                  'heights = _kiosk(tables, pairs, "height_cm", entry["window_days"])'),
    "weight change without span": (V, '    rows = rows[rows["q"].isin(asof._enough(rows, entry["min_points"], entry["min_span_days"]))]\n', ''),
    "sessions include manual": (V, '    return asof.home_sessions_at(pairs, tables["vitals"], window_days)',
                                '    return asof.home_sessions_at(pairs, tables["vitals"], window_days, include_manual=True)'),
    "home days on UTC": (V, 'days = s.assign(day=_indian(s["start_time"]).dt.date)', 'days = s.assign(day=s["start_time"].dt.date)'),
    "home mean below three sessions": (V, '    s = s[s["q"].isin(_enough_sessions(s, entry))]\n    return _per_pair(pairs, s.groupby("q")[entry["concept"]].mean())',
                                       '    return _per_pair(pairs, s.groupby("q")[entry["concept"]].mean())'),
    "home high threshold strict": (V, '(s["sbp"] >= t["sbp"]) | (s["dbp"] >= t["dbp"])', '(s["sbp"] > t["sbp"]) | (s["dbp"] > t["dbp"])'),
    "part of day by the last reading": (V, 'hour = _indian(s["start_time"]).dt.hour', 'hour = _indian(s["event_time"]).dt.hour'),
    "part of day in UTC": (V, 'hour = _indian(s["start_time"]).dt.hour', 'hour = s["start_time"].dt.hour'),
    "morning needs one session": (V, 'means.append(rows.groupby("q")["sbp"].mean()[n >= entry["min_points"]])',
                                  'means.append(rows.groupby("q")["sbp"].mean())'),
    "manual share window ignored": (V, '    rows = asof.visible_rows(pairs, home, entry["window_days"])',
                                    '    rows = asof.visible_rows(pairs, home, None)'),
    "home days since inside 30 days": (V, '    return asof.days_since(pairs, _sessions(tables, pairs, None))',
                                       '    return asof.days_since(pairs, _sessions(tables, pairs, 30))'),
    "home presence window ignored": (V, '    return (asof.count(pairs, _sessions(tables, pairs, entry["window_days"])) > 0).astype(int)',
                                     '    return (asof.count(pairs, _sessions(tables, pairs, None)) > 0).astype(int)'),
    # step 5d: the reviewer's list, judged by a second agent
    "days since previous by event time": (V, '    index = latest_synced(_kiosk_bp(tables, pairs, None), "q").set_index("q")["event_time"]',
                                          '    index = _kiosk_bp(tables, pairs, None).groupby("q")["event_time"].max()'),
    "days since previous to the as-of time": (V, '    return _per_pair(pairs, (index - previous) / DAY)',
                                              '    return asof.days_since(pairs, earlier).set_axis(pairs.index)'),
    "morning minus evening reversed": (V, 'means[0] - means[1]', 'means[1] - means[0]'),
    "pulse window ignored": (V, '_kiosk(tables, pairs, entry["concept"], entry["window_days"]))', '_kiosk(tables, pairs, entry["concept"], None))'),
    "kiosk sd window ignored": (V, '    rows = _kiosk_bp(tables, pairs, entry["window_days"])\n    return asof.spread(',
                                '    rows = _kiosk_bp(tables, pairs, None)\n    return asof.spread('),
    "kiosk slope window ignored": (V, '    rows = _kiosk_bp(tables, pairs, entry["window_days"]).merge(\n'
                                       '        _visit_times(tables, pairs, entry["window_days"],',
                                   '    rows = _kiosk_bp(tables, pairs, None).merge(\n        _visit_times(tables, pairs, None,'),
    "kiosk slope visits from BP rows only": (V, '    rows = _kiosk_bp(tables, pairs, entry["window_days"]).merge(\n'
                                                '        _visit_times(tables, pairs, entry["window_days"], entry["thresholds"]["visit_minutes"]), on=["q", "event_time"])',
                                             '    rows = _visit_numbers(_kiosk_bp(tables, pairs, entry["window_days"]), entry["thresholds"]["visit_minutes"])'),
    "kiosk slope visit timed at its last reading": (V, 'event_time=("event_time", "min"),\n', 'event_time=("event_time", "max"),\n'),
    # the slope through visit means (user's decision, 22 Oct 2026)
    "kiosk slope through readings": (V, '    return asof.slope_per_year(pairs, visits, entry["min_points"], entry["min_span_days"])',
                                     '    return asof.slope_per_year(pairs, rows.rename(columns={entry["concept"]: "value"}), '
                                     'entry["min_points"], entry["min_span_days"])'),
    "kiosk slope visit value is its first reading": (V, 'value=(entry["concept"], "mean"))', 'value=(entry["concept"], "first"))'),
    "home mean window ignored": (V, '    s = _sessions(tables, pairs, entry["window_days"])\n    s = s[s["q"].isin(_enough_sessions(s, entry))]\n    return',
                                 '    s = _sessions(tables, pairs, None)\n    s = s[s["q"].isin(_enough_sessions(s, entry))]\n    return'),
    "home high share window ignored": (V, '    s = _sessions(tables, pairs, entry["window_days"])\n    s = s[s["q"].isin(_enough_sessions(s, entry))]\n    t =',
                                       '    s = _sessions(tables, pairs, None)\n    s = s[s["q"].isin(_enough_sessions(s, entry))]\n    t ='),
    "home sd window ignored": (V, '    s = _sessions(tables, pairs, entry["window_days"])\n    return asof.spread(',
                               '    s = _sessions(tables, pairs, None)\n    return asof.spread('),
    "home sd window open": (V, '    s = _sessions(tables, pairs, entry["window_days"])\n    return asof.spread(',
                            '    s = _sessions(tables, pairs, entry["window_days"] - 1e-9)\n    return asof.spread('),
    "morning window ignored": (V, '    s = _sessions(tables, pairs, entry["window_days"])\n    hour =', '    s = _sessions(tables, pairs, None)\n    hour ='),
    "null entry mode is manual": (V, '(rows["entry_mode"] == "manual")', '(rows["entry_mode"] != "device")'),
    "weight change by sync order": (V, 'ordered = rows.sort_values(["q", "event_time", "available_time"])',
                                    'ordered = rows.sort_values(["q", "available_time"])'),
    "home days by the last reading": (V, 'day=_indian(s["start_time"]).dt.date', 'day=_indian(s["event_time"]).dt.date'),
    "home days since from the first reading": (V, '    return asof.days_since(pairs, _sessions(tables, pairs, None))',
                                               '    return asof.days_since(pairs, _sessions(tables, pairs, None).assign(event_time=lambda s: s["start_time"]))'),
    "index tie on sync time only": (B, 'return rows.sort_values(["available_time", "event_time"], kind="stable").drop_duplicates(by, keep="last")',
                                    'return rows.sort_values(["available_time"], kind="stable").drop_duplicates(by, keep="last")'),
    "evening ends at 22": (F, 'thresholds: {morning: [4, 10], evening: [17, 23]}', 'thresholds: {morning: [4, 10], evening: [17, 22]}'),
    "days_since to the extract": (A, 'end = pairs["as_of"] if to is None',
                                  'end = pd.Series(pd.Timestamp("2026-09-30 18:29:59", tz="UTC"), index=pairs.index) if to is None'),
    "days_since to today": (A, 'end = pairs["as_of"] if to is None',
                            'end = pd.Series(pd.Timestamp.now(tz="UTC"), index=pairs.index) if to is None'),
    # step 5e: medication features
    "a10 kept for diabetes": (M, '    if "diabetes" in entry["tasks"]:', '    if False:'),
    "strips kept for diabetes": (M, '\n                  | rx["product_type"].isin(drugs["diabetes_exclude_product_types"]).to_numpy())', ')'),
    "teleconsult prescriptions counted": (M, '    rx = rx[rx["rx_source"] == "pharmacy_order"]\n', ''),
    "class from a raw prefix": (M, 'drug_class=rows["atc"].map(classify)', 'drug_class=rows["atc"].str[:4].map(classify)'),
    "lines counted per component": (M, 'rows.drop_duplicates(["q", "rx_line_id"])', 'rows'),
    "classes counted as rows": (M, '    rows = _rx(tables, pairs, entry, entry["window_days"]).dropna(subset=["drug_class"])\n'
                                   '    return _per_pair(pairs, rows.groupby("q")["drug_class"].nunique())',
                                '    rows = _rx(tables, pairs, entry, entry["window_days"]).dropna(subset=["drug_class"])\n'
                                '    return _per_pair(pairs, rows.groupby("q")["drug_class"].count())'),
    "bp classes counted as molecules": (M, '    rows = _bp(_rx(tables, pairs, entry, entry["window_days"])).dropna(subset=["drug_class"])\n'
                                           '    return _per_pair(pairs, rows.groupby("q")["drug_class"].nunique())',
                                        '    rows = _bp(_rx(tables, pairs, entry, entry["window_days"])).dropna(subset=["drug_class"])\n'
                                        '    return _per_pair(pairs, rows.groupby("q")["molecule"].nunique())'),
    "bp list read as classes": (M, 'return rows[atc_in(rows["atc"], settings()["drugs"]["hypertension_treatment_atc"])]',
                                'return rows[rows["drug_class"].isin(["arb", "ace_inhibitor", "dihydropyridine_ccb"])]'),
    "days since within a window": (M, 'return asof.days_since(pairs, _bp(_rx(tables, pairs, entry, None)))',
                                   'return asof.days_since(pairs, _bp(_rx(tables, pairs, entry, 365)))'),
    "blocks of 31 days": (M, 'BLOCK_DAYS = 30 ', 'BLOCK_DAYS = 31 '),
    "last block not closed": (M, 'np.minimum(np.floor(days.to_numpy(dtype=float) / BLOCK_DAYS), n_blocks - 1)',
                              'np.floor(days.to_numpy(dtype=float) / BLOCK_DAYS)'),
    "blocks counted as dispensings": (M, 'blocks = pd.DataFrame({"q": rows["q"], "block": block}).drop_duplicates()',
                                      'blocks = pd.DataFrame({"q": rows["q"], "block": block})'),
    "recent period open at 180": (M, 'return rows[rows["event_time"] < start], rows[rows["event_time"] >= start]',
                                  'return rows[rows["event_time"] <= start], rows[rows["event_time"] > start]'),
    "earlier period unbounded": (M, '    rows = _bp(_rx(tables, pairs, entry, entry["window_days"]))\n    start =',
                                 '    rows = _bp(_rx(tables, pairs, entry, None))\n    start ='),
    "class added without earlier is 0": (M, 'return _per_pair(pairs, added)', 'return _per_pair(pairs, added).fillna(0)'),
    "class added by molecule": (M, '    before = earlier.dropna(subset=["drug_class"]).groupby("q")["drug_class"].agg(set)\n'
                                   '    now = recent.dropna(subset=["drug_class"]).groupby("q")["drug_class"].agg(set)',
                                '    before = earlier.dropna(subset=["drug_class"]).groupby("q")["molecule"].agg(set)\n'
                                '    now = recent.dropna(subset=["drug_class"]).groupby("q")["molecule"].agg(set)'),
    "lithium counted as glucose-raising": (F, 'concept: [thiazide, thiazide_like, beta_blocker, systemic_glucocorticoid, antipsychotic, calcineurin_inhibitor]',
                                           'concept: [thiazide, thiazide_like, beta_blocker, systemic_glucocorticoid, antipsychotic, calcineurin_inhibitor, mood_stabiliser]'),
    "steroids not glucose-raising": (F, 'concept: [thiazide, thiazide_like, beta_blocker, systemic_glucocorticoid, antipsychotic, calcineurin_inhibitor]',
                                     'concept: [thiazide, thiazide_like, beta_blocker, antipsychotic, calcineurin_inhibitor]'),
    "nsaid by atc prefix": (F, '    concept: nsaid\n', '    concept: M01A\n'),
    "glucose lowering for diabetes too": (F, '  - name: rx_glucose_lowering\n    tasks: [hypertension]', '  - name: rx_glucose_lowering\n    tasks: [diabetes, hypertension]'),
}

if __name__ == "__main__":
    main(bugs=BUGS, tests="tests/features")
