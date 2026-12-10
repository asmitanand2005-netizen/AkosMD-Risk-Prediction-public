"""Step 5f: plant time leaks in the feature code and check the change-the-future test catches every one
(tests/features/test_change_the_future.py; design section 11). The runner is scripts/plant_leakage_bugs.py's.

Only leaks in time belong here: a bug that changes what a feature reads before C changes the full and the cut
versions alike, so no cut comparison can see it. Those are caught by the family tests instead, and planted by
scripts/plant_asof_bugs.py (A10 kept in rx_classes_n, lithium counted as an antipsychotic, "last" chosen by
release time, the window applied to available_time, a cohort column passed through, lab versions, days-since
measured to the configured extract date or to today). `left_at`, which the cut does move, is blocked by the
engine (member_values refuses it and build_features drops it); both guards are planted in
scripts/plant_asof_bugs.py. A pharmacy dispensing is visible when delivered (validate() requires
available_time = event_time), so an event_time filter on dispensings leaks nothing and is not planted.

Usage:  python scripts/plant_future_bugs.py [--only name1,name2] [--jobs 4]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plant_leakage_bugs import main   # noqa: E402

A = "src/akosmd_risk/features/asof.py"
C = "src/akosmd_risk/features/catalogue.py"
H = "src/akosmd_risk/features/history.py"
V = "src/akosmd_risk/features/vitals.py"

LATE = '.assign(available_time=lambda d: d["event_time"])'     # every row treated as visible when it happened

BUGS = {
    "engine filters by event_time": (A, 'keep = (j["available_time"] <= j["as_of"]) & (j["event_time"] <= j["as_of"])',
                                     'keep = (j["event_time"] <= j["as_of"])'),
    "gap ignored in the pairs": (A, 'return pairs.assign(as_of=pairs["index_time"] - gap_days * DAY)',
                                 'return pairs.assign(as_of=pairs["index_time"])'),
    "gap ignored in build_features": (C, '    seen = pairs[["member_id", "as_of"]]',
                                      '    seen = pairs[["member_id", "index_time"]].rename(columns={"index_time": "as_of"})'),
    "labs by event_time": (A, 'rows = visible_rows(pairs, lab_results[lab_results["loinc"] == loinc], window_days)',
                           f'rows = visible_rows(pairs, lab_results[lab_results["loinc"] == loinc]{LATE}, window_days)'),
    "home sessions from all readings": (A, '    seen = visible_rows(pairs, home, window_days)\n    return home_sessions',
                                        f'    seen = visible_rows(pairs, home{LATE}, window_days)\n    return home_sessions'),
    "kiosk readings by event_time": (V, 'return asof.visible_rows(pairs, asof.kiosk_readings(tables["vitals"]), window_days)',
                                     f'return asof.visible_rows(pairs, asof.kiosk_readings(tables["vitals"]){LATE}, window_days)'),
    "kiosk measures by event_time": (V, 'return asof.visible_rows(pairs, asof.kiosk_measure(tables["vitals"], measure), window_days)',
                                     f'return asof.visible_rows(pairs, asof.kiosk_measure(tables["vitals"], measure){LATE}, window_days)'),
    "kiosk visits by event_time": (V, 'asof.visible_rows(pairs, kiosk, window_days).drop_duplicates(["q", "event_time"])',
                                   f'asof.visible_rows(pairs, kiosk{LATE}, window_days).drop_duplicates(["q", "event_time"])'),
    "home manual share by event_time": (V, '    rows = asof.visible_rows(pairs, home, entry["window_days"])\n    manual',
                                        f'    rows = asof.visible_rows(pairs, home{LATE}, entry["window_days"])\n    manual'),
    "diagnosis flags by event_time": (H, 'rows = asof.visible_rows(pairs, tables["diagnoses"], entry.get("window_days"))',
                                      f'rows = asof.visible_rows(pairs, tables["diagnoses"]{LATE}, entry.get("window_days"))'),
    "diagnosis history by event_time": (H, 'rows = asof.visible_rows(pairs, tables["diagnoses"], None)',
                                        f'rows = asof.visible_rows(pairs, tables["diagnoses"]{LATE}, None)'),
    "consults by event_time": (H, 'rows = asof.visible_rows(pairs, tables["diagnoses"], entry["window_days"])',
                               f'rows = asof.visible_rows(pairs, tables["diagnoses"]{LATE}, entry["window_days"])'),
}

if __name__ == "__main__":
    main(bugs=BUGS, tests="tests/features/test_change_the_future.py")
