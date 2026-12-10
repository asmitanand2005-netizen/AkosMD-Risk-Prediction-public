"""Test 9 of design section 8: plant leaks and slips in the label code and check the tests catch them.

Each bug is one exact text replacement in src/akosmd_risk/labels/. Every bug is planted in its own
temporary copy of src/, tests/, configs/ and scripts/ (the working tree is never touched), the label tests run
there, and the script prints which tests fail. A bug that no test catches is printed as MISSED.

Usage:  python scripts/plant_leakage_bugs.py [--only name1,name2] [--tests tests/labels] [--jobs 4]
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = "src/akosmd_risk/labels/diabetes.py"
H = "src/akosmd_risk/labels/hypertension.py"

# name: (file, text in the correct code, the buggy text)
BUGS = {
    "dm_left_lookahead": (D, 'enrolled = (X["member_id"].map(m["enrolled_at"]) <= T) & ~(X["member_id"].map(m["left_at"]) <= T)',
                          'enrolled = (X["member_id"].map(m["enrolled_at"]) <= T) & ~(X["member_id"].map(m["left_at"]) <= T + 182 * DAY)'),
    "dm_item1_event_time": (D, 'first_dx = _first_time(X, dx, dx["dm_exclude"])', 'first_dx = _first_time(X, dx, dx["dm_exclude"], "event_time")'),
    "dm_item2_event_time": (D, 'first_rx = _first_time(X, rx, diabetes_exclusion_rows(rx))',
                            'first_rx = _first_time(X, rx, diabetes_exclusion_rows(rx), "event_time")'),
    "dm_item4_final_version": (D, 'lambda j: visible_at(j, j["index_time"]) & (j["event_time"] >= j["index_time"] - lookback))',
                               'lambda j: (j["available_time"] <= j["index_time"]) & ~(j["next_available"] <= s["extract"]) '
                               '& (j["event_time"] >= j["index_time"] - lookback))'),
    "dm_item4_first_version_only": (D, 'lambda j: visible_at(j, j["index_time"]) & (j["event_time"] >= j["index_time"] - lookback))',
                                    'lambda j: (j["available_time"] <= j["index_time"]) & (j["event_time"] >= j["index_time"] - lookback))'),
    "dm_item3_dx_event_time": (D, 'd3 = d3[d3["available_time"] <= d3["index_time"]]', 'd3 = d3[d3["event_time"] <= d3["index_time"]]'),
    "dm_item3_labs_final": (D, 'labs = labs[visible_at(labs, labs["index_time"])]',
                            'labs = labs[labs["final"] & (labs["event_time"] <= labs["index_time"])]'),
    "dm_item5_event_time": (D, 'lambda j: (j["available_time"] <= j["index_time"]) & (j["event_time"] >= j["index_time"] - recent))',
                            'lambda j: (j["event_time"] <= j["index_time"]) & (j["event_time"] >= j["index_time"] - recent))'),
    "dm_type1_event_time": (D, 'first_type1 = _first_time(X, dx, dx["dm_type1"])', 'first_type1 = _first_time(X, dx, dx["dm_type1"], "event_time")'),
    "dm_index_time_from_first_versions": (D, 'collected_at=("event_time", "min"), index_time=("available_time", "max"))',
                                          'collected_at=("event_time", "min"), index_time=("available_time", "min"))'),
    "dm_final_ignores_extract": (D, 'L["final"] = (L["available_time"] <= s["extract"]) & ~(L["next_available"] <= s["extract"])',
                                 'L["final"] = L["next_available"].isna()'),
    "dm_phenotype_dx_unbounded": (D, 'visible_dx = dx[dx["available_time"] <= extract]', 'visible_dx = dx'),
    "htn_left_lookahead": (H, '& ~(X["member_id"].map(members["left_at"]) <= T)', '& ~(X["member_id"].map(members["left_at"]) <= T + 182 * DAY)'),
    "htn_treated_lookahead": (H, '(j["event_time"] <= j["index_time"])\n          & (j["available_time"] <= j["index_time"]))',
                              '(j["event_time"] <= j["index_time"] + 30 * DAY))'),
    "htn_dx_event_time": (H, '.groupby("member_id")["available_time"].min()\n    return pd.concat', '.groupby("member_id")["event_time"].min()\n    return pd.concat'),
    "htn_mean_lookahead": (H, 'j = j[(j["event_time"] >= j["lo"]) & (j["event_time"] <= j["hi"]) & (j["available_time"] <= j["cut"])]\n    means',
                           'j = j[(j["event_time"] >= j["lo"]) & (j["event_time"] <= j["hi"] + 30 * DAY)]\n    means'),
    "htn_mean_event_time": (H, 'j = j[(j["event_time"] >= j["lo"]) & (j["event_time"] <= j["hi"]) & (j["available_time"] <= j["cut"])]\n    means',
                            'j = j[(j["event_time"] >= j["lo"]) & (j["event_time"] <= j["hi"])]\n    means'),
    "htn_rule_before_cut_extract": (H, '"hi": pool["index_time"], "cut": pool["index_time"]})', '"hi": pool["index_time"], "cut": extract})'),
    "htn_cuff_before_lookahead": (H, 'X["cuff_before"] = (_member_time(X, first_home) <= T).to_numpy()',
                                  'X["cuff_before"] = (_member_time(X, first_home) <= T + 90 * DAY).to_numpy()'),
    "htn_no_rule_met_before": (H, 'at_risk: tuple[str, ...] = tuple(AT_RISK)) -> HypertensionLabels:',
                               'at_risk: tuple[str, ...] = tuple(AT_RISK)[:2]) -> HypertensionLabels:'),
    "htn_label_cut_unbounded": (H, '"hi": end[pool.index], "cut": extract})', '"hi": end[pool.index], "cut": extract + 3650 * DAY})'),
    "htn_label_from_before_t": (H, '"lo": pool["index_time"] + pd.Timedelta(1, "ns"),', '"lo": pool["index_time"] - 30 * DAY,'),
}


def run(name: str, tests: str, bugs: dict = BUGS) -> tuple[str, str, list[str]]:
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp)
        for part in ("src", "tests", "configs", "scripts", "docs/design", "docs/validation_plan_7.md",
                     "docs/study", "docs/model_card_diabetes.md", "docs/model_card_hypertension.md", "docs/figures",
                     "data/models", "pyproject.toml",
                     "requirements-lock.txt"):   # the reports, cards and committed models: steps 8b and 8c read them
            src = ROOT / part
            (copy / part).parent.mkdir(parents=True, exist_ok=True)      # a single file may sit in a new folder
            (shutil.copytree(src, copy / part, ignore=shutil.ignore_patterns("__pycache__")) if src.is_dir()
             else shutil.copy(src, copy / part))
        if name != "none":
            file, old, new = bugs[name]
            path = copy / file
            text = path.read_text(encoding="utf-8")
            assert text.count(old) == 1, f"{name}: the correct text must appear exactly once in {file}"
            path.write_text(text.replace(old, new), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", *tests.split(), "-q", "-p", "no:cacheprovider"],
                           cwd=copy, capture_output=True, text=True)
    failed = sorted({line.split(" ")[1] for line in r.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))})
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    return name, last, failed


def main(argv=None, bugs: dict = BUGS, tests: str = "tests/labels"):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="comma-separated bug names (default: all, plus the unbugged code)")
    ap.add_argument("--tests", default=tests)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    names = args.only.split(",") if args.only else list(bugs)
    _, last, failed = run("none", args.tests, bugs)            # always first: a failing baseline makes every bug look caught
    print(f"{'none':36s} {'clean' if not failed else 'UNEXPECTED FAILURES':20s} {last}  {' '.join(failed)}", flush=True)
    if failed:
        sys.exit("the unbugged code fails its tests, so no bug result would mean anything")
    with ThreadPoolExecutor(args.jobs) as pool:
        for name, last, failed in pool.map(lambda n: run(n, args.tests, bugs), names):
            print(f"{name:36s} {'caught' if failed else 'MISSED':20s} {last}  {' '.join(failed)}", flush=True)


if __name__ == "__main__":
    main()
