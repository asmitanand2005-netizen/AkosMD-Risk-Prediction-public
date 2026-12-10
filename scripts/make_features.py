"""Phase 5: compute the catalogue features of both final cohorts and write the completeness report.

Reads the final cohort files written by scripts/make_cohorts.py (<cohorts>/<task>_cohort.parquet, the
index dates the lottery chose), takes only (member_id, index_time) from each (F1), and computes every
catalogue feature of the task from the canonical tables. Writes
<out>/<task>_features.parquet and the report (design section 8): the number of features per task and, per
feature, the share missing and its minimum, median and maximum. No label is read (design rule 10).
Every number comes from code.

Usage:  python scripts/make_features.py --canonical data/canonical [--cohorts data/cohorts] [--out data/features]
        [--seed 42] [--gap-days 0]
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.features.catalogue import build_features, completeness, load_catalogue   # noqa: E402

TABLES = ("members", "lab_results", "vitals", "prescriptions", "diagnoses")
TASKS = ("diabetes", "hypertension")


def table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt(x) -> str:
    return "" if pd.isna(x) else f"{x:,.2f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--canonical", type=Path, required=True)
    ap.add_argument("--cohorts", type=Path, default=ROOT / "data" / "cohorts")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "features")
    ap.add_argument("--seed", type=int, default=42, help="the seed the export was made with (for the report's heading)")
    ap.add_argument("--gap-days", type=int, default=0)
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "study" / "features_report.md")
    args = ap.parse_args(argv)
    t0 = time.time()
    tables = {n: pd.read_parquet(args.canonical / f"{n}.parquet") for n in TABLES}
    cat = load_catalogue()
    args.out.mkdir(parents=True, exist_ok=True)
    lines = [f"# Feature report (seed {args.seed}, {tables['members']['member_id'].nunique():,d} members, gap {args.gap_days} days)",
             "", "Written by `scripts/make_features.py`; every number comes from code. No label is read (design rule 10).",
             f"Catalogue version {cat['catalogue_version']}, hash `{cat['hash']}`.", ""]
    for task in TASKS:
        cohort = pd.read_parquet(args.cohorts / f"{task}_cohort.parquet", columns=["member_id", "index_time"])
        out = build_features(tables, cohort, task, gap_days=args.gap_days, catalogue=cat)
        out.to_parquet(args.out / f"{task}_features.parquet")
        report = completeness(out)
        indicators = sum(c.endswith("_missing") for c in out.columns)
        lines += [f"## {task.capitalize()}", "",
                  f"{len(out):,d} index dates; {len(report)} features and {indicators} missing indicators, "
                  f"{len(report) + indicators} candidate predictors in all.", "",
                  table(["Feature", "Share missing", "Min", "Median", "Max"],
                        [[r.feature, f"{r.share_missing:.4f}", fmt(r.min), fmt(r.median), fmt(r.max)] for r in report.itertuples()]),
                  ""]
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.report} and {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
