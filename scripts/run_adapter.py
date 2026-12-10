"""Run the AkosMD v0 adapter: raw exports to the five canonical tables (Phase 3).

Writes `_row_log.csv` (one disposition per raw row) and `_summary.csv` (rows in, used
and dropped per file and reason) to the output folder, and the canonical tables as parquet
only when validate() finds no problems. Exits with code 1 on any problem or answer-key
disagreement, so a failed check cannot pass unnoticed. Prints the summary, anything the reference tables could not map, and the
result of validate(). The adapter never reads data/raw/_truth/; only the optional
--check-key comparison does, after the adapter has finished, to check it (synthetic data only).

Usage:  python scripts/run_adapter.py [--raw data/raw] [--out data/canonical] [--check-key]
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.adapters.akosmd_v0.run import adapt, summary, write    # noqa: E402
from akosmd_risk.schema import validate                                    # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "canonical")
    parser.add_argument("--check-key", action="store_true",
                        help="compare every line's disposition with the synthetic answer key in <raw>/_truth/")
    args = parser.parse_args(argv)
    t = time.time()
    result = adapt(args.raw)
    problems = validate(result.tables)
    write(result, args.out, tables=not problems)
    print(summary(result).to_string())
    for kind, values in result.unknown.items():
        if values:
            print(f"unmapped {kind}: {values}")
    print(f"validate(): {len(problems)} problems" + "".join(f"\n  {p}" for p in problems))
    print(f"took {time.time() - t:.0f}s")
    if args.check_key:
        key = pd.read_csv(args.raw / "_truth" / "export_key.csv", dtype=str, keep_default_na=False)
        key["line"] = key["line"].astype(int)
        both = key.merge(result.log, on=["file", "line"], how="outer", indicator=True)
        expected = both["expect"].fillna("").map(lambda e: e.split(":", 1)[1] if e.startswith("drop:") else "used")
        got = both["reason"].fillna("").replace("", "used")
        unmatched = int((both["_merge"] != "both").sum())
        disagree = int((expected != got).sum())
        print(f"answer key: {len(key):,d} lines compared, {unmatched} unmatched, {disagree} disagreements")
        if unmatched or disagree:
            sys.exit(1)
    if problems:
        sys.exit(1)
    return result, problems


if __name__ == "__main__":
    main()
