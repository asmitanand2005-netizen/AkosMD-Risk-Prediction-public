"""Step 6a: plant bugs in the member-and-time split and check its tests catch every one (tests/splits). The
runner is scripts/plant_leakage_bugs.py's.

Usage:  python scripts/plant_split_bugs.py [--only name1,name2] [--jobs 4]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plant_leakage_bugs import main   # noqa: E402

P = "src/akosmd_risk/splits.py"

BUGS = {
    "drawn per index date, not per member": (P, 'drawn = drawn_to_test(pairs["member_id"], s["test_share"], s["member_hash_key"])',
                                             'drawn = drawn_to_test(pairs["member_id"] + pairs["index_time"].astype(str), s["test_share"], s["member_hash_key"])'),
    "the share drawn the wrong way": (P, "return (h % 10_000) < share * 10_000", "return (h % 10_000) >= share * 10_000"),
    "the cut excludes its first moment": (P, 'later = (pairs["index_time"] >= period_start(task, s)).to_numpy()',
                                          'later = (pairs["index_time"] > period_start(task, s)).to_numpy()'),
    "development keeps rows after the cut": (P, "[external, ~drawn & ~later,", "[external, ~drawn,"),
    "test takes every member in the period": (P, "~drawn & ~later, drawn & later]", "~drawn & ~later, later]"),
    "development takes every member before the cut": (P, "[external, ~drawn & ~later,", "[external, ~later,"),
    "held-out clients ignored": (P, "np.select([external, ~drawn & ~later", "np.select([np.zeros_like(external), ~drawn & ~later"),
    "check misses a member in two sets": (P, "if (sides > 1).any():", "if (sides > 2).any():"),
    "check misses the time order": (P, 'if len(dev) and len(test) and dev["index_time"].max()', 'if False and dev["index_time"].max()'),
    "check misses a test row before the period": (P, 'if len(test) and test["index_time"].min() < period_start(task, s):', "if False:"),
    "check misses a development row in the test period": (P, 'if len(dev) and dev["index_time"].max() >= period_start(task, s):', "if False:"),
    "hash depends on row order": (P, 'rows = split[split["set"].isin(which)].sort_values(["set", "member_id", "index_time"])',
                                  'rows = split[split["set"].isin(which)]'),
    "hash includes development rows": (P, 'which: tuple[str, ...] = ("test", "external")', 'which: tuple[str, ...] = ("test", "external", "development")'),
    "loader returns every row while locked": (P, "    if not unlock:\n", "    if False:\n"),
    "loader skips the hash check": (P, 'if rows_hash(split) != lock["sha256"]:', "if False:"),
}

if __name__ == "__main__":
    main(bugs=BUGS, tests="tests/splits")
