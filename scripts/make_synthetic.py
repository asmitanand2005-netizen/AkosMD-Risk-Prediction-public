"""Generate the synthetic AkosMD raw exports (design sections 7a and 7b).

Runs the whole generator: members, body, care, then the messy export. Raw
files go to the output folder; the hidden truth and the answer key go to its
`_truth/` subfolder (never a model input).

Usage:  python scripts/make_synthetic.py [--n N] [--seed S] [--out data/raw]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.synth.body import simulate_body                    # noqa: E402
from akosmd_risk.synth.care import simulate_care                    # noqa: E402
from akosmd_risk.synth.config import load_config                    # noqa: E402
from akosmd_risk.synth.export import export_raw, write_export       # noqa: E402
from akosmd_risk.synth.population import make_population            # noqa: E402


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, help="number of members (default: the config's n_members)")
    parser.add_argument("--seed", type=int, help="random seed (default: the config's seed)")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args(argv)
    cfg = load_config()
    if args.n is not None:
        cfg["n_members"] = args.n
    if args.seed is not None:
        cfg["seed"] = args.seed
    t = time.time()
    members = make_population(cfg)
    print(f"members  {len(members):>9,d}  {time.time() - t:6.1f}s")
    t = time.time()
    body = simulate_body(cfg, members)
    print(f"body                {time.time() - t:6.1f}s")
    t = time.time()
    care = simulate_care(cfg, members, body)
    print(f"care                {time.time() - t:6.1f}s")
    t = time.time()
    counts = write_export(export_raw(cfg, members, body, care), args.out)
    print(f"export              {time.time() - t:6.1f}s")
    for name, rows in counts.items():
        print(f"  {name:22s} {rows:>10,d} rows")
    return counts


if __name__ == "__main__":
    main()
