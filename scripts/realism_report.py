"""Write the step 2f realism report, the Phase 2 check (design section 7c).

Generates the data as make_synthetic.py does, for each seed, measures it
against every target, and writes docs/study/realism_report_2f.md. Every number
in that file comes from here.

Body targets come from fresh body-only runs pooled across seeds (design 7c, revised).

Usage:  python scripts/realism_report.py [--n N] [--seeds 42 2] [--body-n 40000] [--body-seeds 101 102 103 104] [--out FILE]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.synth.body import simulate_body                    # noqa: E402
from akosmd_risk.synth.body_metrics import body_metrics             # noqa: E402
from akosmd_risk.synth.care import simulate_care                    # noqa: E402
from akosmd_risk.synth.config import load_config                    # noqa: E402
from akosmd_risk.synth.export import export_raw                     # noqa: E402
from akosmd_risk.synth.population import make_population            # noqa: E402
from akosmd_risk.synth.realism import build_report, measure_all     # noqa: E402


def main(argv=None) -> str:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, help="members (default: the config's n_members)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2])
    parser.add_argument("--body-n", type=int, default=40_000)
    parser.add_argument("--body-seeds", type=int, nargs="+", default=[101, 102, 103, 104])
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "study" / "realism_report_2f.md")
    args = parser.parse_args(argv)
    results = {}
    for seed in args.seeds:
        t = time.time()
        cfg = load_config()
        cfg["seed"] = seed
        if args.n is not None:
            cfg["n_members"] = args.n
        members = make_population(cfg)
        body = simulate_body(cfg, members)
        care = simulate_care(cfg, members, body)
        results[seed] = measure_all(cfg, members, body, care, export_raw(cfg, members, body, care))
        print(f"seed {seed}: {time.time() - t:.0f}s", flush=True)
    body_runs = {}
    for seed in args.body_seeds:
        t = time.time()
        cfg = load_config()
        cfg["seed"], cfg["n_members"] = seed, args.body_n
        members = make_population(cfg)
        body_runs[seed] = body_metrics(cfg, members, simulate_body(cfg, members))
        print(f"body-only seed {seed}: {time.time() - t:.0f}s", flush=True)
    report = build_report(results, body_runs, args.body_n)
    args.out.write_text(report, encoding="utf-8", newline="\n")
    print(report.splitlines()[-2])
    return report


if __name__ == "__main__":
    main()
