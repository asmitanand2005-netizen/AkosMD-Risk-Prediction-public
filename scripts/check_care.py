"""Check the care layer against its targets on several seeds.

Prints care metrics and event counts per seed; the design document quotes
only numbers printed here (saved in docs/study/care_check_2d.txt).

Usage:  python scripts/check_care.py [n_members] [seed ...]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from akosmd_risk.synth.body import simulate_body                          # noqa: E402
from akosmd_risk.synth.care import simulate_care                          # noqa: E402
from akosmd_risk.synth.care_metrics import CARE_TARGETS, care_metrics     # noqa: E402
from akosmd_risk.synth.config import load_config                          # noqa: E402
from akosmd_risk.synth.population import make_population                  # noqa: E402
from akosmd_risk.synth.targets import within_tolerance                    # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8_000
    seeds = [int(s) for s in sys.argv[2:]] or [42, 2]
    for seed in seeds:
        cfg = load_config()
        cfg["n_members"], cfg["seed"] = n, seed
        members = make_population(cfg)
        body = simulate_body(cfg, members)
        t = time.time()
        care = simulate_care(cfg, members, body)
        secs = time.time() - t
        m = care_metrics(cfg, members, body, care)
        print(f"seed {seed}, {n} members (care took {secs:.0f}s)")
        for k, v in m.items():
            rng = CARE_TARGETS.get(k)
            if rng is None:
                flag = ""
            elif rng[0] <= v <= rng[1]:
                flag = "  ok"
            elif within_tolerance(k, v, *rng):
                flag = f"  accepted near-miss {rng}"
            else:
                flag = f"  OUTSIDE {rng}"
            print(f"  {k:45s} {v:10.3f}{flag}")
        for table in ("labs", "kiosk", "home_bp", "consults", "pharmacy", "lapses"):
            print(f"  rows in {table:37s} {len(getattr(care, table)):10d}")
        reasons = care.consults["reason"].value_counts()
        print("  consults by reason: " + ", ".join(f"{k} {v}" for k, v in reasons.items()))
        print()


if __name__ == "__main__":
    main()
