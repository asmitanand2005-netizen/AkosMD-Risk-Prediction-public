"""Check the calibrated body against its targets on several seeds.

Prints one row per metric and one column per seed, marking values outside
their target range, then a summary of every miss as a share of its range's
width. The design document and DECISIONS.md quote only numbers printed here
(saved in docs/study/calibration_check_2c.txt).

Usage:  python scripts/check_body_calibration.py [n_members] [seed ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from akosmd_risk.synth.body import simulate_body                                       # noqa: E402
from akosmd_risk.synth.body_metrics import PREDICTABILITY, ROUGH, TARGETS, body_metrics  # noqa: E402
from akosmd_risk.synth.config import load_config                                       # noqa: E402
from akosmd_risk.synth.population import make_population                               # noqa: E402


def miss_share(value: float, low: float, high: float) -> float:
    """How far outside [low, high] a value is, as a share of the width (0 if inside)."""
    width = high - low
    if value < low:
        return (low - value) / width
    if value > high:
        return (value - high) / width
    return 0.0


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000
    seeds = [int(s) for s in sys.argv[2:]] or [42, 1, 2, 3]
    results = {}
    for seed in seeds:
        cfg = load_config()
        cfg["n_members"], cfg["seed"] = n, seed
        members = make_population(cfg)
        results[seed] = body_metrics(cfg, members, simulate_body(cfg, members))
    groups = {"target": TARGETS, "predictability": PREDICTABILITY, "rough": ROUGH}
    ranges = {k: (kind, r) for kind, d in groups.items() for k, r in d.items()}
    print(f"{n} members; '*' = outside its range\n")
    print(f"{'metric':38s} {'range':>16s} " + " ".join(f"{'seed ' + str(s):>11s}" for s in seeds))
    for key in results[seeds[0]]:
        rng = ranges.get(key, (None, None))[1]
        cells = []
        for s in seeds:
            v = results[s][key]
            flag = "*" if rng and not rng[0] <= v <= rng[1] else " "
            cells.append(f"{v:10.4f}{flag}")
        shown = f"{rng[0]:g} to {rng[1]:g}" if rng else ""
        print(f"{key:38s} {shown:>16s} " + " ".join(cells))

    print("\nMisses (largest share of range width over the seeds; 0 = always inside):")
    for key, (kind, (lo, hi)) in ranges.items():
        values = [results[s][key] for s in seeds]
        worst = max(miss_share(v, lo, hi) for v in values)
        side = "below" if min(values) < lo else ("above" if max(values) > hi else "")
        if worst > 0:
            print(f"  {kind:14s} {key:38s} {min(values):9.4f} to {max(values):9.4f}  "
                  f"range {lo:g} to {hi:g}  {side} by up to {worst:.2f} of the width")
    met = [k for k, (kind, (lo, hi)) in ranges.items() if all(lo <= results[s][k] <= hi for s in seeds)]
    print(f"\nInside on every seed: {', '.join(met) if met else 'none'}")


if __name__ == "__main__":
    main()
