"""Tune the body parameters so the simulated population hits the design targets.

Method: coordinate search. For each tunable parameter in turn (the order of
TUNABLE matters a little: the first improving step is kept), try a step up
and a step down; keep the first that brings the population closer to all
targets together; when a whole round brings no improvement, halve the steps.
Every evaluation uses the same members and the same random numbers (common
random numbers), so differences come only from the parameters.

The loss, summed over targets:
- outside a range: the distance outside, in units of the range's width, squared;
- inside a range: a small pull towards the middle (CENTRE_WEIGHT), so the
  result does not sit on an edge where another seed would fall outside;
- TARGETS and PREDICTABILITY (the rule 5 AUROC range) get weight 1, ROUGH
  targets 0.3, and LIMITS (upper bounds only) weight 1.

At the end the best parameters are re-checked on other seeds and reported.

Usage:  python scripts/calibrate_body.py [n_members] [rounds]
Prints the best parameters; copy them into configs/synthetic.yaml.
"""
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from akosmd_risk.synth.body import simulate_body                         # noqa: E402
from akosmd_risk.synth.body_metrics import PREDICTABILITY, ROUGH, TARGETS, body_metrics   # noqa: E402
from akosmd_risk.synth.config import load_config                          # noqa: E402
from akosmd_risk.synth.population import make_population                  # noqa: E402

CENTRE_WEIGHT = 0.05
VALIDATION_SEEDS = (1, 2, 3)

# Upper limits: (metric, highest acceptable value).
LIMITS = {
    "diabetes_onset_before_20": 0.001,           # type 2 diabetes before 20 is rare
}

# (section, key, lower bound, upper bound, starting step)
TUNABLE = [
    ("glycaemia", "start_mean", 4.6, 5.5, 0.1),
    ("glycaemia", "start_sd", 0.1, 0.6, 0.05),
    ("glycaemia", "decline_rate", 0.0005, 0.05, 0.002),
    ("glycaemia", "decline_speed_mean", 0.1, 1.5, 0.05),
    ("glycaemia", "decline_speed_sd", 0.1, 1.2, 0.1),
    ("glycaemia", "decline_stop_rate", 0.0, 2.0, 0.1),
    ("glycaemia", "fluct_sd", 0.05, 0.25, 0.05),   # above 0.25 the long-term wander is implausibly large (assumption)
    ("glycaemia", "short_sd", 0.0, 0.3, 0.05),     # fast month-to-month wander
    ("glycaemia", "fpg_offset_sd", 2.0, 15.0, 1.5),  # HbA1c and FPG disagreement; reviewer suggested 10 to 15
    ("glycaemia", "fam_hx_effect", 0.0, 1.2, 0.15),
    # bmi_effect_per_5 (0.5) and age_effect_per_decade (0.34) are set by hand: see DECISIONS.md
    ("blood_pressure", "start_mean", 95.0, 125.0, 3.0),
    ("blood_pressure", "male_effect", 0.0, 10.0, 1.0),
    ("blood_pressure", "yearly_rise_mean", 0.1, 1.5, 0.15),
]


def loss(metrics: dict) -> float:
    total = 0.0
    for targets, weight in ((TARGETS, 1.0), (PREDICTABILITY, 1.0), (ROUGH, 0.3)):
        for key, (lo, hi) in targets.items():
            v, width = metrics[key], hi - lo
            if v != v:                  # NaN: no events at all, very bad
                total += 10 * weight
            elif v < lo:
                total += weight * ((lo - v) / width) ** 2
            elif v > hi:
                total += weight * ((v - hi) / width) ** 2
            else:
                total += weight * CENTRE_WEIGHT * ((v - (lo + hi) / 2) / width) ** 2
    for key, limit in LIMITS.items():
        v = metrics[key]
        if v != v or v > limit:
            total += ((v - limit) / limit) ** 2 if v == v else 10
    return total


def evaluate(cfg, members):
    m = body_metrics(cfg, members, simulate_body(cfg, members))
    return loss(m), m


def report(metrics: dict) -> None:
    for k, v in metrics.items():
        rng = TARGETS.get(k) or PREDICTABILITY.get(k) or ROUGH.get(k)
        if rng is not None:
            flag = "  ok" if rng[0] <= v <= rng[1] else f"  OUTSIDE {rng}"
        elif k in LIMITS:
            flag = "  ok" if v <= LIMITS[k] else f"  ABOVE LIMIT {LIMITS[k]}"
        else:
            flag = ""
        print(f"  {k:36s} {v:9.4f}{flag}")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    cfg = load_config()
    cfg["n_members"] = n
    members = make_population(cfg)
    best, metrics = evaluate(cfg, members)
    steps = {(s, k): step for s, k, _, _, step in TUNABLE}
    t0 = time.time()
    print(f"start loss {best:.4f}", flush=True)
    for r in range(rounds):
        improved_any = False
        for section, key, lo, hi, _ in TUNABLE:
            for direction in (+1, -1):
                trial = copy.deepcopy(cfg)
                value = cfg["body"][section][key] + direction * steps[(section, key)]
                trial["body"][section][key] = min(hi, max(lo, value))
                try:
                    trial_loss, trial_metrics = evaluate(trial, members)
                except Exception:          # e.g. an invalid combination; skip it
                    continue
                if trial_loss < best - 1e-9:
                    best, metrics, cfg = trial_loss, trial_metrics, trial
                    improved_any = True
                    break
        if not improved_any:
            for k in steps:
                steps[k] /= 2
        print(f"round {r + 1}: loss {best:.4f} ({time.time() - t0:.0f}s)", flush=True)

    print("\nBest parameters:")
    for section, key, lo, hi, _ in TUNABLE:
        v = cfg["body"][section][key]
        edge = "  (AT SEARCH BOUND)" if v in (lo, hi) else ""
        print(f"  {section}.{key}: {v:.4g}{edge}")
    print(f"\nMetrics (seed {cfg['seed']}, {n} members):")
    report(metrics)
    for seed in VALIDATION_SEEDS:
        check = copy.deepcopy(cfg)
        check["seed"] = seed
        _, m = evaluate(check, make_population(check))
        print(f"\nValidation, seed {seed}:")
        report(m)


if __name__ == "__main__":
    main()
