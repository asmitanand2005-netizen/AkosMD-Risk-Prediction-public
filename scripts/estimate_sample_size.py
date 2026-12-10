"""How many members does the generator need for 500 outcome events per task?

The guide (3.2) asks for at least 500 events in the development data. This
script estimates events from the Phase 2 design parameters, so the member
count in docs/design/phase2_disease_model.md comes from code, not a guess.

Diabetes is simulated in a simplified way: members join and leave, attend
roughly annual check-ups, and an onset only becomes an event if a check-up
inside the 12-month horizon catches it while the member is still enrolled.
Hypertension is estimated with explicit low / mid / high assumptions, because
its observation rules are decided later (Phase 4). Every assumption is a
named constant below.

Usage:  python scripts/estimate_sample_size.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from akosmd_risk.synth.targets import DIABETES_AT_JOIN as DIABETES_AT_JOIN_RANGE  # noqa: E402
from akosmd_risk.synth.targets import incidence_targets, prediabetes_share       # noqa: E402

SEED = 20261013
WINDOW_YEARS = 4.75             # 1 Jan 2022 to 30 Sep 2026 (configs/synthetic.yaml)
JOIN_EARLY_SHARE = 0.70         # joined in the first 60 days; the rest over 2 years (config population.join_early_share)
LEAVE_RATE = 0.15               # per year (design section 4)
DIABETES_AT_JOIN = sum(DIABETES_AT_JOIN_RANGE) / 2   # middle of the target (design section 10)
CHECKUP_ATTENDANCE = 0.70       # per year (design section 7)
HAZARD_SPREAD_SD = 0.8          # members differ in risk: lognormal spread (assumption)
HORIZON_DAYS = 365
DEV_SHARE = 0.6                 # share of events left for development after the member and time split (assumption)
TARGET_DEV_EVENTS = 500

# Incidence targets come from the shared module synth/targets.py (design
# section 10), so they are defined once.

def diabetes_events(n_members: int, incidence_per_1000: float, rng) -> dict:
    window = WINDOW_YEARS * 365.25
    early = rng.random(n_members) < JOIN_EARLY_SHARE
    join = np.where(early, rng.uniform(0, 60, n_members), rng.uniform(60, 730, n_members))
    leave = join + rng.exponential(365.25 / LEAVE_RATE, n_members)
    end = np.minimum(leave, window)
    at_risk = rng.random(n_members) >= DIABETES_AT_JOIN

    # Lognormal risk spread, scaled so the average yearly hazard equals the target.
    spread = rng.lognormal(0, HAZARD_SPREAD_SD, n_members)
    hazard = incidence_per_1000 / 1000 * spread / spread.mean()
    onset = join + rng.exponential(365.25 / hazard)

    index_dates = events = 0
    event_members = set()
    for i in np.flatnonzero(at_risk):
        # Check-ups: first 20 to 300 days after joining, then 365 +/- 30 days apart.
        t = join[i] + rng.uniform(20, 300)
        attended = []
        while t < end[i]:
            if rng.random() < CHECKUP_ATTENDANCE:
                attended.append(t)
            t += 365 + rng.uniform(-30, 30)
        for k, idx in enumerate(attended):
            if onset[i] <= idx or idx + HORIZON_DAYS > window:
                break                      # already diabetic, or horizon runs past the data
            caught = any(idx < c <= idx + HORIZON_DAYS and c >= onset[i] for c in attended[k + 1:])
            followed_up = leave[i] >= idx + HORIZON_DAYS
            if caught:
                events += 1
                event_members.add(i)
            if caught or followed_up:
                index_dates += 1
    return {"index_dates": index_dates, "events": events, "event_members": len(event_members)}


def hypertension_events(n_members: int) -> dict:
    """Low / mid / high assumptions for the treated-hypertension task (6-month horizon)."""
    scenarios = {
        #        treated share, uncontrolled episode in 6 months, episode observed by the label rule
        "low":  (0.04, 0.25, 0.30),
        "mid":  (0.06, 0.35, 0.45),
        "high": (0.08, 0.45, 0.60),
    }
    years = WINDOW_YEARS - 0.5          # last 6 months cannot be a full horizon
    out = {}
    for name, (treated, episode, observed) in scenarios.items():
        # Two 6-month prediction windows per treated member per enrolled year.
        enrolled_years = years * (1 - LEAVE_RATE * years / 2)   # rough average time enrolled
        windows = n_members * treated * enrolled_years * 2
        out[name] = round(windows * episode * observed)
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    t = incidence_targets()
    print("Incidence targets for our members (per 1000 person-years)")
    print(f"  normal glucose at start: {t['normal'][0]:.1f} to {t['normal'][1]:.1f}")
    print(f"  prediabetes vs normal rate ratio: {t['ratio'][0]:.2f} to {t['ratio'][1]:.2f}")
    print(f"  prediabetes at start: {t['prediabetes'][0]:.1f} to {t['prediabetes'][1]:.1f}")
    print(f"  everyone without diabetes ({prediabetes_share():.1%} prediabetic): "
          f"{t['overall'][0]:.1f} to {t['overall'][1]:.1f}\n")

    n = 20_000
    print(f"Members simulated: {n:,}\n")
    print("Type 2 diabetes (12-month horizon)")
    needed = {}
    lo, hi = t["overall"]
    for label, inc in [("low", lo), ("mid", (lo + hi) / 2), ("high", hi)]:
        r = diabetes_events(n, inc, rng)
        dev = r["events"] * DEV_SHARE
        needed[label] = int(np.ceil(n * TARGET_DEV_EVENTS / dev / 1000) * 1000)
        print(f"  incidence {inc:4.1f} per 1000 py ({label}): {r['events']:>4} events "
              f"({r['event_members']} members) from {r['index_dates']:,} prediction dates; "
              f"about {dev:.0f} for development; members needed for {TARGET_DEV_EVENTS}: {needed[label]:,}")
    print("\nUncontrolled hypertension (6-month horizon, rough)")
    for label, ev in hypertension_events(n).items():
        dev = ev * DEV_SHARE
        print(f"  {label:>4}: about {ev:,} events, {dev:.0f} for development")
    print(f"\nRecommended members (diabetes, mid incidence): {needed['mid']:,}; "
          f"to be safe at low incidence: {needed['low']:,}")


if __name__ == "__main__":
    main()
