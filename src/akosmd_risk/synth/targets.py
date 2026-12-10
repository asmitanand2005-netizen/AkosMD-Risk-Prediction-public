"""Realism targets for the generator (design section 10), defined once.

Used by synth/body_metrics.py (calibration and tests) and by
scripts/estimate_sample_size.py, so a target can never be typed twice and
drift apart.

Diabetes incidence is for HbA1c-defined groups, per 1000 person-years:
- normal (HbA1c below 5.7%): CARRS Chennai, median age 36, 0.41% to 0.45% a
  year from normal to diabetes (Narayan 2024), shaded down for younger
  employees (research judgement);
- prediabetes (5.7% to 6.4%): Morris 2013 meta-analysis 35.6 for 6.0% to
  6.4%; Toranomon HbA1c-only about 15; Kawahara 2015 about 28 at 5.8% to
  5.9% (research judgement).
The overall rate is derived from the two group rates and the prediabetes
share, so the three cannot contradict each other.
"""
from __future__ import annotations

DIABETES_AT_JOIN = (0.06, 0.10)       # INDIAB urban 16.4% (adults 20+), scaled down for younger members (assumption)
PREDIABETES_AT_JOIN = (0.15, 0.21)    # INDIAB 15.4% (OGTT) to 21.0% (HbA1c)
MEAN_GLYC_NO_DIABETES = (5.1, 5.6)    # INDIAB-12, CURES
HYPERTENSION_AT_JOIN = (0.15, 0.25)   # between INDIAB urban 40.7% (all ages) and 12.1% at 18 to 25 (assumption)

# Who the members are (design section 10).
POPULATION_TARGETS = {
    "share_women": (0.30, 0.40),             # 35% (NASSCOM)
    "aged_30_or_under": (0.45, 0.55),        # Infosys 50.7%, TCS 47.7%
    "mean_bmi": (23.5, 24.5),                # INDIAB urban 24.0
    "bmi_25_plus": (0.35, 0.45),             # INDIAB urban 39.6%
    "leaving_rate_per_year": (0.12, 0.18),   # Aon, TCS, Infosys
}
MIN_EVENTS_PER_TASK = 500                    # guide 3.2

NORMAL_RATES = (2.0, 5.0)
PREDIABETES_RATES = (15.0, 40.0)


# Accepted near-misses (user decisions, 13 Oct 2026). Measured study-style,
# the calibrated body cannot hit every target at once. Only the targets named
# here may miss, only on the named side, and only by up to the stated share of
# the range's width: the worst value over four seeds
# (docs/study/calibration_check_2c.txt) plus a margin of 0.05. Every other
# target must stay inside its range. The targets themselves are unchanged.
ACCEPTED_NEAR_MISSES = {
    "diabetes_at_join": ("below", 0.16),          # worst 0.11 of the width
    "incidence_all": ("above", 0.20),             # worst 0.15
    "incidence_normal": ("above", 0.05),          # worst 0.00 (on the edge)
    "incidence_prediabetes": ("above", 0.28),     # worst 0.23
    "auroc_hba1c_next_visit": ("above", 0.13),    # worst 0.08
    "auroc_hba1c_confirmed": ("above", 0.21),     # worst 0.16, i.e. up to 0.939 against a 0.92 line
    # Care layer (step 2d): measured 0.601 and 0.637, then 0.597 and 0.604 after step 2e moved
    # repeat tests to the morning (care_check_2d.txt); see DECISIONS 2026-10-13.
    "controlled_among_treated_htn": ("above", 0.75),  # worst 0.64 of the width; up to 0.65 against 0.56
}
# Teenage onset: limit 0.1% of members; observed 0.10% to 0.13% on four seeds.
ACCEPTED_TEEN_ONSET = 0.0015


def within_tolerance(name: str, value: float, low: float, high: float) -> bool:
    """Inside [low, high], or a named near-miss within its accepted slack on its side."""
    if low <= value <= high:
        return True
    if name not in ACCEPTED_NEAR_MISSES:
        return False
    side, share = ACCEPTED_NEAR_MISSES[name]
    slack = share * (high - low)
    return (side == "below" and low - slack <= value < low) or (side == "above" and high < value <= high + slack)


def prediabetes_share() -> float:
    """Prediabetes among members without diabetes, at the middle of both joining targets."""
    pre = sum(PREDIABETES_AT_JOIN) / 2
    dm = sum(DIABETES_AT_JOIN) / 2
    return pre / (1 - dm)


def incidence_targets() -> dict:
    """Low and high incidence targets per 1000 person-years."""
    p = prediabetes_share()
    overall = [(1 - p) * NORMAL_RATES[i] + p * PREDIABETES_RATES[i] for i in (0, 1)]
    ratio = [PREDIABETES_RATES[0] / NORMAL_RATES[1], PREDIABETES_RATES[1] / NORMAL_RATES[0]]
    return {"normal": list(NORMAL_RATES), "prediabetes": list(PREDIABETES_RATES), "overall": overall,
            "ratio": ratio}


def body_targets() -> dict:
    """Targets the body calibration must hit: name -> (low, high)."""
    inc = incidence_targets()
    return {
        "diabetes_at_join": DIABETES_AT_JOIN,
        "prediabetes_at_join": PREDIABETES_AT_JOIN,
        "mean_glyc_no_diabetes": MEAN_GLYC_NO_DIABETES,
        "incidence_all": tuple(round(x, 1) for x in inc["overall"]),
        "incidence_normal": NORMAL_RATES,
        "incidence_prediabetes": PREDIABETES_RATES,
        "hypertension_at_join": HYPERTENSION_AT_JOIN,
    }
