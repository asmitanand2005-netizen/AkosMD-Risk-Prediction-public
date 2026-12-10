"""The realism report, the Phase 2 check (design section 7c, revised 14 Oct 2026)."""
import re

import pytest

from akosmd_risk.synth.body import simulate_body
from akosmd_risk.synth.body_metrics import PREDICTABILITY, ROUGH, TARGETS, body_metrics
from akosmd_risk.synth.care import simulate_care
from akosmd_risk.synth.care_metrics import CARE_TARGETS
from akosmd_risk.synth.config import load_config
from akosmd_risk.synth.export import export_raw
from akosmd_risk.synth.population import make_population
from akosmd_risk.synth.realism import (NEAR, OK, OUTSIDE, RATES, build_report, fmt, measure_all, pool_body,
                                       rate_interval, rate_verdict, verdict)
from akosmd_risk.synth.targets import POPULATION_TARGETS


@pytest.fixture(scope="module")
def measured():
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = 1_200, 7
    members = make_population(cfg)
    body = simulate_body(cfg, members)
    care = simulate_care(cfg, members, body)
    return {7: measure_all(cfg, members, body, care, export_raw(cfg, members, body, care))}


@pytest.fixture(scope="module")
def body_runs():
    runs = {}
    for seed in (8, 9):
        cfg = load_config()
        cfg["n_members"], cfg["seed"] = 3_000, seed
        members = make_population(cfg)
        runs[seed] = body_metrics(cfg, members, simulate_body(cfg, members))
    return runs


@pytest.fixture(scope="module")
def report(measured, body_runs):
    return build_report(measured, body_runs, 3_000)


def line_for(report, name):
    return next((ln for ln in report.splitlines() if ln.startswith(f"| {name} |")), None)


def test_every_target_appears_with_the_value_the_code_measured(report, measured, body_runs):
    m = measured[7]
    pooled = pool_body(body_runs)
    for targets, values in ((POPULATION_TARGETS, m["population"]), (CARE_TARGETS, m["care"]),
                            (TARGETS, pooled), (PREDICTABILITY, pooled), (ROUGH, pooled)):
        for name in targets:
            line = line_for(report, name)
            assert line is not None, name
            assert f"| {fmt(values[name])} |" in line, (name, line)


def test_outcome_counts_and_spreads_appear(report, measured):
    m = measured[7]
    for name, value in m["outcomes"].items():
        assert f"| {name} | {value:,d} |" in report
    for label in m["spreads"]["measure"]:
        assert f"| {label} |" in report
    assert "### Summary" in report and "not label events" in report


def test_clean_values_are_all_physiologically_plausible(measured):
    assert (measured[7]["spreads"]["outside_plausible"] == 0).all()


def test_pooled_incidence_is_total_events_over_total_person_years():
    runs = {1: {"events_all": 10, "years_all": 1000.0, "events_normal": 2, "years_normal": 600.0,
                "events_prediabetes": 8, "years_prediabetes": 400.0, "incidence_all": 10.0},
            2: {"events_all": 30, "years_all": 1000.0, "events_normal": 4, "years_normal": 600.0,
                "events_prediabetes": 26, "years_prediabetes": 400.0, "incidence_all": 30.0}}
    p = pool_body(runs)
    assert p["incidence_all"] == pytest.approx(20.0) and p["events_all"] == 40
    assert p["incidence_normal"] == pytest.approx(5.0) and p["incidence_prediabetes"] == pytest.approx(42.5)


def test_rate_verdicts_allow_for_sampling_error():
    """Design 7c (revised): outside only if the whole 95% interval lies beyond the accepted limit."""
    # incidence_all: target 4.5 to 11.8, accepted up to 11.8 + 0.20 x 7.3 = 13.26
    assert rate_verdict("incidence_all", 10.0, 500, 4.5, 11.8) == OK
    assert rate_verdict("incidence_all", 13.5, 400, 4.5, 11.8) == NEAR        # interval reaches 13.26
    assert rate_verdict("incidence_all", 16.0, 2000, 4.5, 11.8) == OUTSIDE    # whole interval beyond
    lo, hi = rate_interval(16.0, 2000)
    assert lo > 13.26 and hi > lo
    assert rate_verdict("incidence_all", 3.0, 2000, 4.5, 11.8) == OUTSIDE, "no named slack on the wrong side"


def test_verdicts():
    assert verdict("share_women", 0.35, 0.30, 0.40) == OK
    assert verdict("share_women", 0.41, 0.30, 0.40) == OUTSIDE, "unnamed targets get no slack"
    assert verdict("controlled_among_treated_htn", 0.60, 0.44, 0.56) == NEAR
    assert verdict("controlled_among_treated_htn", 0.70, 0.44, 0.56) == OUTSIDE


def test_population_targets_hold_on_a_large_population():
    """The population targets the report uses (one definition, in targets.py)."""
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = 20_000, 11
    from akosmd_risk.synth.realism import population_metrics
    m = population_metrics(cfg, make_population(cfg))
    for name, (lo, hi) in POPULATION_TARGETS.items():
        assert lo <= m[name] <= hi, (name, m[name])


def test_no_evidence_is_never_a_near_miss():
    assert rate_verdict("incidence_all", 0.0, 0, 4.5, 11.8) == OUTSIDE
    assert rate_verdict("incidence_all", float("nan"), 100, 4.5, 11.8) == OUTSIDE


def test_the_accepted_limit_applies_only_on_its_named_side():
    """incidence_all may miss above (to 13.26); below, the limit is the range edge, with sampling slack only."""
    assert rate_verdict("incidence_all", 4.4, 50, 4.5, 11.8) == NEAR          # interval reaches 4.5
    assert rate_verdict("incidence_all", 4.0, 5000, 4.5, 11.8) == OUTSIDE     # whole interval below 4.5


def test_pooling_weights_seeds_by_their_person_years():
    runs = {1: {"events_all": 10, "years_all": 1000.0, "events_normal": 2, "years_normal": 600.0,
                "events_prediabetes": 8, "years_prediabetes": 400.0},
            2: {"events_all": 30, "years_all": 2000.0, "events_normal": 4, "years_normal": 1600.0,
                "events_prediabetes": 26, "years_prediabetes": 400.0}}
    p = pool_body(runs)
    assert p["incidence_all"] == pytest.approx(1000 * 40 / 3000), "not the mean of the seeds' rates (15.0)"
    assert p["incidence_normal"] == pytest.approx(1000 * 6 / 2200)
    assert p["years_all"] == 3000.0 and p["events_all"] == 40


def test_summary_counts_equal_the_counted_verdicts(report, measured):
    counted = set(POPULATION_TARGETS) | set(TARGETS) | set(PREDICTABILITY) | set(CARE_TARGETS)
    cells, seen = [], set()
    for ln in report.splitlines():
        m = re.match(r"\| (\w+) \| [-\d.]+ to [-\d.]+ \|", ln)       # target tables (2d rows start with a rate)
        if m and m.group(1) in counted and m.group(1) not in seen:
            seen.add(m.group(1))
            cells.append(ln.rstrip(" |").split("|")[-1].strip())
    assert seen == counted
    cells += [OK if x == 0 else OUTSIDE for x in measured[7]["spreads"]["outside_plausible"]]
    summary = re.search(r"(\d+) ok, (\d+) accepted near-miss, (\d+) outside", report)
    assert tuple(map(int, summary.groups())) == (cells.count(OK), cells.count(NEAR), cells.count(OUTSIDE))


def test_section_2d_prints_the_pooled_intervals(report, body_runs):
    p = pool_body(body_runs)
    section = report.split("### 2d.")[1].split("###")[0]
    for name, group in RATES.items():
        k = int(p[f"events_{group}"])
        lo, hi = rate_interval(p[name], k)
        assert f"| {name} | {fmt(p[name])} | {k:,d} | {fmt(lo)} to {fmt(hi)} |" in section
    assert report.index("### 2d.") < report.index("### 3. Care")


def test_bmi_limitation_quotes_the_measured_and_true_ratios(report, body_runs):
    """The known-limitation sentence on BMI prints the code's own spans across the fresh seeds."""
    line = next(ln for ln in report.splitlines() if ln.startswith("- The measured BMI ratio"))
    for key in ("ratio_bmi_28_plus_vs_below_23", "true_ratio_bmi_28_plus_vs_below_23", "measured_cases_per_true_onset"):
        values = [r[key] for r in body_runs.values()]
        assert f"{fmt(min(values))} to {fmt(max(values))}" in line, key
