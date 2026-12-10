"""Step 2c: the body layer (hidden blood sugar and blood pressure)."""
import copy

import numpy as np
import pandas as pd
import pytest

from akosmd_risk.synth.body import epoch_seconds, simulate_body
from akosmd_risk.synth.body_metrics import TARGETS, body_metrics, misses
from akosmd_risk.synth.config import load_config, window
from akosmd_risk.synth.population import make_population


def setup(n=3_000, seed=5, changes=None):
    """Simulate a small population; `changes` maps (section, key) to a new body parameter."""
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = n, seed
    for (section, key), value in (changes or {}).items():
        cfg["body"][section][key] = value
    members = make_population(cfg)
    return cfg, members, simulate_body(cfg, members)


@pytest.fixture(scope="module")
def sim():
    return setup()


def rolling3(arr):
    """3-month averages, where column t averages months t-2..t (first two columns use fewer)."""
    c = np.cumsum(np.pad(arr.astype(float), ((0, 0), (3, 0))), axis=1)
    sums = c[:, 3:] - c[:, :-3]
    counts = np.minimum(np.arange(1, arr.shape[1] + 1), 3)
    return sums / counts


# ---------------------------------------------------------------- structure

def test_shapes_and_window(sim):
    cfg, members, body = sim
    n, m = len(members), len(body.months)
    for arr in (body.glyc_trend, body.glyc_fluct, body.sbp_trend, body.sbp_fluct):
        assert arr.shape == (n, m) and arr.dtype == np.float32
        assert np.isfinite(arr).all()
    start, end = window(cfg)
    assert body.months[0] <= start < body.months[1]
    assert body.months[-1] <= end
    assert m == 57          # Jan 2022 to Sep 2026
    assert len(body.members) == n
    assert (body.members["member_idx"].to_numpy() == members["member_idx"].to_numpy()).all()


def test_month_index(sim):
    _, _, body = sim
    when = [body.months[0], body.months[5] + pd.Timedelta(days=3), body.months[0] - pd.Timedelta(days=1)]
    assert list(body.month_index(when)) == [0, 5, -1]


def test_epoch_seconds_ignores_the_internal_time_unit():
    t = pd.DatetimeIndex(["2024-03-01 10:00"], tz="UTC")
    assert epoch_seconds(t.as_unit("ns"))[0] == epoch_seconds(t.as_unit("us"))[0] == epoch_seconds(t.as_unit("s"))[0]


# ---------------------------------------------------------------- reproducibility

def test_same_seed_same_body():
    _, _, a = setup(n=500, seed=8)
    _, _, b = setup(n=500, seed=8)
    assert np.array_equal(a.glyc_trend, b.glyc_trend) and np.array_equal(a.sbp_fluct, b.sbp_fluct)
    pd.testing.assert_frame_equal(a.members, b.members)


def test_adding_members_does_not_change_existing_bodies():
    _, _, small = setup(n=500, seed=8)
    _, _, large = setup(n=501, seed=8)
    assert np.array_equal(small.glyc_trend, large.glyc_trend[:500])
    assert np.array_equal(small.glyc_fluct, large.glyc_fluct[:500])
    assert np.array_equal(small.sbp_fluct, large.sbp_fluct[:500])
    pd.testing.assert_frame_equal(small.members, large.members.iloc[:500])


def test_an_older_member_does_not_change_anyone_else():
    """Streams are named by calendar month, so a new oldest member (who moves
    the start of the simulation earlier) cannot re-roll the others."""
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = 300, 8
    members = make_population(cfg)
    base = simulate_body(cfg, members)
    older = members.copy()
    older.loc[0, "birth_date"] = older.loc[0, "birth_date"] - pd.Timedelta(days=int(25 * 365.25))
    older.loc[0, "age_at_join"] = older.loc[0, "age_at_join"] + 25
    moved = simulate_body(cfg, older)
    assert np.array_equal(base.glyc_fluct[1:], moved.glyc_fluct[1:])
    assert np.array_equal(base.glyc_trend[1:], moved.glyc_trend[1:])
    assert np.array_equal(base.sbp_fluct[1:], moved.sbp_fluct[1:])


# ---------------------------------------------------------------- onset rules

def test_diabetes_onset_is_the_first_month_either_3_month_average_crosses(sim):
    cfg, _, body = sim
    g = cfg["body"]["glycaemia"]
    hit = (rolling3(body.glycaemia()) >= g["onset_level"] - 1e-4) | (rolling3(body.fpg()) >= g["fpg_onset"] - 1e-3)
    onset_col = body.month_index(body.members["dm_onset_at"].fillna(body.months[0] - pd.Timedelta(days=1)))
    for i in range(len(body.members)):
        c = onset_col[i]
        if c >= 2:                       # onset inside the window with a full 3-month history
            assert hit[i, c] and not hit[i, 2:c].any(), i
        elif pd.isna(body.members["dm_onset_at"].iloc[i]):
            assert not hit[i, 2:].any(), i                    # never reached: never crossed


def test_onset_dates_are_month_starts(sim):
    _, _, body = sim
    for col in ("dm_onset_at", "htn_onset_at", "decline_start_at"):
        t = body.members[col].dropna()
        local = t.dt.tz_convert("Asia/Kolkata")
        assert ((local.dt.day == 1) & (local.dt.hour == 0) & (local.dt.minute == 0)).all(), col


def test_a_decline_acts_from_the_following_month():
    """The month a decline is drawn, the trend still rises only by the drift."""
    cfg, members, body = setup(n=5_000, seed=6)
    drift = cfg["body"]["glycaemia"]["drift_per_year"] / 12
    started = body.month_index(body.members["decline_start_at"].fillna(body.months[0] - pd.Timedelta(days=1)))
    rows = np.flatnonzero((started >= 1) & (started + 1 < len(body.months)))
    assert len(rows) > 10
    s = started[rows]
    step_in_start_month = body.glyc_trend[rows, s] - body.glyc_trend[rows, s - 1]
    step_next_month = body.glyc_trend[rows, s + 1] - body.glyc_trend[rows, s]
    assert np.allclose(step_in_start_month, drift, atol=1e-4)
    assert (step_next_month > drift + 1e-4).mean() > 0.9   # a few declines stop at once


def test_hypertension_onset_matches_its_rule(sim):
    cfg, _, body = sim
    bp = cfg["body"]["blood_pressure"]
    hit = (rolling3(body.sbp()) >= bp["onset_sbp"] - 1e-3) | (rolling3(body.dbp()) >= bp["onset_dbp"] - 1e-3)
    onset_col = body.month_index(body.members["htn_onset_at"].fillna(body.months[0] - pd.Timedelta(days=1)))
    for i in range(len(body.members)):
        c = onset_col[i]
        if c >= 2:
            assert hit[i, c] and not hit[i, 2:c].any(), i
        elif pd.isna(body.members["htn_onset_at"].iloc[i]):
            assert not hit[i, 2:].any(), i


def test_state_at_joining_agrees_with_onset_dates(sim):
    cfg, members, body = sim
    g = cfg["body"]["glycaemia"]
    b = body.members
    joined = members["joined_at"]
    has_dm = b["dm_onset_at"].notna() & (b["dm_onset_at"] <= joined)
    assert ((b["glyc_state_at_join"] == "diabetes") == has_dm).all()
    pre = b["glyc_state_at_join"] == "prediabetes"
    assert (b.loc[pre, "glyc_at_join"] >= g["prediabetes_level"]).all()
    # Same yardstick as onset: nobody below diabetes at joining has a diabetic 3-month average.
    not_dm = b["glyc_state_at_join"] != "diabetes"
    assert (b.loc[not_dm, "glyc_at_join"] < g["onset_level"]).all()
    assert (b.loc[not_dm, "fpg_at_join"] < g["fpg_onset"]).all()
    assert (b["htn_at_join"] == (b["htn_onset_at"].notna() & (b["htn_onset_at"] <= joined))).all()


def test_onsets_happen_after_age_18(sim):
    _, members, body = sim
    age20 = members["birth_date"] + pd.Timedelta(days=18 * 365.25)
    for col in ("dm_onset_at", "htn_onset_at"):
        t = body.members[col]
        assert (t.dropna() >= age20[t.notna()] - pd.Timedelta(days=31)).all(), col


def test_almost_no_teenage_diabetes():
    cfg, members, body = setup(n=30_000, seed=9)
    m = body_metrics(cfg, members, body)
    from akosmd_risk.synth.targets import ACCEPTED_TEEN_ONSET
    assert m["diabetes_onset_before_20"] < ACCEPTED_TEEN_ONSET


def test_true_fpg_never_below_the_floor(sim):
    cfg, _, body = sim
    assert body.fpg().min() >= cfg["body"]["glycaemia"]["fpg_floor"] - 1e-3


def test_shared_formulas_match_the_body(sim):
    """The care layer will reuse these on treated values, so they must be the body's own."""
    from akosmd_risk.synth.body import dbp_from_sbp, fpg_from_glycaemia
    cfg, _, body = sim
    g, bp = cfg["body"]["glycaemia"], cfg["body"]["blood_pressure"]
    assert np.allclose(fpg_from_glycaemia(body.glycaemia(), body.fpg_offset[:, None], g), body.fpg())
    assert np.allclose(dbp_from_sbp(body.sbp(), body.dbp_offset[:, None], bp), body.dbp())


def test_a_stopped_decline_never_restarts():
    """After a decline stops, the trend only drifts: no month rises faster than the drift."""
    cfg, members, body = setup(n=5_000, seed=6)
    drift = cfg["body"]["glycaemia"]["drift_per_year"] / 12
    stopped = body.month_index(body.members["decline_stop_at"].fillna(body.months[0] - pd.Timedelta(days=1)))
    rows = np.flatnonzero(stopped >= 0)
    assert len(rows) > 10
    for i in rows:
        steps = np.diff(body.glyc_trend[i, stopped[i]:].astype(float))
        assert (steps <= drift + 1e-4).all(), i


def test_simulated_study_visits_are_12_months_apart(sim):
    """Visit v is in the joining month plus 12 x v; checked by reproducing one measurement."""
    from akosmd_risk.synth.body_metrics import STUDY_VISITS, simulated_study
    from akosmd_risk.synth.rng import stream
    cfg, members, body = sim
    s = simulated_study(cfg, members, body)
    j = body.month_index(members["joined_at"])
    cv = cfg["measurement"]["study"]["hba1c_cv"]
    i = int(np.flatnonzero(s["attended"][:, STUDY_VISITS - 1])[0])
    for v in range(STUDY_VISITS):
        z = stream(cfg["seed"], "body", f"metrics_visit_{v}_hba1c").standard_normal(len(members))[i]
        expected = body.glycaemia()[i, j[i] + 12 * v] * (1 + cv * z)
        assert np.isclose(s["hba1c"][i, v], expected), v


def test_cap_holds_when_declines_are_fast():
    """With the calibrated settings nobody gets near the cap, so force it:
    very fast declines that never stop must still stop rising at the cap."""
    cfg, _, body = setup(n=2_000, seed=12, changes={("glycaemia", "decline_speed_mean"): 6.0,
                                                    ("glycaemia", "decline_stop_rate"): 0.0,
                                                    ("glycaemia", "decline_rate"): 0.2})
    cap = cfg["body"]["glycaemia"]["cap"]
    assert body.glyc_trend.max() <= cap + 1e-4
    assert (body.glyc_trend >= cap - 1e-4).any(), "the forced setting must actually reach the cap"


def test_trend_never_exceeds_the_cap(sim):
    cfg, _, body = sim
    assert body.glyc_trend.max() <= cfg["body"]["glycaemia"]["cap"] + 1e-4


# ---------------------------------------------------------------- effects point the right way

def test_more_declines_mean_more_diabetes():
    cfg, members, slow = setup(n=4_000, seed=2)
    _, _, fast = setup(n=4_000, seed=2, changes={("glycaemia", "decline_rate"): cfg["body"]["glycaemia"]["decline_rate"] * 3})
    assert (fast.members["glyc_state_at_join"] == "diabetes").mean() > (slow.members["glyc_state_at_join"] == "diabetes").mean()


def test_family_history_effect_switches_off():
    cfg, members, body = setup(n=20_000, seed=3, changes={("glycaemia", "fam_hx_effect"): 0.0})
    fh = members["fam_hx_diabetes"].to_numpy()
    dm = (body.members["glyc_state_at_join"] == "diabetes").to_numpy()
    assert abs(dm[fh].mean() - dm[~fh].mean()) < 0.015, "with no effect, family history should not matter"


def test_risk_factors_raise_true_diabetes_with_the_calibrated_settings():
    """Direction of each risk factor on TRUE onsets (no measurement noise, which
    dilutes measured ratios because noise cases hit everyone alike)."""
    from akosmd_risk.synth.population import SECONDS_PER_YEAR
    cfg, members, body = setup(n=30_000, seed=4)
    _, end = window(cfg)
    b = body.members
    joined, stop, onset = members["joined_at"], members["left_at"].fillna(end), b["dm_onset_at"]
    at_risk = (b["glyc_state_at_join"] != "diabetes").to_numpy()
    event = (onset.notna() & (onset > joined) & (onset <= stop)).to_numpy() & at_risk
    t_stop = stop.where(~(onset.notna() & (onset > joined) & (onset < stop)), onset)
    years = ((t_stop - joined).dt.total_seconds() / SECONDS_PER_YEAR).to_numpy() * at_risk

    def ratio(mask, ref):
        return (event[mask].sum() / years[mask].sum()) / (event[ref].sum() / years[ref].sum())

    fh = members["fam_hx_diabetes"].to_numpy()
    bmi, age = members["bmi_at_join"].to_numpy(), members["age_at_join"].to_numpy()
    assert ratio(fh, ~fh) > 1.5
    assert ratio(bmi >= 28, bmi < 23) > 1.3
    assert ratio(age >= 40, age < 30) > 1.2
    m = body_metrics(cfg, members, body)
    assert 4 < m["ratio_prediabetes_vs_normal"] < 20     # studies: about 5 to 10


def test_auroc_on_known_cases():
    from akosmd_risk.synth.body_metrics import auroc
    assert auroc(np.array([1, 2, 3, 4]), np.array([0, 0, 1, 1])) == 1.0
    assert auroc(np.array([4, 3, 2, 1]), np.array([0, 0, 1, 1])) == 0.0
    assert auroc(np.array([1, 1, 1, 1]), np.array([0, 1, 0, 1])) == 0.5      # ties count half
    assert auroc(np.array([1, 3, 2, 4]), np.array([0, 1, 0, 1])) == 1.0
    assert np.isnan(auroc(np.array([1, 2]), np.array([0, 0])))


def test_simulated_study_visits_respect_enrolment(sim):
    from akosmd_risk.synth.body_metrics import STUDY_VISITS, simulated_study
    cfg, members, body = sim
    s = simulated_study(cfg, members, body)
    _, end = window(cfg)
    j = body.month_index(members["joined_at"])
    stop = members["left_at"].fillna(end)
    for v in range(STUDY_VISITS):
        col = j + 12 * v
        att = s["attended"][:, v]
        assert (col[att] < len(body.months)).all(), "no visit after the window"
        visit_month = body.months[np.clip(col, 0, len(body.months) - 1)]
        assert (visit_month[att] <= stop[att].to_numpy()).all(), "no visit after leaving"
    assert s["attended"][:, 0].all(), "everyone has a baseline visit"
    assert (s["hba1c"] > 3).all() and (s["fpg"] > 40).all()


@pytest.mark.parametrize("seed", [3, 7])
def test_predictability_is_realistic_with_the_calibrated_settings(seed):
    """Rule 5: the baseline HbA1c must not predict next year's diabetes almost perfectly,
    neither against single tests nor against confirmed cases (accepted near-misses
    in synth/targets.py)."""
    from akosmd_risk.synth.body_metrics import PREDICTABILITY
    from akosmd_risk.synth.targets import within_tolerance
    cfg, members, body = setup(n=40_000, seed=seed)
    m = body_metrics(cfg, members, body)
    for key, rng in PREDICTABILITY.items():
        assert within_tolerance(key, m[key], *rng), (key, m[key])
    assert m["next_visit_cases"] > 100 and m["confirmed_cases"] > 30


def test_men_have_more_hypertension(sim):
    _, members, body = sim
    male = (members["sex"] == "M").to_numpy()
    htn = body.members["htn_at_join"].to_numpy()
    assert htn[male].mean() > htn[~male].mean()


# ---------------------------------------------------------------- calibration

@pytest.mark.parametrize("seed", [42, 2])
def test_calibrated_body_stays_within_the_accepted_tolerance(seed):
    """Every target inside its range, except the named near-misses, which may
    miss only on their side and only by their accepted slack (synth/targets.py)."""
    from akosmd_risk.synth.targets import within_tolerance
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = 40_000, seed
    members = make_population(cfg)
    m = body_metrics(cfg, members, simulate_body(cfg, members))
    assert set(TARGETS) <= set(m)
    too_far = {k: (m[k], rng) for k, rng in TARGETS.items() if not within_tolerance(k, m[k], *rng)}
    assert too_far == {}, too_far


def test_tolerance_is_narrow_enough_to_catch_drift():
    from akosmd_risk.synth.targets import ACCEPTED_NEAR_MISSES, within_tolerance
    side, share = ACCEPTED_NEAR_MISSES["incidence_prediabetes"]
    assert side == "above"
    assert within_tolerance("incidence_prediabetes", 40 + 0.9 * share * 25, 15, 40)
    assert not within_tolerance("incidence_prediabetes", 40 + 1.1 * share * 25, 15, 40)
    assert not within_tolerance("incidence_prediabetes", 14.0, 15, 40), "wrong side is never accepted"
    assert not within_tolerance("mean_glyc_no_diabetes", 5.61, 5.1, 5.6), "unnamed targets get no slack"
    assert not within_tolerance("incidence_normal", 1.9, 2.0, 5.0), "a met target falling off its range fails"


