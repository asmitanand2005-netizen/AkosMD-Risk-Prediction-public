"""Step 8b: the Phase 8 check (docs/design/phase8_explanations.md section 6; K6) on a hand-built model whose true
directions are known: blood sugar and age raise the risk, the visit count lowers it, and the flag raises it."""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.explain import check as K
from akosmd_risk.explain import contributions as C
from akosmd_risk.models.data import model_settings
from akosmd_risk.models.logistic import make_model

S = model_settings()
SETTINGS = {"floor": 0.01, "flag_share": 0.25, "range_percentiles": [5, 95]}
PLATT = {"slope": 1.0, "intercept": 0.0}
FAMILIES = {"Blood sugar": {"members": ["lab_hba1c_last", "lab_fpg_last", "lab_prediabetic_last"],
                            "anchors": ["lab_hba1c_last", "lab_fpg_last"]}}


def rows(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 1, n)                                            # the hidden glycaemia
    hba1c = pd.Series(5.6 + 0.4 * g + rng.normal(0, 0.1, n)).mask(rng.random(n) < 0.2)
    fpg = pd.Series(98 + 10 * g + rng.normal(0, 3, n)).mask(rng.random(n) < 0.2)
    visits = rng.integers(0, 6, n).astype(float)
    age = rng.integers(21, 65, n).astype(float)
    flag = (rng.random(n) < 0.3).astype(int)
    lp = -3 + 1.2 * g - 0.4 * visits + 0.04 * (age - 40) + 0.7 * flag
    return pd.DataFrame({"lab_hba1c_last": hba1c, "lab_hba1c_last_missing": hba1c.isna().astype(int),
                         "lab_fpg_last": fpg, "lab_fpg_last_missing": fpg.isna().astype(int),
                         "lab_prediabetic_last": flag, "kiosk_visits_n": visits, "demo_age": age,
                         "label": (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(int)})


COLS = ["lab_hba1c_last", "lab_hba1c_last_missing", "lab_fpg_last", "lab_fpg_last_missing", "lab_prediabetic_last",
        "kiosk_visits_n", "demo_age"]
TRUE = {"lab_hba1c_last": {"expected": "higher"}, "lab_fpg_last": {"expected": "higher"},
        "lab_prediabetic_last": {"expected": "higher"}, "kiosk_visits_n": {"expected": "lower"},
        "demo_age": {"expected": "higher"}}


@pytest.fixture(scope="module")
def world():
    dev, test = rows(), rows(seed=1)
    saved = {"model": make_model(1.0, S).fit(dev[COLS], dev["label"]), "columns": COLS}
    dc = C.logistic(saved, dev).contributions
    tc = C.logistic(saved, test, background=dev).contributions
    return saved, dev, test, dc, tc


def run(world, declared, families=FAMILIES, settings=SETTINGS, members=False):
    """The check's unit rows (with `members`, the family members' reported rows instead)."""
    saved, dev, test, dc, tc = world
    r = K.phase8_check(saved, PLATT, dev, test, dc, tc, declared, families, settings)
    return r[(r["family"] != "") == members].set_index("unit")


# ---------------------------------------------------------------- units

def test_a_family_is_a_unit_only_with_two_members_in_the_model():
    u = K.units(["lab_hba1c_last", "lab_fpg_last", "demo_age"], FAMILIES)
    assert u == {"Blood sugar": ["lab_hba1c_last", "lab_fpg_last"], "demo_age": ["demo_age"]}
    assert K.units(["lab_hba1c_last", "demo_age"], FAMILIES) == {"lab_hba1c_last": ["lab_hba1c_last"],
                                                                 "demo_age": ["demo_age"]}


# ---------------------------------------------------------------- the check passes on the true directions

def test_the_true_declarations_pass(world):
    r = run(world, TRUE)
    assert set(r.index) == {"Blood sugar", "kiosk_visits_n", "demo_age"}
    assert (r["verdict"] == "pass").all(), r[["verdict", "problems"]]
    assert r.loc["Blood sugar", "features"] == "lab_hba1c_last, lab_fpg_last, lab_prediabetic_last"


def test_a_wrong_declaration_is_a_mismatch_with_every_reason(world):
    wrong = {**TRUE, "demo_age": {"expected": "lower"}}
    r = run(world, wrong)
    assert r.loc["demo_age", "verdict"] == "mismatch"
    assert "direction on development rows" in r.loc["demo_age", "problems"]
    assert "perturbation" in r.loc["demo_age", "problems"]
    assert "curve against the declaration" in r.loc["demo_age", "problems"]
    assert (r.drop(index="demo_age")["verdict"] == "pass").all()


def test_a_family_needs_both_anchors(world):
    """Declaring the fasting glucose anchor "lower" makes the family's anchors disagree, so it is not judged."""
    mixed = {**TRUE, "lab_fpg_last": {"expected": "lower"}}
    assert run(world, mixed).loc["Blood sugar", "verdict"] == "reported"


def test_a_count_declared_lower_is_judged_through_its_perturbation(world):
    r = run(world, TRUE)
    assert r.loc["kiosk_visits_n", "perturbation_change"] < 0
    assert r.loc["demo_age", "perturbation_change"] > 0


# ---------------------------------------------------------------- what is not judged

def test_none_ambiguous_and_tiny_units_are_reported_not_judged(world):
    r = run(world, {**TRUE, "demo_age": {"expected": "none"}, "kiosk_visits_n": {"expected": "ambiguous"}})
    assert r.loc["demo_age", "verdict"] == "reported" and r.loc["kiosk_visits_n", "verdict"] == "reported"
    big_floor = run(world, TRUE, settings={**SETTINGS, "floor": 100.0})
    assert (big_floor["verdict"] == "reported").all()
    assert run(world, {}).loc["demo_age", "verdict"] == "reported"          # undeclared means no expectation


# ---------------------------------------------------------------- the parts

def test_rank_sign_is_zero_when_undefined():
    assert K.rank_sign(pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0, 4.0])) == 1
    assert K.rank_sign(pd.Series([1.0, 2.0, 3.0]), pd.Series([3.0, 2.0, 1.0])) == -1
    assert K.rank_sign(pd.Series([1.0, 1.0, 1.0]), pd.Series([1.0, 2.0, 3.0])) == 0
    assert K.rank_sign(pd.Series([1.0, np.nan]), pd.Series([1.0, 2.0])) == 0


def test_kinds_of_perturbation():
    assert K.kind_of(pd.Series([0, 1, 1, np.nan])) == "flag"
    assert K.kind_of(pd.Series([0.0, 3.0, 5.0])) == "count"
    assert K.kind_of(pd.Series(np.linspace(0, 1, 50))) == "continuous"


def test_a_count_never_goes_below_zero_and_a_flag_is_flipped(world):
    saved, dev, test, *_ = world
    zeros = test.assign(kiosk_visits_n=0.0)
    p = K.perturbation(saved, PLATT, zeros, dev, "kiosk_visits_n")
    assert p["kind"] == "count" and p["change"] < 0              # up by one against staying at 0
    f = K.perturbation(saved, PLATT, test, dev, "lab_prediabetic_last")
    assert f["kind"] == "flag" and f["change"] > 0 and f["rows"] == len(test)


def test_the_perturbation_reads_only_measured_rows_and_reports_clipping(world):
    saved, dev, test, *_ = world
    p = K.perturbation(saved, PLATT, test, dev, "lab_hba1c_last")
    assert p["rows"] == int(test["lab_hba1c_last"].notna().sum())
    assert 0 <= p["clipped_share"] <= 1


def test_the_curve_share_is_none_for_a_linear_feature(world):
    saved, dev, *_ = world
    assert K.against_share(saved, dev, "lab_prediabetic_last", "higher", [5, 95]) is None
    share = K.against_share(saved, dev, "demo_age", "higher", [5, 95])
    assert share is not None and share <= 0.25


def test_missing_against_measured_is_reported(world):
    saved, dev, test, dc, tc = world
    m = K.missing_vs_measured(dc, dev, PLATT).set_index("feature")
    assert set(m.index) == {"lab_hba1c_last", "lab_fpg_last"}
    assert m.loc["lab_hba1c_last", "missing_share"] == pytest.approx(dev["lab_hba1c_last_missing"].mean())


# ---------------------------------------------------------------- planted-bug gaps (step 8b)

def family_world(test_sign=1.0, fpg_sign=1.0, n=400, seed=3):
    """Only the Blood sugar family, with independent anchors and hand-set contributions: the family's summed
    contribution rises with HbA1c, and with fasting glucose times `fpg_sign`; on the test rows times `test_sign`."""
    rng = np.random.default_rng(seed)
    rows_ = pd.DataFrame({"lab_hba1c_last": rng.normal(5.6, 0.4, n), "lab_fpg_last": rng.normal(98, 10, n)})
    z = (rows_ - rows_.mean()) / rows_.std()
    contrib = pd.DataFrame({"lab_hba1c_last": z["lab_hba1c_last"], "lab_fpg_last": fpg_sign * z["lab_fpg_last"]})
    return rows_, contrib, contrib * test_sign


def test_a_family_mismatches_when_one_anchor_disagrees():
    rows_, dc, tc = family_world(fpg_sign=-1.0)
    r = K.phase8_check(None, PLATT, rows_, rows_, dc, tc, TRUE, FAMILIES, SETTINGS).set_index("unit")
    assert r.loc["Blood sugar", "verdict"] == "mismatch"
    assert "direction on development rows" in r.loc["Blood sugar", "problems"]
    rows_, dc, tc = family_world()
    ok = K.phase8_check(None, PLATT, rows_, rows_, dc, tc, TRUE, FAMILIES, SETTINGS).set_index("unit")
    assert ok.loc["Blood sugar", "verdict"] == "pass"


def test_a_test_direction_opposite_to_development_is_a_mismatch():
    rows_, dc, tc = family_world(test_sign=-1.0)
    r = K.phase8_check(None, PLATT, rows_, rows_, dc, tc, TRUE, FAMILIES, SETTINGS).set_index("unit")
    assert r.loc["Blood sugar", "problems"] == "test direction differs from development"


def test_a_count_at_zero_is_compared_with_zero_not_minus_one(world):
    saved, dev, test, *_ = world
    zeros = test.assign(kiosk_visits_n=0.0)
    p = K.perturbation(saved, PLATT, zeros, dev, "kiosk_visits_n")

    def risk(frame):
        return saved["model"].predict_proba(frame[saved["columns"]])[:, 1]

    expected = np.mean(risk(zeros.assign(kiosk_visits_n=1.0)) - risk(zeros))
    assert p["change"] == pytest.approx(expected)


def test_rank_sign_on_constant_data_raises_no_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert K.rank_sign(pd.Series([2.0, 2.0, 2.0, 2.0]), pd.Series([1.0, 2.0, 3.0, 4.0])) == 0


# ---------------------------------------------------------------- review of step 8b

def test_family_members_are_reported_one_by_one_and_never_judged(world):
    """Design section 6: a family's members' own signs are reported, not judged."""
    m = run(world, TRUE, members=True)
    assert list(m.index) == ["lab_hba1c_last", "lab_fpg_last", "lab_prediabetic_last"]
    assert (m["family"] == "Blood sugar").all() and not m["judged"].any() and (m["verdict"] == "reported").all()
    assert m.loc["lab_hba1c_last", "direction_dev"] == "lab_hba1c_last +1"
    assert m.loc["lab_hba1c_last", "expected"] == "higher"
    saved, dev, test, dc, tc = world
    assert m.loc["lab_fpg_last", "size"] == pytest.approx(dc["lab_fpg_last"].abs().mean())
    # a member whose own contribution falls with its value is reported as -1, and the family still passes
    flipped = dc.assign(lab_prediabetic_last=-dc["lab_prediabetic_last"])
    r = K.phase8_check(saved, PLATT, dev, test, flipped, tc, TRUE, FAMILIES, SETTINGS)
    row = r[(r["unit"] == "lab_prediabetic_last") & (r["family"] == "Blood sugar")].iloc[0]
    assert row["direction_dev"] == "lab_prediabetic_last -1" and row["verdict"] == "reported"


def test_the_clipped_share_counts_rows_where_the_clip_changes_a_moved_value():
    """Worked by hand, limits [0, 10]: row 1 moves inside (no clip); row 2 up past 10 (clipped); row 3 down past 0
    (clipped); row 4 already at 10 moves up (wholly absorbed, clipped). 3 of 4."""
    value = pd.Series([5.0, 9.0, 1.0, 10.0])
    sd = 2.0
    assert K.clipped_share(value + sd, value - sd, 0.0, 10.0) == pytest.approx(0.75)
    assert K.clipped_share(value + 0.5, value - 0.5, 0.0, 10.0) == pytest.approx(0.25)   # only row 4


def test_the_perturbation_moves_by_the_development_standard_deviation(world):
    saved, dev, test, *_ = world
    spread = test.assign(demo_age=test["demo_age"].mean() + 3 * (test["demo_age"] - test["demo_age"].mean()))
    p = K.perturbation(saved, PLATT, spread, dev, "demo_age")
    sd = dev["demo_age"].std()

    def risk(frame):
        return saved["model"].predict_proba(frame[saved["columns"]])[:, 1]

    expected = np.mean(risk(spread.assign(demo_age=spread["demo_age"] + sd))
                       - risk(spread.assign(demo_age=spread["demo_age"] - sd)))
    assert p["change"] == pytest.approx(expected)


def test_missing_against_measured_is_on_the_recalibrated_scale(world):
    saved, dev, test, dc, tc = world
    m = K.missing_vs_measured(dc, dev, {"slope": 2.0, "intercept": 0.0}).set_index("feature")
    miss = dev["lab_hba1c_last_missing"] == 1
    assert m.loc["lab_hba1c_last", "mean_when_missing"] == pytest.approx(2.0 * dc.loc[miss, "lab_hba1c_last"].mean())
    assert m.loc["lab_hba1c_last", "mean_when_measured"] == pytest.approx(2.0 * dc.loc[~miss, "lab_hba1c_last"].mean())


def test_a_members_direction_is_its_own_not_the_familys():
    """Fasting glucose moves with HbA1c, so the family's sum rises with it, while its own contribution falls."""
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, 500)
    rows_ = pd.DataFrame({"lab_hba1c_last": 5.6 + 0.4 * (x + rng.normal(0, 0.1, 500)), "lab_fpg_last": 98 + 10 * x})
    z = (rows_ - rows_.mean()) / rows_.std()
    contrib = pd.DataFrame({"lab_hba1c_last": 3 * z["lab_hba1c_last"], "lab_fpg_last": -z["lab_fpg_last"]})
    r = K.phase8_check(None, PLATT, rows_, rows_, contrib, contrib, TRUE, FAMILIES, SETTINGS)
    member = r[(r["family"] == "Blood sugar") & (r["unit"] == "lab_fpg_last")].iloc[0]
    assert member["direction_dev"] == "lab_fpg_last -1"
    assert r[r["unit"] == "Blood sugar"].iloc[0]["direction_dev"] == "lab_hba1c_last +1, lab_fpg_last +1"
