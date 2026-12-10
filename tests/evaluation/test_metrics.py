"""Step 7a: every metric of the evaluation report on examples worked out by hand (design section 7; guide Part 15),
and the member-level bootstrap."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from akosmd_risk.evaluation import metrics
from akosmd_risk.evaluation.bootstrap import bootstrap, interval, member_rows, resample_indices
from akosmd_risk.evaluation.report import (decision_thresholds, evaluate_task, evaluation_settings, guide_row,
                                           operating_threshold, render_task, summary, useful_range_text,
                                           without_dropped)

S = evaluation_settings()
Y4, P4 = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]


# ---------------------------------------------------------------- discrimination and overall measures

def test_point_metrics_on_four_rows():
    """AUROC: of the 4 event and non-event pairs, 3 are ordered right (0.35 < 0.4 is the miss): 0.75.
    AUPRC: by falling risk, 0.8 is an event (recall 0.5, precision 1), 0.4 is not, 0.35 is (recall 1, precision 2/3):
    0.5 x 1 + 0.5 x 2/3 = 0.8333. Brier: (0.01 + 0.16 + 0.4225 + 0.04) / 4 = 0.158125. Observed over expected: 2 events
    against 1.65 expected."""
    m = metrics.point_metrics(Y4, P4)
    assert m["auroc"] == pytest.approx(0.75)
    assert m["auprc"] == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert m["brier"] == pytest.approx(0.158125)
    assert m["o_e"] == pytest.approx(2 / 1.65)
    assert m["event_rate"] == 0.5


# ---------------------------------------------------------------- calibration

def simulated(n=50_000, seed=1):
    rng = np.random.default_rng(seed)
    z = rng.normal(-1.0, 1.0, n)                                # the true logit
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return y, z


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def test_a_calibrated_model_has_slope_one_and_intercept_zero():
    y, z = simulated()
    assert metrics.calibration_slope(y, sigmoid(z)) == pytest.approx(1.0, abs=0.05)
    assert metrics.calibration_in_the_large(y, sigmoid(z)) == pytest.approx(0.0, abs=0.03)


def test_risks_too_spread_give_a_slope_below_one_and_too_bunched_above():
    """Doubling every logit spreads the risks out: the slope halves. Halving them bunches the risks: it doubles."""
    y, z = simulated()
    assert metrics.calibration_slope(y, sigmoid(2 * z)) == pytest.approx(0.5, abs=0.05)
    assert metrics.calibration_slope(y, sigmoid(z / 2)) == pytest.approx(2.0, abs=0.1)


def test_risks_too_low_give_a_positive_calibration_in_the_large():
    y, z = simulated()
    assert metrics.calibration_in_the_large(y, sigmoid(z - 1)) == pytest.approx(1.0, abs=0.05)
    assert metrics.calibration_in_the_large(y, sigmoid(z + 0.5)) == pytest.approx(-0.5, abs=0.05)


def test_the_slope_matches_an_unpenalised_scikit_learn_fit():
    y, z = simulated(5_000, seed=3)
    p = sigmoid(0.7 * z + 0.2)
    fit = LogisticRegression(C=np.inf).fit(metrics.logit(p).reshape(-1, 1), y)
    assert metrics.calibration_slope(y, p) == pytest.approx(fit.coef_[0, 0], abs=1e-3)   # scikit-learn stops at its tolerance


def test_calibration_measures_are_nan_when_there_is_no_answer():
    """Complete separation (every event above every non-event) has no finite slope; constant risks have none at all.
    Both give NaN, which a bootstrap counts, instead of a huge number or a crash."""
    y, p = [0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    assert np.isnan(metrics.calibration_slope(y, p))
    assert np.isnan(metrics.calibration_slope([0, 1, 0, 1], [0.3, 0.3, 0.3, 0.3]))
    assert not np.isnan(metrics.calibration_in_the_large([0, 1, 0, 1], [0.3, 0.3, 0.3, 0.3]))   # an intercept exists


@pytest.mark.parametrize("events, n, lo, hi", [(0, 10, 0.0, 0.2775), (5, 10, 0.2366, 0.7634), (1, 100, 0.0018, 0.0545)])
def test_wilson_interval_against_published_values(events, n, lo, hi):
    got = metrics.wilson_interval(events, n)
    assert got == pytest.approx((lo, hi), abs=1e-4)


def test_equal_risks_still_make_equal_tenths():
    t = metrics.calibration_table(np.r_[np.zeros(95), np.ones(5)], np.full(100, 0.05))
    assert t["n"].tolist() == [10] * 10


def test_calibration_table_groups_by_rank_into_equal_tenths():
    p = np.linspace(0.01, 0.20, 100)
    y = np.r_[np.zeros(90), np.ones(10)]                       # the 10 highest risks are the events
    t = metrics.calibration_table(y, p)
    assert t["n"].tolist() == [10] * 10
    assert t["events"].tolist() == [0] * 9 + [10]
    assert t.loc[9, "mean_risk"] == pytest.approx(p[90:].mean())
    assert t.loc[9, "observed_lo"] == pytest.approx(metrics.wilson_interval(10, 10)[0])


# ---------------------------------------------------------------- thresholds

Y6, P6 = [1, 1, 1, 1, 0, 0], [0.9, 0.8, 0.7, 0.6, 0.85, 0.1]


def test_threshold_for_a_sensitivity_target_is_the_kth_highest_event_risk():
    """4 events; target 0.5 needs 2: the 2nd highest event risk, 0.8. Target 0.6 needs ceil(2.4) = 3: 0.7."""
    assert metrics.threshold_for_sensitivity(Y6, P6, 0.5) == 0.8
    assert metrics.threshold_for_sensitivity(Y6, P6, 0.6) == 0.7
    assert metrics.threshold_row(Y6, P6, 0.7)["sensitivity"] == 0.75   # at least the target


def test_a_sensitivity_target_needs_an_event_and_a_positive_target():
    with pytest.raises(ValueError, match="at least one event"):
        metrics.threshold_for_sensitivity([0, 0], [0.1, 0.2], 0.8)
    with pytest.raises(ValueError):
        metrics.threshold_for_sensitivity(Y6, P6, 0.0)


def test_threshold_for_a_share_flagged():
    p = np.arange(1, 11) / 10                                    # 0.1 to 1.0
    assert metrics.threshold_for_share(p, 0.2) == 0.9            # the 2nd highest: flags 2 of 10
    assert metrics.threshold_for_share(p, 0.01) == 1.0           # never below the top member


def test_risk_band_table_by_hand():
    """Bands [0, 0.1), [0.1, 0.5), [0.5, 1]: risks 0.05 and 0.08 in the first (no event), 0.1 and 0.3 in the second
    (one event), 0.5 and 1.0 in the last, closed at 1 (two events)."""
    y, p = [0, 0, 1, 0, 1, 1], [0.05, 0.08, 0.1, 0.3, 0.5, 1.0]
    t = metrics.risk_band_table(y, p, [0, 0.1, 0.5, 1.0])
    assert t["n"].tolist() == [2, 2, 2] and t["events"].tolist() == [0, 1, 2]
    assert t["observed"].tolist() == [0.0, 0.5, 1.0]
    assert t.loc[1, "mean_risk"] == pytest.approx(0.2) and t["share"].sum() == pytest.approx(1.0)
    assert np.isnan(metrics.risk_band_table(y, p, [0, 0.01, 1.0]).loc[0, "mean_risk"])   # an empty band


def test_threshold_row_by_hand():
    """At 0.8: flagged 0.9, 0.8 (events) and 0.85 (not): tp 2, fp 1, fn 2, tn 1."""
    r = metrics.threshold_row(Y6, P6, 0.8)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 2, 1)
    assert (r["sensitivity"], r["specificity"]) == (0.5, 0.5)
    assert r["ppv"] == pytest.approx(2 / 3) and r["npv"] == pytest.approx(1 / 3)
    assert (r["flagged"], r["alerts_per_1000"], r["alerts_per_true_case"]) == (0.5, 500.0, 1.5)


def test_operating_threshold_follows_the_tasks_rule():
    assert operating_threshold(Y6, P6, {"sensitivity": 0.5}) == 0.8
    assert operating_threshold(Y6, P6, {"share_flagged": 0.5}) == metrics.threshold_for_share(P6, 0.5)


# ---------------------------------------------------------------- net benefit and reclassification

def test_net_benefit_by_hand():
    """y = 1, 0, 0, 1; risks 0.6, 0.6, 0.2, 0.1. At 0.5 (weight 1): 1 true and 1 false positive in 4: 0.25 - 0.25 = 0;
    treating all: 0.5 - 0.5 = 0. At 0.2 (weight 0.25): 1 true, 2 false: 0.25 - 0.5 x 0.25 = 0.125; all: 0.375."""
    y, p = [1, 0, 0, 1], [0.6, 0.6, 0.2, 0.1]
    at5, at2 = metrics.net_benefit(y, p, 0.5), metrics.net_benefit(y, p, 0.2)
    assert (at5["model"], at5["treat_all"]) == pytest.approx((0.0, 0.0))
    assert (at2["model"], at2["treat_all"]) == pytest.approx((0.125, 0.375))


def test_useful_range_is_where_the_model_beats_both_references():
    curve = pd.DataFrame({"threshold": [0.1, 0.2, 0.3, 0.4], "model": [0.05, 0.08, 0.03, -0.01],
                          "treat_all": [0.06, 0.02, -0.05, -0.1], "treat_none": 0.0})
    assert metrics.useful_range(curve) == (0.2, 0.3)
    assert metrics.useful_range(curve.assign(model=-1.0)) is None
    tie = curve.assign(model=[0.06, 0.08, 0.03, -0.01])          # equal to treating everyone is not better
    assert metrics.useful_range(tie) == (0.2, 0.3)


def test_useful_range_text_marks_an_end_of_the_grid_as_a_bound():
    curve = pd.DataFrame({"threshold": [0.1, 0.2, 0.3], "model": [0.05, 0.04, 0.03], "treat_all": [0.0, -0.1, -0.2],
                          "treat_none": 0.0})
    assert useful_range_text(curve).endswith("at least from 0.1 (the lowest tried) at least up to 0.3 (the highest tried)")
    inner = curve.assign(model=[-1.0, 0.04, -1.0])
    assert useful_range_text(inner).endswith("from 0.2 up to 0.2")
    assert "never" in useful_range_text(curve.assign(model=-1.0))


def test_decision_thresholds_from_the_settings():
    t = decision_thresholds(S, "diabetes")
    assert t[0] == S["decision_curve"]["diabetes"]["from"] and t[-1] == S["decision_curve"]["diabetes"]["to"]
    assert np.allclose(np.diff(t), S["decision_curve"]["diabetes"]["step"])


def test_nri_is_the_sensitivity_and_specificity_differences():
    """Events: the model flags all 3, the rule 1: two moved up, none down, +2/3. Non-events: the model flags none,
    the rule 1 of 3: one moved down, +1/3."""
    y = [1, 1, 1, 0, 0, 0]
    model, rule = [1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0]
    got = metrics.nri(y, model, rule)
    assert got == pytest.approx({"events": 2 / 3, "non_events": 1 / 3})
    sens = lambda f: metrics.threshold_row(y, f, 0.5)
    assert got["events"] == pytest.approx(sens(model)["sensitivity"] - sens(rule)["sensitivity"])
    assert got["non_events"] == pytest.approx(sens(model)["specificity"] - sens(rule)["specificity"])


# ---------------------------------------------------------------- the member-level bootstrap

def test_member_rows_and_resamples_keep_a_members_rows_together():
    ids = ["A", "B", "A", "C", "B", "A"]
    rows = member_rows(ids)
    assert [list(r) for r in rows] == [[0, 2, 5], [1, 4], [3]]
    idx = resample_indices(rows, np.random.default_rng(0))
    drawn = pd.Series(np.asarray(ids)[idx]).value_counts()
    size = pd.Series(ids).value_counts()
    assert all(drawn[m] % size[m] == 0 for m in drawn.index)   # every member brings all its rows, once or more


def test_bootstrap_is_reproducible_paired_and_skips_one_class_resamples():
    rng = np.random.default_rng(5)
    ids = np.repeat(np.arange(200), 2)
    y = rng.integers(0, 2, 400)
    a, b = rng.random(400), rng.random(400)
    stat = lambda yy, sc: {"a": sc["a"].mean(), "diff": sc["a"].mean() - sc["b"].mean(), "b": sc["b"].mean()}
    r1 = bootstrap(ids, y, {"a": a, "b": b}, stat, 50, 7)
    assert r1.equals(bootstrap(ids, y, {"a": a, "b": b}, stat, 50, 7))
    same = bootstrap(ids, y, {"a": a, "b": a.copy()}, stat, 50, 7)
    assert same["a"].equals(same["b"])                           # both scores on the same resampled rows
    rare = np.zeros(400, dtype=int)
    rare[0] = 1                                                  # one event: many resamples miss it
    r2 = bootstrap(ids, rare, {"a": a, "b": b}, stat, 50, 7)
    assert 0 < r2.attrs["kept"] < 50


def test_member_resampling_widens_the_interval_when_rows_repeat():
    """Each member's 20 rows are identical: resampling rows would treat them as 20 members; resampling members
    gives the honest, wider interval."""
    rng = np.random.default_rng(2)
    base = rng.random(50)
    ids, x = np.repeat(np.arange(50), 20), np.repeat(base, 20)
    y = (np.repeat(rng.random(50), 20) < 0.5).astype(int)
    by_member = bootstrap(ids, y, {"x": x}, lambda yy, sc: {"m": sc["x"].mean()}, 300, 1)
    by_row = bootstrap(np.arange(1000), y, {"x": x}, lambda yy, sc: {"m": sc["x"].mean()}, 300, 1)
    width = lambda r: interval(r["m"])[1] - interval(r["m"])[0]
    assert width(by_member) > 3 * width(by_row)


def task_rows(n_members=1500, seed=4):
    rng = np.random.default_rng(seed)
    ids = np.repeat(np.arange(n_members), 2)
    z = rng.normal(-1, 1, 2 * n_members)
    y = (rng.random(2 * n_members) < sigmoid(z)).astype(int)
    other = sigmoid(z + rng.normal(0, 1, 2 * n_members))       # a weaker second model
    return ids, y, {"model": sigmoid(z), "other": other, "rule": (z > -0.5).astype(float)}


def test_summary_points_intervals_paired_differences_and_threshold_measures():
    ids, y, scores = task_rows()
    s = {**S, "bootstrap": {"n_boot": 100, "seed": 1}}
    t = summary(ids, y, scores, "model", s, threshold=0.4, rule="rule").set_index(["score", "measure"])
    scored = ("auroc", "auprc", "brier", "cal_slope", "cal_intercept", "o_e")       # written out, not imported
    at_threshold = ("sensitivity", "specificity", "ppv", "flagged")
    expected = ({("model", m) for m in scored + at_threshold} | {("other", m) for m in scored}
                | {("rule", "auroc"), ("model minus other", "auroc_difference"), ("model minus rule", "auroc_difference"),
                   ("model against rule", "nri_events"), ("model against rule", "nri_non_events")})
    assert set(t.index) == expected
    assert t.loc[("model", "auroc"), "value"] == pytest.approx(roc_auc_score(y, scores["model"]))
    assert t.loc[("rule", "auroc"), "value"] == pytest.approx(roc_auc_score(y, scores["rule"]))   # no calibration
    assert t.loc[("model minus rule", "auroc_difference"), "value"] == pytest.approx(
        t.loc[("model", "auroc"), "value"] - t.loc[("rule", "auroc"), "value"])
    row = metrics.threshold_row(y, scores["model"], 0.4)
    assert t.loc[("model", "sensitivity"), "value"] == pytest.approx(row["sensitivity"])
    assert t.loc[("model against rule", "nri_events"), "value"] == pytest.approx(
        metrics.nri(y, scores["model"] >= 0.4, scores["rule"] >= 0.5)["events"])
    assert ((t["lo"] <= t["value"]) & (t["value"] <= t["hi"])).all()
    assert (t["missing"] == 0).all() and t.attrs["kept"] == 100


def test_evaluate_task_uses_the_fixed_threshold_and_renders():
    ids, y, scores = task_rows()
    s = {**S, "bootstrap": {"n_boot": 50, "seed": 1}}
    fit_y, fit_p = y[::-1], scores["model"][::-1]                # thresholds from other rows than those scored
    res = evaluate_task(ids, y, scores, "model", "rule", 0.4, fit_y, fit_p, s, "hypertension")
    assert res["operating"] == metrics.threshold_row(y, scores["model"], 0.4)
    assert res["rule_row"] == metrics.threshold_row(y, scores["rule"], 0.5)
    first = res["threshold_table"].iloc[0]                       # sensitivity 0.6, its threshold from fit_y and fit_p
    assert first["threshold"] == metrics.threshold_for_sensitivity(fit_y, fit_p, S["table_thresholds"]["sensitivity"][0])
    row = guide_row(res, "Test")
    assert row[0] == "Test" and row[2] == f"{int(y.sum()):,}"
    assert row[6] == f"{res['operating']['sensitivity']:.3f}"
    text = "\n".join(render_task(res, "Test"))
    assert "Risk bands" in text and "Decision curve" in text and "NRI, events" in text


def test_interval_is_the_2_5th_and_97_5th_percentile():
    assert interval(pd.Series(np.arange(1001, dtype=float))) == (25.0, 975.0)


def test_without_dropped_removes_a_feature_and_its_indicator():
    cols = ["lab_hba1c_last", "lab_hba1c_last_missing", "demo_observable_days", "demo_observable_days_missing"]
    assert without_dropped(cols, ["demo_observable_days"]) == ["lab_hba1c_last", "lab_hba1c_last_missing"]
    assert without_dropped(cols, S["drop_features"]) == ["lab_hba1c_last", "lab_hba1c_last_missing"]


def test_the_threshold_table_uses_fixed_thresholds_when_given():
    """Step 7c passes the frozen thresholds: the table must use them, not choose new ones on the rows it scores."""
    from akosmd_risk.evaluation.freeze import table_rules
    from akosmd_risk.evaluation.report import threshold_table
    rng = np.random.default_rng(3)
    y, p = (rng.random(500) < 0.3).astype(int), rng.random(500)
    fixed = {name: 0.123 for name in table_rules(S)}
    got = threshold_table(y, p, None, None, S, fixed=fixed)
    assert (got["threshold"] == 0.123).all()
    chosen = threshold_table(y, p, y, p, S)
    assert not (chosen["threshold"] == 0.123).any()
    with pytest.raises(ValueError, match="do not match"):
        threshold_table(y, p, None, None, S, fixed={"sensitivity 0.6": 0.1})
