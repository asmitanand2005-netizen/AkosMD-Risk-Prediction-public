"""Step 7b: the freeze helpers (design sections 3 and 5): Platt recalibration, the fold-mean reference, the hashes
and the reload check, on hand-built rows."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from akosmd_risk.evaluation import freeze, metrics
from akosmd_risk.evaluation.report import evaluation_settings, operating_threshold


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def bunched(n=40_000, seed=0):
    """Risks whose logits are half the truth's: too bunched, a calibration slope near 2."""
    rng = np.random.default_rng(seed)
    z = rng.normal(-2, 1.2, n)
    y = (rng.random(n) < sigmoid(z)).astype(int)
    return y, sigmoid(z / 2)


def test_platt_recalibration_restores_a_slope_of_one_without_changing_the_order():
    y, p = bunched()
    coef = freeze.platt_fit(y, p)
    assert coef["slope"] == pytest.approx(2.0, abs=0.1)
    q = freeze.platt_apply(p, coef)
    assert metrics.calibration_slope(y, q) == pytest.approx(1.0, abs=1e-6)        # in-sample, exactly 1
    assert metrics.calibration_in_the_large(y, q) == pytest.approx(0.0, abs=1e-6)
    assert roc_auc_score(y, q) == pytest.approx(roc_auc_score(y, p))             # the order is unchanged
    assert np.array_equal(np.argsort(q, kind="stable"), np.argsort(p, kind="stable"))


def test_platt_by_hand_is_the_logit_moved_by_slope_and_intercept():
    q = freeze.platt_apply([0.5, 0.2], {"slope": 2.0, "intercept": 1.0})
    assert q[0] == pytest.approx(sigmoid(1.0))                                   # logit 0 -> 2 x 0 + 1
    assert q[1] == pytest.approx(sigmoid(2.0 * np.log(0.25) + 1.0))


def test_platt_refuses_a_fit_with_no_answer():
    with pytest.raises(ValueError, match="no answer"):
        freeze.platt_fit([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])


def test_fold_mean_auroc_is_the_mean_of_the_folds_not_the_pooled_value():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    fold = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # fold 0: pairs (0.2 > 0.1), (0.2 < 0.3), (0.4 > 0.1), (0.4 > 0.3): 0.75; fold 1 the same: 0.75
    assert freeze.fold_mean_auroc(y, p, fold) == pytest.approx(0.75)
    p2 = p.copy()
    p2[4:] += 1                                                                  # shifts fold 1 only
    assert freeze.fold_mean_auroc(y, p2, fold) == pytest.approx(0.75)
    assert roc_auc_score(y, p2) != pytest.approx(0.75)                           # the pooled AUROC moves


def test_hashes(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"abc")
    assert freeze.file_sha256(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert freeze.feature_list_hash(["a", "b"]) == freeze.text_sha256("a\nb")
    assert freeze.feature_list_hash(["a", "b"]) != freeze.feature_list_hash(["b", "a"])     # order matters


def test_the_reload_check():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    saved = pd.DataFrame({"member_id": ["A", "B"], "index_time": [t, t], "risk": [0.1, 0.2]})
    assert freeze.matches_saved(saved, saved.assign(risk=[0.1, 0.2 + 1e-12])) == pytest.approx(1e-12)
    with pytest.raises(ValueError, match="differs"):
        freeze.matches_saved(saved, saved.assign(risk=[0.1, 0.2 + 1e-6]))
    with pytest.raises(ValueError, match="not the saved rows"):
        freeze.matches_saved(saved, saved.iloc[::-1].reset_index(drop=True))


def test_calibrate_chooses_thresholds_on_the_recalibrated_risks():
    y, oof = bunched(20_000, seed=2)
    fold = np.arange(len(y)) % 5
    rules = freeze.table_rules(evaluation_settings())
    got = freeze.calibrate(y, oof, fold, {"sensitivity": 0.8}, rules)
    recal = freeze.platt_apply(oof, got["platt"])
    assert got["operating_threshold"] == operating_threshold(y, recal, {"sensitivity": 0.8})
    assert got["operating_threshold"] != operating_threshold(y, oof, {"sensitivity": 0.8})   # raw risks differ
    assert got["table_thresholds"]["top 20% flagged"] == operating_threshold(y, recal, {"share_flagged": 0.2})
    assert set(got["table_thresholds"]) == set(rules)
    assert got["operating"]["sensitivity"] >= 0.8
    assert got["fold_mean_auroc"] == pytest.approx(freeze.fold_mean_auroc(y, recal, fold))   # order kept
    assert got["recalibrated_slope"] == pytest.approx(1.0, abs=1e-6)


def test_table_rules_by_name():
    rules = freeze.table_rules({"table_thresholds": {"sensitivity": [0.6], "share_flagged": [0.05]}})
    assert rules == {"sensitivity 0.6": {"sensitivity": 0.6}, "top 5% flagged": {"share_flagged": 0.05}}


def test_logit_spread_ratio():
    z = np.linspace(-3, 1, 101)
    assert freeze.logit_spread_ratio(sigmoid(2 * z), sigmoid(z)) == pytest.approx(2.0)


def test_the_reload_check_stops_on_a_missing_prediction():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    saved = pd.DataFrame({"member_id": ["A", "B"], "index_time": [t, t], "risk": [0.1, 0.2]})
    with pytest.raises(ValueError, match="differs"):
        freeze.matches_saved(saved, saved.assign(risk=[0.1, np.nan]))
