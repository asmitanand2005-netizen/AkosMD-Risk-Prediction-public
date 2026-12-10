"""Step 6c: logistic regression (docs/design/phase6_models.md section 4), on hand-built rows: every limit is learnt on
the training rows only, the predictions of a validation row depend on nothing else in its fold, no class weights,
and the shuffle test."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from akosmd_risk.models.data import model_settings
from akosmd_risk.models.checks import shuffle_check, shuffled_within_folds
from akosmd_risk.models.logistic import (Prepare, best, core_columns, feature_columns, fit_and_score, make_model,
                                         out_of_fold)

S = model_settings()


def rows(n=2000, seed=0):
    """One index date per member: a strong continuous feature with 30% missing (and its indicator), a rare 0 or 1
    flag, a small count, and a label drawn from the strong feature."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    strong = pd.Series(x + 5).mask(rng.random(n) < 0.3)              # centred on 5, so filling with 0 would show
    p = 1 / (1 + np.exp(-(-2.5 + 2 * x)))
    return pd.DataFrame({"member_id": [f"M{i}" for i in range(n)], "index_time": pd.Timestamp("2023-03-01", tz="UTC"),
                         "label": (rng.random(n) < p).astype(int), "strong": strong,
                         "strong_missing": strong.isna().astype(int), "flag": (rng.random(n) < 0.004).astype(int),
                         "count": rng.integers(0, 4, n)})


COLS = ["strong", "strong_missing", "flag", "count"]


def folds(n, k=5):
    return pd.Series(np.arange(n) % k)


# ---------------------------------------------------------------- the columns

def test_feature_columns_leave_out_the_identifiers_and_the_label():
    assert feature_columns(rows(10)) == COLS


def test_core_columns_bring_their_missing_indicators_and_refuse_unknown_names():
    assert core_columns(rows(10), ["strong", "flag"]) == ["strong", "strong_missing", "flag"]
    with pytest.raises(ValueError, match="not in the feature file"):
        core_columns(rows(10), ["lab_hba1c_last"])


# ---------------------------------------------------------------- the preparation

def test_medians_limits_and_knots_come_from_the_measured_values_of_the_fit_rows():
    X = rows()[COLS]
    prep = Prepare(n_knots=4, min_distinct=10, clip=(0.01, 0.99)).fit(X)
    measured = X["strong"].dropna()
    assert prep.median_["strong"] == measured.median()
    low, high = measured.quantile(0.01), measured.quantile(0.99)
    assert (prep.low_["strong"], prep.high_["strong"]) == (low, high)
    knots = np.quantile(measured.clip(low, high), [0, 1 / 3, 2 / 3, 1])
    t = prep.spline_.bsplines_[0].t
    assert np.allclose(t[3:-3], knots)                               # the 4 knots, between the 3 added on each side
    assert prep.spline_cols_ == ["strong"] and prep.linear_cols_ == ["strong_missing", "flag", "count"]


def test_a_missing_value_gets_the_median_and_an_extreme_one_the_limit():
    X = rows()[COLS]
    prep = Prepare().fit(X)
    probe = pd.DataFrame({"strong": [np.nan, prep.median_["strong"], 1e6, prep.high_["strong"]],
                          "strong_missing": 0, "flag": 0, "count": 1})
    out = prep.transform(probe)
    assert np.allclose(out[0], out[1]) and np.allclose(out[2], out[3])


def test_a_rare_flag_is_not_clipped_away():
    X = rows()[COLS]
    assert X["flag"].mean() < 0.01                                   # below the 99th percentile's reach
    out = Prepare().fit(X).transform(pd.DataFrame({"strong": [0.0, 0.0], "strong_missing": 0, "flag": [0, 1], "count": 1}))
    assert not np.allclose(out[0], out[1])


def test_linear_terms_are_standardised_on_the_fit_rows():
    X = rows()[COLS]
    prep = Prepare().fit(X)
    linear = prep.transform(X)[:, -len(prep.linear_cols_):]
    assert np.allclose(linear.mean(axis=0), 0) and np.allclose(linear.std(axis=0), 1)


def test_nullable_integer_columns_with_a_fractional_median():
    X = pd.DataFrame({"n": pd.array([1, 2, None, 3, 4] * 4, dtype="Int64")})    # median 2.5
    out = Prepare().fit(X).transform(X)
    assert not np.isnan(out).any()


def test_coinciding_knots_give_a_linear_term():
    X = pd.DataFrame({"tied": np.r_[np.zeros(900), np.arange(100)]})    # 1/3 and 2/3 quantiles both 0
    prep = Prepare().fit(X)
    assert prep.spline_cols_ == [] and prep.linear_cols_ == ["tied"] and prep.clip_cols_ == ["tied"]


def test_a_continuous_linear_term_is_clipped():
    """Beyond the outer knots a spline is constant anyway, so the limits matter most for a continuous column that
    falls back to a linear term (C5: one slope of -133 mmHg/year must not dominate it)."""
    prep = Prepare().fit(pd.DataFrame({"tied": np.r_[np.zeros(900), np.arange(100)]}))
    out = prep.transform(pd.DataFrame({"tied": [1e6, prep.high_["tied"]]}))
    assert out[0] == pytest.approx(out[1])


# ---------------------------------------------------------------- the model

def test_a_validation_row_depends_on_nothing_else_in_its_fold():
    """Change every other row of fold 0 (labels flipped, features tripled): the prediction for row 0, made by the
    model fitted on folds 1 to 4, must not move. It would if any median, limit, knot, scale or coefficient were
    learnt from validation rows."""
    dev = rows()
    fold = folds(len(dev))
    before = out_of_fold(dev, COLS, fold, 0.1, S)
    changed = dev.copy()
    others = (fold == 0) & (dev.index != 0)
    changed.loc[others, "label"] = 1 - changed.loc[others, "label"]
    changed.loc[others, ["strong", "count"]] *= 3
    after = out_of_fold(changed, COLS, fold, 0.1, S)
    assert after[0] == pytest.approx(before[0], abs=1e-12)


def test_the_forward_fit_uses_only_its_training_rows():
    dev = rows()
    train, valid = pd.Series(dev.index < 1500), pd.Series(dev.index >= 1500)
    before = fit_and_score(dev, COLS, train, valid, 0.1, S)
    changed = dev.copy()
    changed.loc[valid, "label"] = 1 - changed.loc[valid, "label"]
    assert np.allclose(fit_and_score(changed, COLS, train, valid, 0.1, S), before)
    assert before.index.equals(dev.index[valid])


def test_no_class_weights_so_the_mean_risk_matches_the_event_rate():
    """With an unpenalised intercept and no class weights, the fitted risks average to the training event rate."""
    dev = rows()
    model = make_model(0.1, S).fit(dev[COLS], dev["label"])
    assert model.predict_proba(dev[COLS])[:, 1].mean() == pytest.approx(dev["label"].mean(), abs=1e-4)
    assert model["clf"].class_weight is None


def test_the_model_finds_the_real_signal():
    dev = rows()
    pred = out_of_fold(dev, COLS, folds(len(dev)), 0.1, S)
    assert roc_auc_score(dev["label"], pred) > 0.75


# ---------------------------------------------------------------- the shuffle test

def test_shuffling_keeps_each_folds_labels_and_moves_them():
    dev = rows()
    fold = folds(len(dev))
    shuffled = shuffled_within_folds(dev["label"], fold, 7)
    for k in range(5):
        assert sorted(shuffled[fold == k]) == sorted(dev.loc[fold == k, "label"])
    assert (shuffled != dev["label"]).any()
    assert shuffled.equals(shuffled_within_folds(dev["label"], fold, 7))


def noise_rows(n=300, n_noise=40, seed=1):
    """Many features with no link to the label: a model fitted on its own validation rows would recall them."""
    rng = np.random.default_rng(seed)
    out = pd.DataFrame(rng.normal(size=(n, n_noise)), columns=[f"z{i}" for i in range(n_noise)])
    return out.assign(member_id=[f"M{i}" for i in range(n)], label=(rng.random(n) < 0.3).astype(int))


def test_shuffled_labels_scored_against_themselves_give_about_one_half():
    """Each shuffle is scored against its own shuffled labels, so a single shuffle stays near 0.5 even with a strong
    feature (scored against the true labels, a random lean on that feature swings it far either way)."""
    dev = rows()
    fold = folds(len(dev))
    got = shuffle_check(dev["label"], fold, lambda y: out_of_fold(dev, COLS, fold, 0.1, S, label=y), range(10))
    assert (got - 0.5).abs().max() < 0.1 and abs(got.mean() - 0.5) < 0.03


def test_the_shuffle_check_passes_on_noise_and_catches_a_model_fitted_on_its_validation_rows():
    dev = noise_rows()
    cols = [c for c in dev if c.startswith("z")]
    fold = folds(len(dev))
    clean = shuffle_check(dev["label"], fold, lambda y: out_of_fold(dev, cols, fold, 1.0, S, label=y), range(5))
    assert abs(clean.mean() - 0.5) < 0.05

    def leaky(label):
        model = make_model(1.0, S).fit(dev[cols], label)               # fitted on every row, validation included
        return pd.Series(model.predict_proba(dev[cols])[:, 1], index=dev.index)
    assert shuffle_check(dev["label"], fold, leaky, range(5)).mean() > 0.6


# ---------------------------------------------------------------- the choice

def test_best_takes_the_highest_auroc_then_the_smaller_set_then_the_smaller_C():
    grid = pd.DataFrame({"set": ["all", "all", "core", "core"], "n_features": [49, 49, 18, 18],
                         "C": [0.1, 1.0, 1.0, 0.1], "auroc": [0.90, 0.92, 0.92, 0.92]})
    pick = best(grid)
    assert (pick["set"], pick["C"]) == ("core", 0.1)
    assert best(grid.assign(auroc=[0.95, 0.92, 0.92, 0.92]))["set"] == "all"

