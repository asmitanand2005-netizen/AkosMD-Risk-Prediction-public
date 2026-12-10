"""Step 6d: LightGBM (docs/design/phase6d_lightgbm.md), on hand-built rows: the settings, the inner fold and the
refit, a validation row that depends on nothing else in its fold, the monotone constraints, no class weights, the
margin over logistic regression and the choice."""
import copy

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from akosmd_risk.models import boosting
from akosmd_risk.models.checks import shuffle_check
from akosmd_risk.models.data import model_settings

S = model_settings()
S["lightgbm"].update(max_rounds=300, patience=20)   # small rows need few rounds; keeps the tests fast
S["lightgbm"]["params"]["num_threads"] = 1


def rows(n=3000, seed=0):
    """One index date per member: a strong feature with 30% missing (LightGBM reads NaN itself), a weak one, a
    nullable-integer count, and a label drawn from the strong feature."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-2.0 + 2 * x)))
    return pd.DataFrame({"member_id": [f"M{i}" for i in range(n)], "index_time": pd.Timestamp("2023-03-01", tz="UTC"),
                         "label": (rng.random(n) < p).astype(int),
                         "lab_hba1c_last": pd.Series(x).mask(rng.random(n) < 0.3), "weak": rng.normal(size=n),
                         "count": pd.array(rng.integers(0, 4, n), dtype="Int64")})


COLS = ["lab_hba1c_last", "weak", "count"]


def folds(n, k=5):
    return pd.Series(np.arange(n) % k)


def params(cols=COLS, leaves=7, min_rows=100):
    return boosting.params_for(S, "diabetes", cols, leaves, min_rows)


# ---------------------------------------------------------------- the settings

def test_params_take_the_guide_values_the_grid_values_and_one_constraint_per_column():
    p = params(leaves=15, min_rows=400)
    assert (p["num_leaves"], p["min_child_samples"]) == (15, 400)
    assert p["learning_rate"] == S["lightgbm"]["params"]["learning_rate"] and p["objective"] == "binary"
    assert p["monotone_constraints"] == [1, 0, 0]                   # HbA1c is constrained; the others are free
    assert "is_unbalance" not in p and "scale_pos_weight" not in p  # no class weights


def test_choose_refuses_a_monotone_feature_missing_from_every_set():
    s = copy.deepcopy(S)
    s["lightgbm"]["monotone"]["diabetes"] = ["lab_hba1c_last", "lab_hbA1c_typo"]
    with pytest.raises(ValueError, match="lab_hbA1c_typo"):
        boosting.choose(rows(200), folds(200), s, "diabetes", {"all features": COLS})


# ---------------------------------------------------------------- the fit

def test_the_refit_uses_every_training_row_and_the_best_rounds_times_the_factor():
    dev = rows()
    X, y = boosting.features(dev, COLS), dev["label"]
    train, inner = pd.Series(dev.index < 2400), pd.Series((dev.index >= 1800) & (dev.index < 2400))
    model, rounds = boosting.fit(X, y, train, inner, params(), S)
    assert model.num_trees() == rounds
    early = lgb.train(params(), lgb.Dataset(X[train & ~inner], y[train & ~inner]), S["lightgbm"]["max_rounds"],
                      valid_sets=[lgb.Dataset(X[inner], y[inner])],
                      callbacks=[lgb.early_stopping(S["lightgbm"]["patience"], verbose=False)])
    assert rounds == max(1, int(early.best_iteration * S["lightgbm"]["refit_factor"]))
    refit = lgb.train(params(), lgb.Dataset(X[train], y[train]), rounds)
    assert np.array_equal(model.predict(X), refit.predict(X))       # the refit saw every training row


def test_a_validation_row_depends_on_nothing_else_in_its_fold():
    """Change every other row of fold 0 (labels flipped, features tripled): row 0's prediction, from the model
    fitted on folds 1 to 4 and stopped on fold 1, must not move. It would if fold 0 were the inner fold, or in the
    fit or the refit."""
    dev = rows()
    fold = folds(len(dev))
    before = boosting.out_of_fold(dev, COLS, fold, params(), S)
    changed = dev.copy()
    others = (fold == 0) & (dev.index != 0)
    changed.loc[others, "label"] = 1 - changed.loc[others, "label"]
    changed.loc[others, ["lab_hba1c_last", "weak"]] *= 3
    after = boosting.out_of_fold(changed, COLS, fold, params(), S)
    assert after[0] == before[0]
    assert len(before.attrs["rounds"]) == 5


def test_the_inner_fold_is_the_next_fold():
    """Flipping fold 1's labels changes when fold 0's model stops (fold 1 is its inner fold)."""
    dev = rows()
    fold = folds(len(dev))
    base = boosting.out_of_fold(dev, COLS, fold, params(), S).attrs["rounds"][0]
    flip1 = dev.assign(label=np.where(fold == 1, 1 - dev["label"], dev["label"]))
    assert boosting.out_of_fold(flip1, COLS, fold, params(), S).attrs["rounds"][0] != base


def test_the_forward_fit_uses_only_its_training_rows():
    dev = rows()
    fold = folds(len(dev))
    train, valid = pd.Series(fold >= 2), pd.Series(fold < 2)
    before = boosting.fit_and_score(dev, COLS, fold, train, valid, params(), S)
    changed = dev.assign(label=np.where(valid, 1 - dev["label"], dev["label"]))
    assert np.array_equal(boosting.fit_and_score(changed, COLS, fold, train, valid, params(), S), before)


def test_a_rerun_gives_identical_predictions():
    dev = rows(1000)
    fold = folds(len(dev))
    assert boosting.out_of_fold(dev, COLS, fold, params(), S).equals(boosting.out_of_fold(dev, COLS, fold, params(), S))


def test_a_refit_at_the_reports_thread_count_is_identical():
    """The report runs with the configured 4 threads (H5); deterministic mode must give the same model twice."""
    s = copy.deepcopy(S)
    s["lightgbm"]["params"]["num_threads"] = model_settings()["lightgbm"]["params"]["num_threads"]
    dev = rows(500)
    X, p = boosting.features(dev, COLS), boosting.params_for(s, "diabetes", COLS, 7, 100)
    train, inner = pd.Series(dev.index < 400), pd.Series(dev.index >= 320) & pd.Series(dev.index < 400)
    a, _ = boosting.fit(X, dev["label"], train, inner, p, s)
    b, _ = boosting.fit(X, dev["label"], train, inner, p, s)
    assert np.array_equal(a.predict(X), b.predict(X))


def test_the_monotone_constraint_holds_even_against_the_data():
    """Risk falls with HbA1c in these rows, but the constraint forbids the model to follow: its risk is flat or
    rising along HbA1c, all else equal."""
    dev = rows()
    dev["label"] = (dev["lab_hba1c_last"].fillna(0) < -0.5).astype(int)
    X, y = boosting.features(dev, COLS), dev["label"]
    all_rows = pd.Series(True, index=dev.index)
    model, _ = boosting.fit(X, y, all_rows, pd.Series(dev.index % 5 == 0), params(), S)
    grid = pd.DataFrame({"lab_hba1c_last": np.linspace(-3, 3, 61), "weak": 0.0, "count": 1.0})
    risk = model.predict(grid)
    assert np.all(np.diff(risk) >= -1e-12)


def test_no_class_weights_so_the_mean_risk_is_near_the_event_rate():
    dev = rows()
    pred = boosting.out_of_fold(dev, COLS, folds(len(dev)), params(), S)
    assert pred.mean() == pytest.approx(dev["label"].mean(), abs=0.02)
    assert roc_auc_score(dev["label"], pred) > 0.75                  # and it finds the real signal


def test_the_shuffle_check_gives_about_one_half():
    dev = rows(1500)
    fold = folds(len(dev))
    got = shuffle_check(dev["label"], fold, lambda y: boosting.out_of_fold(dev, COLS, fold, params(), S, label=y),
                        range(5))
    assert abs(got.mean() - 0.5) < 0.05


# ---------------------------------------------------------------- the choice and the margin

def test_best_takes_the_highest_auroc_then_the_simpler_model():
    grid = pd.DataFrame({"set": ["all", "core", "core", "core"], "n_features": [49, 18, 18, 18],
                         "num_leaves": [7, 31, 7, 7], "min_child_samples": [100, 100, 100, 400],
                         "auroc": [0.90, 0.90, 0.90, 0.90]})
    pick = boosting.best(grid)
    assert (pick["set"], pick["num_leaves"], pick["min_child_samples"]) == ("core", 7, 400)
    assert boosting.best(grid.assign(auroc=[0.91, 0.90, 0.90, 0.90]))["set"] == "all"


@pytest.mark.parametrize("gains, passed", [
    ([0.02, 0.01, -0.005, 0.03, 0.01], True),       # mean 0.013, 4 folds won
    ([0.04, 0.03, -0.01, -0.001, 0.01], False),     # mean 0.0138, only 3 folds won
    ([0.009, 0.009, 0.009, 0.009, 0.009], False),   # every fold won, mean below 0.01
    ([0.0101, 0.0101, 0.0101, 0.0101, 0.0101], True),   # just above the margin
    ([0.03, 0.02, 0.0, 0.0, 0.01], False),          # a tie is not a win: 3 folds won
])
def test_the_margin_needs_both_the_mean_gain_and_the_folds(gains, passed):
    incumbent = pd.DataFrame({"fold": range(5), "auroc": [0.80, 0.81, 0.79, 0.80, 0.82]})
    challenger = incumbent.assign(auroc=incumbent["auroc"] + np.array(gains))
    got = boosting.margin(challenger, incumbent, S)
    assert got["passed"] is passed
    assert got["folds_won"] == sum(g > 0 for g in gains) and got["gain"] == pytest.approx(np.mean(gains))
    assert got["gain_se"] == pytest.approx(np.std(gains, ddof=1) / np.sqrt(5))


def test_the_margin_refuses_models_scored_on_different_folds():
    a = pd.DataFrame({"fold": [0, 1, 2], "auroc": [0.8, 0.8, 0.8]})
    with pytest.raises(ValueError, match="different folds"):
        boosting.margin(a, a.assign(fold=[0, 2, 1]), S)


def test_the_final_fit_uses_every_row_and_the_given_rounds():
    dev = rows(1000)
    model = boosting.fit_final(dev, COLS, params(), 37)
    assert model.num_trees() == 37
    again = lgb.train(params(), lgb.Dataset(boosting.features(dev, COLS), dev["label"]), 37)
    assert np.array_equal(model.predict(boosting.features(dev, COLS)), again.predict(boosting.features(dev, COLS)))


def test_final_rounds_are_the_mean_of_the_fold_counts():
    assert boosting.final_rounds([100, 110, 130, 90, 120]) == 110
    assert boosting.final_rounds([10, 11]) == 10                      # 10.5 rounds to the even 10
