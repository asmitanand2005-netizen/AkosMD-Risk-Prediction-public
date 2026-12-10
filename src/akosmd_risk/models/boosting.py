"""Step 6d: LightGBM (design section 5; design note docs/design/phase6d_lightgbm.md H1 to H5; guide 14.3).

Missing values are left to LightGBM (each split learns which side a missing value goes). For each outer fold k:
the training rows are the other folds; fold k + 1 (wrapping round) is the inner fold. LightGBM is fitted on the
remaining training folds and stops when the inner fold's log loss has not improved for `patience` rounds (H2); it is
then refitted on every training row with the best round count times `refit_factor`, and predicts fold k. Fold k is
never seen by the fit, the stopping or the refit. Monotone constraints keep risk from falling as a clinically
certain feature rises (H4). No class weights (guide 14.5).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from akosmd_risk.labels.banned import TARGET
from akosmd_risk.models.checks import per_fold


def params_for(s: dict, task: str, cols: list[str], num_leaves: int, min_child_samples: int) -> dict:
    """The LightGBM settings: the guide's fixed values, the grid's two, and a monotone constraint per column (a
    constrained feature outside `cols`, as in a core set, is simply absent)."""
    lg = s["lightgbm"]
    rising = set(lg["monotone"][task])
    return {**lg["params"], "num_leaves": num_leaves, "min_child_samples": min_child_samples,
            "monotone_constraints": [1 if c in rising else 0 for c in cols]}


def fit(X: pd.DataFrame, y: pd.Series, train: pd.Series, inner: pd.Series, params: dict, s: dict):
    """Early stopping on the `inner` rows after fitting on `train` without them, then a refit on every `train` row
    with the best rounds times the refit factor. Returns the refitted booster and its round count."""
    lg = s["lightgbm"]
    fit_rows = train & ~inner
    early = lgb.train(params, lgb.Dataset(X[fit_rows], y[fit_rows]), lg["max_rounds"],
                      valid_sets=[lgb.Dataset(X[inner], y[inner])],
                      callbacks=[lgb.early_stopping(lg["patience"], verbose=False)])
    rounds = max(1, int(early.best_iteration * lg["refit_factor"]))
    return lgb.train(params, lgb.Dataset(X[train], y[train]), rounds), rounds


def fit_final(dev: pd.DataFrame, cols: list[str], params: dict, rounds: int):
    """The final model (step 7b): fitted on every development row with a fixed number of rounds, no early stopping
    (design section 3: the mean of the five fold refit round counts)."""
    return lgb.train(params, lgb.Dataset(features(dev, cols), dev[TARGET]), rounds)


def final_rounds(fold_rounds) -> int:
    """The final model's rounds (design section 3): the mean of the five fold refit round counts, rounded."""
    return int(round(float(np.mean(fold_rounds))))


def features(dev: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The feature columns as floats (nullable integers become NaN, which LightGBM reads as missing)."""
    return dev[cols].astype(float)


def out_of_fold(dev: pd.DataFrame, cols: list[str], fold: pd.Series, params: dict, s: dict,
                label: pd.Series | None = None) -> pd.Series:
    """Each row's predicted risk from the model fitted on the other folds (H2). `label` replaces the training labels
    (the shuffle test). The refit round counts are kept in `.attrs["rounds"]`, one per fold."""
    X, y = features(dev, cols), (dev[TARGET] if label is None else label)
    ks = sorted(fold.unique())
    pred, rounds = pd.Series(np.nan, index=dev.index), []
    for i, k in enumerate(ks):
        inner_k = ks[(i + 1) % len(ks)]
        model, n = fit(X, y, fold != k, fold == inner_k, params, s)
        pred[fold == k] = model.predict(X[fold == k])
        rounds.append(n)
    pred.attrs["rounds"] = rounds
    return pred


def fit_and_score(dev: pd.DataFrame, cols: list[str], fold: pd.Series, train: pd.Series, valid: pd.Series,
                  params: dict, s: dict) -> pd.Series:
    """The forward-chaining check: fit on the `train` rows (early stopping on those of its highest fold) and predict
    the `valid` rows."""
    X = features(dev, cols)
    inner = train & (fold == fold[train].max())
    model, _ = fit(X, dev[TARGET], train, inner, params, s)
    return pd.Series(model.predict(X[valid]), index=dev.index[valid])


def best(grid: pd.DataFrame) -> pd.Series:
    """The highest mean cross-validated AUROC (G7); a tie goes to the smaller set, then fewer leaves, then more rows
    per leaf (the simpler model)."""
    return grid.sort_values(["auroc", "n_features", "num_leaves", "min_child_samples"],
                            ascending=[False, True, True, False]).iloc[0]


def choose(dev: pd.DataFrame, fold: pd.Series, s: dict, task: str, sets: dict) -> tuple[pd.DataFrame, pd.Series]:
    """The grid (H3): each feature set by each number of leaves and minimum rows per leaf, scored by the mean
    out-of-fold AUROC."""
    known = set().union(*sets.values())
    unknown = sorted(set(s["lightgbm"]["monotone"][task]) - known)
    if unknown:
        raise ValueError(f"monotone features not in the feature file: {unknown}")
    rows = []
    for name, cols in sets.items():
        for leaves in s["lightgbm"]["grid"]["num_leaves"]:
            for min_rows in s["lightgbm"]["grid"]["min_child_samples"]:
                pred = out_of_fold(dev, cols, fold, params_for(s, task, cols, leaves, min_rows), s)
                f = per_fold(dev[TARGET], pred, fold)
                rows.append({"set": name, "n_features": len(cols), "num_leaves": leaves, "min_child_samples": min_rows,
                             "auroc": f["auroc"].mean(), "auroc_sd": f["auroc"].std(ddof=1),
                             "auprc": f["auprc"].mean(), "rounds": pred.attrs["rounds"]})
    grid = pd.DataFrame(rows)
    return grid, best(grid)


def margin(challenger: pd.DataFrame, incumbent: pd.DataFrame, s: dict) -> dict:
    """H1: the challenger's fold AUROCs (a `per_fold` table) against the incumbent's on the same folds. It wins only
    with a mean gain of at least the configured AUROC and a higher AUROC on at least the configured number of folds.
    `gain_se` is the paired standard error of the mean gain (the folds share training rows, so it understates the
    uncertainty)."""
    if challenger["fold"].tolist() != incumbent["fold"].tolist():
        raise ValueError("the two models were scored on different folds")
    m = s["lightgbm"]["margin"]
    gain = challenger["auroc"].to_numpy() - incumbent["auroc"].to_numpy()
    won = int((gain > 0).sum())
    return {"gain": float(gain.mean()), "gain_se": float(gain.std(ddof=1) / len(gain) ** 0.5), "folds_won": won,
            "n_folds": len(gain), "passed": bool(gain.mean() >= m["auroc"] and won >= m["folds_won"])}
