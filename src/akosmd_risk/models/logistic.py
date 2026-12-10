"""Step 6c: logistic regression with splines (design section 4; guide 14.2).

Every step that learns from data is fitted on the training fold only (design 2.5; outside review 4, C5):
- the median that fills a missing value (the feature file already holds a `_missing` indicator beside it, which
  enters the model as it is, so the model can tell a filled value from a measured one);
- the clipping limits: a continuous column (at least the configured number of distinct measured values) is clipped
  to the 1st and 99th percentiles of its measured values (C5: kiosk slopes reach -133 mmHg/year), so one extreme
  value cannot stretch its spline or dominate its linear term;
- the spline knots: 4 knots at the quantiles of the measured values (cubic pieces), so each piece holds about the
  same number of members, not the same width of values. Knots and limits come from measured values only: a slope
  missing for 57% of rows would otherwise put most knots on the filled median.
A continuous column whose knots would still coincide enters as one standardised linear term (clipped); a 0 or 1
flag or a small count enters as one standardised linear term, unclipped (clipping a rare flag at its 99th
percentile would erase it).
The penalty is L2, its strength C chosen by the grouped cross-validation. No class weights: the predicted risks stay
on the scale of the event rate (guide 14.5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from akosmd_risk.labels.banned import IDENTIFIERS, TARGET
from akosmd_risk.models.checks import per_fold


def feature_columns(dev: pd.DataFrame) -> list[str]:
    """Every column of the development rows except the member, the index time and the label."""
    return [c for c in dev.columns if c not in (*IDENTIFIERS, TARGET)]


def core_columns(dev: pd.DataFrame, names: list[str]) -> list[str]:
    """A core feature set: the named features with their `_missing` indicators where the file has one."""
    missing = [n for n in names if n not in dev.columns]
    if missing:
        raise ValueError(f"core features not in the feature file: {missing}")
    return [c for n in names for c in (n, f"{n}_missing") if c in dev.columns]


class Prepare(BaseEstimator, TransformerMixin):
    """Fill, clip and expand the features, with every limit learnt from the rows passed to `fit`."""

    def __init__(self, n_knots: int = 4, min_distinct: int = 10, clip=(0.01, 0.99)):
        self.n_knots = n_knots
        self.min_distinct = min_distinct
        self.clip = clip

    def fit(self, X: pd.DataFrame, y=None):
        X = X.astype(float)   # nullable integers cannot take a fractional median or limit
        self.median_ = X.median()
        self.clip_cols_ = [c for c in X.columns if X[c].nunique() >= self.min_distinct]
        measured = X[self.clip_cols_]
        self.low_, self.high_ = measured.quantile(self.clip[0]), measured.quantile(self.clip[1])
        clipped = measured.clip(self.low_, self.high_, axis=1)
        knots = clipped.quantile(np.linspace(0, 1, self.n_knots)).to_numpy()   # skips missing values
        apart = np.all(np.diff(knots, axis=0) > 0, axis=0)   # knots that coincide cannot make a spline
        self.spline_cols_ = [c for c, ok in zip(self.clip_cols_, apart) if ok]
        self.linear_cols_ = [c for c in X.columns if c not in self.spline_cols_]
        filled = self._fill_and_clip(X)
        self.spline_ = None
        if self.spline_cols_:
            self.spline_ = SplineTransformer(knots=knots[:, apart], degree=3, extrapolation="constant",
                                             include_bias=False)   # the intercept already carries the level
            self.spline_.fit(filled[self.spline_cols_])
        self.scaler_ = StandardScaler().fit(filled[self.linear_cols_]) if self.linear_cols_ else None
        return self

    def _fill_and_clip(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.fillna(self.median_)
        out[self.clip_cols_] = out[self.clip_cols_].clip(self.low_, self.high_, axis=1)
        return out

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        filled = self._fill_and_clip(X.astype(float))
        parts = []
        if self.spline_ is not None:
            parts.append(self.spline_.transform(filled[self.spline_cols_]))
        if self.scaler_ is not None:
            parts.append(self.scaler_.transform(filled[self.linear_cols_]))
        return np.hstack(parts)


def make_model(C: float, s: dict) -> Pipeline:
    lr = s["logistic"]
    prep = Prepare(n_knots=lr["n_knots"], min_distinct=lr["spline_min_distinct"], clip=tuple(lr["clip_quantiles"]))
    return Pipeline([("prep", prep), ("clf", LogisticRegression(C=C, max_iter=lr["max_iter"]))])


def out_of_fold(dev: pd.DataFrame, cols: list[str], fold: pd.Series, C: float, s: dict,
                label: pd.Series | None = None) -> pd.Series:
    """Each row's predicted risk from the model fitted on the other folds. `label` replaces the training labels
    (the shuffle test); the rows are always scored against their own fold's model."""
    y = dev[TARGET] if label is None else label
    pred = pd.Series(np.nan, index=dev.index)
    for k in sorted(fold.unique()):
        train, valid = fold != k, fold == k
        model = make_model(C, s).fit(dev.loc[train, cols], y[train])
        pred[valid] = model.predict_proba(dev.loc[valid, cols])[:, 1]
    return pred


def fit_and_score(dev: pd.DataFrame, cols: list[str], train: pd.Series, valid: pd.Series, C: float, s: dict) -> pd.Series:
    """Fit on the `train` rows and predict the `valid` rows (the forward-chaining check)."""
    model = make_model(C, s).fit(dev.loc[train, cols], dev.loc[train, TARGET])
    return pd.Series(model.predict_proba(dev.loc[valid, cols])[:, 1], index=dev.index[valid])


def best(grid: pd.DataFrame) -> pd.Series:
    """The grid row with the highest mean cross-validated AUROC (G7); a tie goes to the smaller feature set, then
    the stronger penalty (smaller C), the simpler model."""
    return grid.sort_values(["auroc", "n_features", "C"], ascending=[False, True, True]).iloc[0]


def choose(dev: pd.DataFrame, fold: pd.Series, s: dict, task: str) -> tuple[pd.DataFrame, pd.Series, dict]:
    """The grid of step 6c: each candidate feature set (all features, the task's core set) and each C, scored by the
    mean out-of-fold AUROC; returns the grid, the chosen row (`best`) and the feature sets by name."""
    lr = s["logistic"]
    sets = {"all features": feature_columns(dev), "core set": core_columns(dev, lr["core"][task])}
    rows = []
    for name, cols in sets.items():
        for C in lr["C_grid"]:
            f = per_fold(dev[TARGET], out_of_fold(dev, cols, fold, C, s), fold)
            rows.append({"set": name, "n_features": len(cols), "C": C, "auroc": f["auroc"].mean(),
                         "auroc_sd": f["auroc"].std(ddof=1), "auprc": f["auprc"].mean()})
    grid = pd.DataFrame(rows)
    return grid, best(grid), sets
