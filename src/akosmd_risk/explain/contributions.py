"""Step 8b: each feature's contribution to a member's predicted log-odds (design sections 3 and 4; K2, K3).

A feature's contribution is how far it moves the member's log-odds away from the base value, the mean log-odds over
the background rows (the development rows). Base plus contributions add up to the member's log-odds exactly.

- Logistic regression is additive in its inputs: each feature reaches the log-odds only through its own expanded
  columns (its spline pieces, or its one standardised column) and its missing indicator, which enters as its own
  column. A feature's contribution is the sum, over those columns, of the weight times the column minus its mean
  over the background rows. For an additive model that is exactly its interventional Shapley value, so no `shap`
  package is needed. `brute_force_gap` checks it against the slow definition.
- LightGBM gives its own TreeSHAP values (`pred_contrib=True`); its base is its expected value.
- The frozen Platt recalibration is a straight line on the log-odds scale (slope a, intercept b), so on the scale of
  the reported risk a contribution is a times the raw one and the base is a times the raw base plus b.

Nothing here fits or changes a model: the models are the ones frozen in step 7b.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MISSING = "_missing"


def feature_of(column: str) -> str:
    """The feature a model column belongs to: a missing indicator joins its feature."""
    return column.removesuffix(MISSING)


def column_owners(prep) -> list[str]:
    """The input column behind each expanded column of a fitted `Prepare`, in the order `Prepare.transform` stacks
    them: every spline feature's pieces, feature by feature, then the standardised columns. The count is checked
    against the spline transformer, so a change in how columns are stacked fails loudly instead of crediting a
    column to the wrong feature."""
    n_spline = prep.spline_.n_features_out_ if prep.spline_ is not None else 0
    k = len(prep.spline_cols_)
    if k and n_spline % k:
        raise ValueError("the spline columns do not divide evenly between the spline features")
    per = n_spline // k if k else 0
    return [c for c in prep.spline_cols_ for _ in range(per)] + list(prep.linear_cols_)


@dataclass
class Explained:
    """Contributions on the raw log-odds scale (one column per feature, indicators joined), the model's raw log-odds
    for each row, and the base value. `scaled` returns them on the reported (recalibrated) scale."""
    contributions: pd.DataFrame
    log_odds: np.ndarray
    base: float

    def scaled(self, platt: dict) -> "Explained":
        a, b = platt["slope"], platt["intercept"]
        return Explained(self.contributions * a, a * self.log_odds + b, a * self.base + b)

    def gap(self) -> float:
        """The largest distance between base plus contributions and the model's log-odds (exactly 0 in theory)."""
        return float(np.max(np.abs(self.base + self.contributions.sum(axis=1).to_numpy() - self.log_odds)))


def logistic(saved: dict, rows: pd.DataFrame, background: pd.DataFrame | None = None) -> Explained:
    """Exact contributions of a frozen logistic regression (`saved` holds the pipeline and its column list). The base
    is the mean log-odds over `background` (default: the rows themselves)."""
    pipe, cols = saved["model"], saved["columns"]
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Z = prep.transform(rows[cols])
    Zb = Z if background is None else prep.transform(background[cols])
    owners = column_owners(prep)
    if len(owners) != Z.shape[1]:
        raise ValueError("the expanded columns and their owners do not match")
    w = clf.coef_[0]
    mean = Zb.mean(axis=0)
    per_column = pd.DataFrame((Z - mean) * w, columns=owners, index=rows.index)
    contrib = per_column.T.groupby(feature_of, sort=False).sum().T
    order = list(dict.fromkeys(feature_of(c) for c in cols))       # the features in the model's column order
    return Explained(contrib[order], clf.decision_function(Z), float(clf.intercept_[0] + mean @ w))


def lightgbm(booster, X: pd.DataFrame) -> Explained:
    """LightGBM's own TreeSHAP contributions (raw score), indicators joined to their feature."""
    c = booster.predict(X, pred_contrib=True)
    contrib = pd.DataFrame(c[:, :-1], columns=list(X.columns), index=X.index).T.groupby(feature_of, sort=False).sum().T
    base = c[:, -1]
    if np.ptp(base) > 1e-9:
        raise ValueError("LightGBM's expected value differs between rows")
    return Explained(contrib, booster.predict(X, raw_score=True), float(base[0]))


def brute_force_gap(saved: dict, rows: pd.DataFrame, explained: Explained, n_rows: int = 20, n_back: int = 200,
                    seed: int = 0) -> float:
    """The largest gap between the contributions and their definition, computed the slow way. For sampled rows, each
    feature (with its missing indicator) is replaced by its value in each of a sample of background rows; the exact
    contribution against that sample is the row's log-odds minus the mean log-odds over the replacements. Ours,
    against the same sample, is the row's contribution minus the sample's mean contribution. Additivity alone cannot
    catch an expanded column credited to the wrong feature; this can."""
    pipe, cols = saved["model"], saved["columns"]
    rng = np.random.default_rng(seed)
    back_idx = rng.choice(len(rows), min(n_back, len(rows)), replace=False)
    back = rows[cols].iloc[back_idx].reset_index(drop=True)
    contrib = explained.contributions
    gap = 0.0
    for i in rng.choice(len(rows), min(n_rows, len(rows)), replace=False):
        x = rows[cols].iloc[[i]]
        fx = pipe.decision_function(x)[0]
        for feat in contrib.columns:
            own = [c for c in cols if feature_of(c) == feat]
            swapped = pd.concat([x] * len(back), ignore_index=True)
            swapped[own] = back[own].to_numpy()
            exact = fx - pipe.decision_function(swapped).mean()
            ours = contrib.iloc[i][feat] - contrib.iloc[back_idx][feat].mean()
            gap = max(gap, abs(exact - ours))
    return gap


def importance(contrib: pd.DataFrame) -> pd.Series:
    """Mean absolute contribution of each column, largest first (the global ranking)."""
    return contrib.abs().mean().sort_values(ascending=False)
