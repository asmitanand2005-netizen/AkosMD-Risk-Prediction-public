"""Step 7a: the metrics of the standard evaluation report (design `docs/design/phase7_evaluation.md` sections 6 and 7;
guide Part 15). Each function takes the labels `y` (0 or 1) and the predicted risks `p` as arrays and returns plain
numbers, so the same code scores the development out-of-fold predictions, the test set and every bootstrap resample.

- Discrimination: AUROC, AUPRC (with the event rate beside it, its value for a model that knows nothing).
- Calibration: the slope and calibration-in-the-large from a logistic regression on the logit of the risk; observed
  over expected events; the Brier score; a table by tenths of risk with an interval per tenth.
- Thresholds: the table of guide 15.3, and the two ways a threshold is chosen (a sensitivity target, a share flagged).
- Clinical use: net benefit (guide 15.4) and the two-category net reclassification against a comparator (15.5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-6     # risks are kept inside [EPS, 1 - EPS] before taking a logit


def _arrays(y, p) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y, dtype=float), np.asarray(p, dtype=float)


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _logistic_fit(y: np.ndarray, x: np.ndarray | None, offset: np.ndarray, iterations: int = 50) -> np.ndarray:
    """Unpenalised logistic regression by Newton's method: an intercept, a slope on `x` when given, and a fixed
    `offset` added to the linear predictor. Small and exact, so the calibration measures need no extra package.
    Returns NaN when there is no answer: constant risks (the system cannot be solved) or complete separation (the
    slope grows without end, so the steps never settle). A bootstrap counts those resamples instead of crashing."""
    X = np.ones((len(y), 1)) if x is None else np.column_stack([np.ones(len(y)), x])
    beta = np.zeros(X.shape[1])
    for _ in range(iterations):
        mu = 1 / (1 + np.exp(-np.clip(X @ beta + offset, -30, 30)))
        w = mu * (1 - mu)
        try:
            step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - mu))
        except np.linalg.LinAlgError:
            return np.full(X.shape[1], np.nan)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            return beta
    return np.full(X.shape[1], np.nan)


def calibration_slope(y, p) -> float:
    """The slope of a logistic regression of the label on the logit of the risk: 1 is ideal; above 1 the risks are
    too bunched together, below 1 too spread out (guide 15.2)."""
    y, p = _arrays(y, p)
    return float(_logistic_fit(y, logit(p), np.zeros(len(y)))[1])


def calibration_in_the_large(y, p) -> float:
    """The intercept that would have to be added to every logit for the risks to average to the event rate (the
    logit is kept as an offset with slope 1): 0 is ideal; above 0 the risks are too low overall."""
    y, p = _arrays(y, p)
    return float(_logistic_fit(y, None, logit(p))[0])


def point_metrics(y, p) -> dict:
    """Every single-number measure of the report, for one set of labels and risks."""
    y, p = _arrays(y, p)
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "event_rate": y.mean(),
            "brier": float(np.mean((p - y) ** 2)), "cal_slope": calibration_slope(y, p),
            "cal_intercept": calibration_in_the_large(y, p), "o_e": y.sum() / p.sum()}


def wilson_interval(events: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The Wilson 95% interval for a proportion: unlike the plain one, it stays inside 0 to 1 when the count of
    events is small, which a tenth of diabetes risks always is."""
    if n == 0:
        return (np.nan, np.nan)
    phat = events / n
    centre = (phat + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Risks split into `bins` groups of about equal size (by rank), with the mean predicted risk, the observed event
    rate and its Wilson 95% interval per group (guide 15.6). Equal risks are split between groups by row order, so
    the groups stay equal in size; it needs at least `bins` rows."""
    y, p = _arrays(y, p)
    group = np.minimum((pd.Series(p).rank(method="first").to_numpy() - 1) * bins // len(p), bins - 1).astype(int)
    rows = []
    for g in range(bins):
        m = group == g
        events, n = int(y[m].sum()), int(m.sum())
        lo, hi = wilson_interval(events, n)
        rows.append({"group": g + 1, "n": n, "mean_risk": p[m].mean(), "observed": events / n, "events": events,
                     "observed_lo": lo, "observed_hi": hi})
    return pd.DataFrame(rows)


def threshold_for_sensitivity(y, p, target: float) -> float:
    """The highest threshold that still flags at least `target` of the events: the risk of the k-th highest-risk
    event, k being the target times the number of events, rounded up (design section 6)."""
    y, p = _arrays(y, p)
    k = int(np.ceil(target * y.sum()))
    if k < 1:
        raise ValueError("a sensitivity target needs a target above 0 and at least one event")
    return float(np.sort(p[y == 1])[::-1][k - 1])


def threshold_for_share(p, share: float) -> float:
    """The risk of the member at rank `share` of everyone: flagging at or above it flags that share (slightly more
    when risks tie at the threshold)."""
    p = np.sort(np.asarray(p, dtype=float))[::-1]
    return float(p[max(int(share * len(p)), 1) - 1])


def _ratio(a, b) -> float:
    """a / b, or NaN when b is 0 (for example, PPV when nothing is flagged)."""
    return a / b if b else np.nan


def threshold_row(y, p, t: float) -> dict:
    """Guide 15.3 at one threshold: flag when the risk is at or above `t`."""
    y, p = _arrays(y, p)
    flag = p >= t
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    return {"threshold": t, "sensitivity": _ratio(tp, tp + fn), "specificity": _ratio(tn, tn + fp),
            "ppv": _ratio(tp, tp + fp), "npv": _ratio(tn, tn + fn), "flagged": _ratio(tp + fp, len(y)),
            "alerts_per_1000": _ratio(1000 * (tp + fp), len(y)), "alerts_per_true_case": _ratio(tp + fp, tp),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def risk_band_table(y, p, edges) -> pd.DataFrame:
    """Rows counted in fixed bands of risk ([edge, next edge), the last band closed): a histogram of the risks and,
    with the observed rate and its Wilson interval per band, the calibration where decisions are made, in the tail
    that tenths of risk lump together (guide 15.6)."""
    y, p = _arrays(y, p)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (p >= lo) & ((p < hi) if i < len(edges) - 2 else (p <= hi))
        events, n = int(y[m].sum()), int(m.sum())
        o_lo, o_hi = wilson_interval(events, n)
        rows.append({"band_lo": lo, "band_hi": hi, "n": n, "share": n / len(p), "events": events,
                     "mean_risk": p[m].mean() if n else np.nan, "observed": _ratio(events, n),
                     "observed_lo": o_lo, "observed_hi": o_hi})
    return pd.DataFrame(rows)


def net_benefit(y, p, t: float) -> dict:
    """Net benefit at threshold probability t (guide 15.4): true positives per member, less false positives per
    member weighted by t / (1 - t), the exchange rate the threshold implies; with treating everyone and no one."""
    y, p = _arrays(y, p)
    n, w = len(y), t / (1 - t)
    flag = p >= t
    tp, fp = (flag & (y == 1)).sum(), (flag & (y == 0)).sum()
    prev = y.mean()
    return {"threshold": t, "model": tp / n - fp / n * w, "treat_all": prev - (1 - prev) * w, "treat_none": 0.0}


def decision_curve(y, p, thresholds) -> pd.DataFrame:
    return pd.DataFrame([net_benefit(y, p, t) for t in thresholds])


def useful_range(curve: pd.DataFrame) -> tuple[float, float] | None:
    """The lowest and highest threshold at which the model's net benefit beats both treating everyone and treating
    no one; None when it never does. (A range with gaps is reported by its ends; the curve itself shows the gaps.)"""
    better = curve["model"] > np.maximum(curve["treat_all"], curve["treat_none"])
    if not better.any():
        return None
    return (float(curve.loc[better, "threshold"].min()), float(curve.loc[better, "threshold"].max()))


def nri(y, flag_model, flag_comparator) -> dict:
    """The two-category net reclassification improvement (guide 15.5) of a model's flags over a comparator's: among
    events, the share moved up minus the share moved down, which is the model's sensitivity minus the comparator's;
    among non-events, the share moved down minus up, which is the specificity difference. Reported separately."""
    y = np.asarray(y, dtype=int)
    a, b = np.asarray(flag_model, dtype=bool), np.asarray(flag_comparator, dtype=bool)
    ev, ne = y == 1, y == 0
    return {"events": float((a[ev] & ~b[ev]).mean() - (~a[ev] & b[ev]).mean()),
            "non_events": float((~a[ne] & b[ne]).mean() - (a[ne] & ~b[ne]).mean())}
