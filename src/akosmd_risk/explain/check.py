"""Step 8b: the Phase 8 check, "the explanations make clinical sense", declared in advance (design section 6; K6).

The expected direction of every feature is declared in `configs/explanations.yaml` before any model direction was
computed. The check, for each task's main model:

1. **Direction.** Each judged unit must show its declared sign. A unit is a feature judged alone, or a family of
   features measuring the same quantity (judged against its anchor: the sign of the rank correlation between the
   family's summed contribution and the anchor, on rows where the anchor was measured; with two anchors both must
   match). A feature alone is judged by the sign of the rank correlation between its value and its contribution,
   on rows where it was measured. A unit is judged only if its mean absolute contribution (recalibrated log-odds)
   reaches the floor, and only if its declaration is "higher" or "lower"; every other direction is reported, not
   judged. A spline feature judged alone whose contribution curve slopes against its declaration over more than the
   flag share of its 5th to 95th percentile range is flagged, which counts like a mismatch.
2. **Perturbation** (guide 16.5), on the test rows where the feature was measured, for each feature judged alone: a
   continuous value moved by plus and minus one development standard deviation (then through the frozen
   preparation, which may clip it), a 0 or 1 flag flipped, a count moved by one (never below 0). The mean change in
   the recalibrated risk must have the declared sign. The clipped share is reported: the share of those rows where
   the frozen clipping changed at least one of the two moved values (the move partly or wholly absorbed).
3. **Agreement.** Each judged unit's direction on the test rows matches its direction on the development rows.

A family's members are also reported one by one (never judged; design section 6): each member's own direction, the
sign of the rank correlation between its value and its own contribution.

The check passes when nothing mismatches, or when every mismatch has a cause shown by code and signed off by the
user (design section 6, the exit rule). This module only measures; it never changes a model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from akosmd_risk.evaluation.freeze import platt_apply

SIGN = {"higher": 1, "lower": -1}


def units(present: list[str], families: dict) -> dict[str, list[str]]:
    """The units of the check: each family with two or more members in the model, and every other feature alone.
    Returns {unit: its features in the model}."""
    out, taken = {}, set()
    for fam, spec in families.items():
        members = [f for f in spec["members"] if f in present]
        if len(members) > 1:
            out[fam] = members
            taken |= set(members)
    for f in present:
        if f not in taken:
            out[f] = [f]
    return out


def rank_sign(x: pd.Series, y: pd.Series) -> int:
    """The sign of the rank correlation (+1, -1, or 0 when undefined or exactly 0)."""
    ok = x.notna() & y.notna()
    if ok.sum() < 3 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return 0
    rho = spearmanr(x[ok], y[ok]).statistic
    return 0 if not np.isfinite(rho) or rho == 0 else int(np.sign(rho))


def unit_direction(unit: str, features: list[str], contrib: pd.DataFrame, rows: pd.DataFrame,
                   families: dict) -> dict[str, int]:
    """The unit's observed direction against each of its anchors (a feature alone is its own anchor)."""
    summed = contrib[features].sum(axis=1)
    anchors = families[unit]["anchors"] if unit in families else features
    return {a: rank_sign(rows[a], summed) for a in anchors}


def expected_of(unit: str, features: list[str], declared: dict, families: dict) -> str:
    """A family's expectation is its anchors' (all must agree); a feature's is its own; undeclared means "none"."""
    if unit in families:
        exp = {declared.get(a, {}).get("expected", "none") for a in families[unit]["anchors"]}
        return exp.pop() if len(exp) == 1 else "none"
    return declared.get(features[0], {}).get("expected", "none")


def against_share(saved: dict, rows: pd.DataFrame, feature: str, expected: str, percentiles: list,
                  n_grid: int = 101) -> float | None:
    """For a spline feature, the share of its percentile range over which the contribution curve slopes against
    the declaration (None for a feature that is not a spline feature). The curve is read through the frozen
    preparation on a grid of values, every other input held at its first row's value: for an additive model the
    curve's shape does not depend on the other inputs."""
    prep = saved["model"].named_steps["prep"]
    if feature not in prep.spline_cols_ or expected not in SIGN:
        return None
    measured = rows[feature].dropna()
    lo, hi = np.percentile(measured, percentiles)
    if hi <= lo:
        return None
    grid = np.linspace(lo, hi, n_grid)
    probe = pd.concat([rows[saved["columns"]].iloc[[0]]] * n_grid, ignore_index=True)
    probe[feature] = grid
    if f"{feature}_missing" in probe:
        probe[f"{feature}_missing"] = 0
    curve = saved["model"].decision_function(probe)
    steps = np.sign(np.diff(curve))
    return float(np.mean(steps == -SIGN[expected]))


def kind_of(values: pd.Series) -> str:
    """How a feature is perturbed: a 0 or 1 flag, a count (whole numbers, few values), or a continuous value."""
    v = values.dropna()
    if set(v.unique()) <= {0, 1}:
        return "flag"
    if (v == v.round()).all() and v.nunique() <= 20:
        return "count"
    return "continuous"


def clipped_share(up: pd.Series, down: pd.Series, lo: float, hi: float) -> float:
    """The share of rows where clipping to [lo, hi] changes the moved-up value or the moved-down value."""
    return float(((up > hi) | (down < lo)).mean())


def perturbation(saved: dict, platt: dict, test: pd.DataFrame, dev: pd.DataFrame, feature: str) -> dict:
    """The mean change in recalibrated risk when the feature is moved on the test rows where it was measured, as
    the change for "higher" (a flag set to 1 against 0; a count or value moved up against down), and the clipped
    share: the share of rows where the frozen clipping changed the moved-up or the moved-down value (so part or all
    of the move was absorbed; NaN when the feature is not clipped). The standard deviation is the development
    rows'."""
    cols = saved["columns"]
    rows = test[test[feature].notna()]
    if rows.empty:
        return {"kind": kind_of(dev[feature]), "rows": 0, "change": np.nan, "clipped_share": np.nan}

    def risk(frame):
        return platt_apply(saved["model"].predict_proba(frame[cols])[:, 1], platt)

    kind = kind_of(dev[feature])
    up, down = rows.copy(), rows.copy()
    if kind == "flag":
        up[feature], down[feature] = 1, 0
    elif kind == "count":
        up[feature] = rows[feature] + 1
        down[feature] = (rows[feature] - 1).clip(lower=0)
    else:
        sd = dev[feature].std()
        up[feature] = rows[feature] + sd
        down[feature] = rows[feature] - sd
    clipped = np.nan
    prep = saved["model"].named_steps["prep"]
    if kind == "continuous" and feature in prep.clip_cols_:
        lo, hi = prep.low_[feature], prep.high_[feature]
        clipped = clipped_share(up[feature], down[feature], lo, hi)
    change = float(np.mean(risk(up) - risk(down)))
    return {"kind": kind, "rows": int(len(rows)), "change": change, "clipped_share": clipped}


def phase8_check(saved: dict, platt: dict, dev: pd.DataFrame, test: pd.DataFrame, dev_contrib: pd.DataFrame,
                 test_contrib: pd.DataFrame, declared: dict, families: dict, s: dict) -> pd.DataFrame:
    """One row per unit: its features, declaration, size, whether it is judged, its directions on the development
    and test rows, the spline flag, the perturbation, and the verdict ("pass", "mismatch" or "reported"). Each
    family is followed by one reported row per member (`family` names it; empty for a unit)."""
    a = platt["slope"]
    present = list(dev_contrib.columns)
    out = []
    for unit, feats in units(present, families).items():
        expected = expected_of(unit, feats, declared, families)
        size = float(dev_contrib[feats].sum(axis=1).abs().mean() * abs(a))
        judged = size >= s["floor"] and expected in SIGN
        d_dev = unit_direction(unit, feats, dev_contrib, dev, families)
        d_test = unit_direction(unit, feats, test_contrib, test, families)
        row = {"unit": unit, "family": "", "features": ", ".join(feats), "expected": expected,
               "mechanism": "; ".join(sorted({declared.get(f, {}).get("mechanism", "not declared") for f in feats})),
               "size": size, "judged": judged,
               "direction_dev": ", ".join(f"{k} {v:+d}" for k, v in d_dev.items()),
               "direction_test": ", ".join(f"{k} {v:+d}" for k, v in d_test.items()),
               "against_share": None, "perturbation_change": np.nan, "clipped_share": np.nan, "problems": ""}
        problems = []
        if judged:
            want = SIGN[expected]
            if any(v != want for v in d_dev.values()):
                problems.append("direction on development rows")
            if d_test != d_dev:
                problems.append("test direction differs from development")
            if len(feats) == 1:
                share = against_share(saved, dev, feats[0], expected, s["range_percentiles"])
                row["against_share"] = share
                if share is not None and share > s["flag_share"]:
                    problems.append("curve against the declaration")
                p = perturbation(saved, platt, test, dev, feats[0])
                row["perturbation_change"], row["clipped_share"] = p["change"], p["clipped_share"]
                if not np.isfinite(p["change"]) or np.sign(p["change"]) != want:
                    problems.append("perturbation")
        row["problems"] = "; ".join(problems)
        row["verdict"] = ("mismatch" if problems else "pass") if judged else "reported"
        out.append(row)
        if unit in families:
            out += [member_row(f, unit, dev_contrib, test_contrib, dev, test, declared, a) for f in feats]
    return pd.DataFrame(out)


def member_row(feature: str, family: str, dev_contrib: pd.DataFrame, test_contrib: pd.DataFrame, dev: pd.DataFrame,
               test: pd.DataFrame, declared: dict, slope: float) -> dict:
    """One family member reported on its own (never judged): its declaration, size and its own direction, the sign
    of the rank correlation between its value and its own contribution, on the development and the test rows."""
    return {"unit": feature, "family": family, "features": feature,
            "expected": declared.get(feature, {}).get("expected", "none"),
            "mechanism": declared.get(feature, {}).get("mechanism", "not declared"),
            "size": float(dev_contrib[feature].abs().mean() * abs(slope)), "judged": False,
            "direction_dev": f"{feature} {rank_sign(dev[feature], dev_contrib[feature]):+d}",
            "direction_test": f"{feature} {rank_sign(test[feature], test_contrib[feature]):+d}",
            "against_share": None, "perturbation_change": np.nan, "clipped_share": np.nan, "problems": "",
            "verdict": "reported"}


def missing_vs_measured(contrib: pd.DataFrame, rows: pd.DataFrame, platt: dict) -> pd.DataFrame:
    """For each feature with a missing indicator: the mean contribution (recalibrated) of rows where it was missing
    against rows where it was measured, so the effect of "not measured" is reported, not hidden."""
    out = []
    for f in contrib.columns:
        flag = f"{f}_missing"
        if flag not in rows:
            continue
        miss = rows[flag] == 1
        out.append({"feature": f, "missing_share": float(miss.mean()),
                    "mean_when_missing": float(contrib.loc[miss, f].mean() * platt["slope"]) if miss.any() else np.nan,
                    "mean_when_measured": float(contrib.loc[~miss, f].mean() * platt["slope"]) if (~miss).any() else np.nan})
    return pd.DataFrame(out)
