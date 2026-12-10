"""Step 7a: 95% intervals by a bootstrap that resamples members, not rows (guide 15.2; design section 7, J6).

A member can have several index dates, and their outcomes are related, so resampling rows would treat them as
independent and make the intervals too narrow. Each resample draws members with replacement and takes all of a
drawn member's rows (a member drawn twice brings its rows twice). The interval is the 2.5th and 97.5th percentile of
the resampled values. A paired comparison scores two models on the same resampled members, so the difference keeps
the pairing. The model is held fixed: the interval shows the uncertainty from which members were sampled, not from
refitting.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def member_rows(member_id) -> list[np.ndarray]:
    """The row positions of each member, in order of first appearance."""
    codes, _ = pd.factorize(pd.Series(member_id))
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, bounds)


def resample_indices(rows: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One resample: as many members as there are, drawn with replacement, each bringing all its rows."""
    pick = rng.integers(0, len(rows), len(rows))
    return np.concatenate([rows[i] for i in pick])


def bootstrap(member_id, y, scores: dict, statistic: Callable, n_boot: int, seed: int) -> pd.DataFrame:
    """The statistic on every resample. `scores` maps a name to a risk array; `statistic(y, scores)` returns a dict of
    numbers for one resample (it sees every score on the same rows, so differences are paired). A resample with only
    one outcome class is skipped, since AUROC is undefined on it; the count kept is in `.attrs["kept"]`."""
    y = np.asarray(y)
    scores = {k: np.asarray(v, dtype=float) for k, v in scores.items()}
    rows, rng, out = member_rows(member_id), np.random.default_rng(seed), []
    for _ in range(n_boot):
        idx = resample_indices(rows, rng)
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(statistic(y[idx], {k: v[idx] for k, v in scores.items()}))
    res = pd.DataFrame(out)
    res.attrs["kept"] = len(out)
    return res


def interval(values: pd.Series) -> tuple[float, float]:
    """The percentile 95% interval of resampled values."""
    return float(values.quantile(0.025)), float(values.quantile(0.975))
