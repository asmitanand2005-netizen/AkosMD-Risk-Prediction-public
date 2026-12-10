"""Step 6b: the folds inside development (design section 2.5; decision G5).

Five folds grouped by member and stratified by label (guide 12.3): all of a member's index dates are in one fold,
and each fold has about the same share of events. Every model in Phase 6 uses the same folds, so their scores are
comparable fold by fold. A forward-chaining check fits on the earlier development periods and validates on the
latest one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_folds(dev: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """The fold (0 to n_folds - 1) of each development row. The folds do not depend on the order the rows arrive in
    (scikit-learn works from the sorted member IDs; a test pins it)."""
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=dev.index, dtype=int)
    for k, (_, valid) in enumerate(cv.split(np.zeros(len(dev)), dev["label"], groups=dev["member_id"])):
        fold.iloc[valid] = k
    return fold


def forward_chain(dev: pd.DataFrame, latest: pd.Series, fold: pd.Series) -> pd.Series:
    """The forward-chaining check, built like the main split (design 2.2, option B): the members of folds 0 and 1
    (about 40%) validate on the latest development year (`latest`: the 12 months before the test period, design
    2.5), the other members train on the earlier index dates, and
    everything else is unused. Choosing members by fold, not by who appears in the latest period, keeps the
    choice blind to outcomes (removing the latest period's members from training would keep mostly members still
    healthy and enrolled, the bias found in the step 6a design review)."""
    validators = fold.isin([0, 1])
    out = np.select([latest & validators, ~latest & ~validators], ["validate", "train"], "unused")
    return pd.Series(out, index=dev.index)
