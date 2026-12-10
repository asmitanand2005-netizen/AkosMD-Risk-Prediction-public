"""Phase 6: the scores and checks every model shares (steps 6c and 6d), so the models are compared on the same code.

- `per_fold`: AUROC, AUPRC, Brier score and the mean predicted risk on each fold's rows;
- the shuffle test (guide 12.5): `shuffled_within_folds` and `shuffle_check`;
- the too-good lines (guide 12.5 items 1 and 7; rule 5): `strongest_single` and `too_good_flags`.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def per_fold(label: pd.Series, score: pd.Series, fold: pd.Series) -> pd.DataFrame:
    """The scores of each fold's rows (out-of-fold predictions, so each fold is scored by the model that never saw it)."""
    rows = []
    for k in sorted(fold.unique()):
        y, p = label[fold == k], score[fold == k]
        rows.append({"fold": k, "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
                     "brier": brier_score_loss(y, p.clip(0, 1)), "mean_pred": p.mean(), "event_rate": y.mean()})
    return pd.DataFrame(rows)


def shuffled_within_folds(label: pd.Series, fold: pd.Series, seed: int) -> pd.Series:
    """The labels shuffled inside each fold (guide 12.5), keeping each fold's event count."""
    rng = np.random.default_rng(seed)
    out = label.copy()
    for k in sorted(fold.unique()):
        idx = label.index[fold == k]
        out[idx] = rng.permutation(label[idx].to_numpy())
    return out


def shuffle_check(label: pd.Series, fold: pd.Series, out_of_fold: Callable[[pd.Series], pd.Series], seeds) -> pd.Series:
    """The shuffle test (guide 12.5): for each seed, every label is shuffled, `out_of_fold(shuffled)` fits the model
    fold by fold on the shuffled labels, and each validation fold is scored against its own shuffled labels. Nothing
    real links the features to those labels, so the mean AUROC over the folds should be about 0.5; a leak from
    validation rows into the fit (a median, a knot, a coefficient) lets the model recall them and lifts it above
    0.5. A leaked early-stopping round chooses only a tree count, a weak leak this test may barely show;
    `tests/models/test_boosting.py::test_a_validation_row_depends_on_nothing_else_in_its_fold` is the guard for it. Scoring against the true labels instead would hide that: a model fitted on noise
    leans at random on a strong feature such as HbA1c, and against the true labels that lean alone swings the AUROC
    far from 0.5 either way."""
    out = {}
    for seed in seeds:
        shuffled = shuffled_within_folds(label, fold, seed)
        pred = out_of_fold(shuffled)
        out[seed] = np.mean([roc_auc_score(shuffled[fold == k], pred[fold == k]) for k in sorted(fold.unique())])
    return pd.Series(out)


def strongest_single(dev: pd.DataFrame, cols: list[str], n: int = 5) -> list[tuple[str, float]]:
    """The n features whose raw value (missing filled with the median) alone separates events best, with that AUROC
    (below 0.5 when higher values mean lower risk). A model's score is read against them."""
    y = dev["label"]
    aurocs = [(c, roc_auc_score(y, dev[c].astype(float).fillna(dev[c].median()))) for c in cols]
    return sorted(aurocs, key=lambda x: -abs(x[1] - 0.5))[:n]


def too_good_flags(single: list[tuple[str, float]], model_auroc: float, lines: dict) -> list[str]:
    """Each crossing of the guide's lines, in words, for step 7d's formal review: a model AUROC above
    `model_auroc` (12.5 item 7) and a single feature above `single_feature_auroc` (12.5 item 1)."""
    flags = []
    if model_auroc > lines["model_auroc"]:
        flags.append(f"the model's AUROC reaches {model_auroc:.3f}, above the guide's {lines['model_auroc']:g} (12.5 "
                     "item 7: a formal review)")
    for c, a in single:
        if max(a, 1 - a) > lines["single_feature_auroc"]:
            flags.append(f"`{c}` alone reaches {max(a, 1 - a):.3f}, above the guide's {lines['single_feature_auroc']:g} "
                         "(12.5 item 1: it needs a clinical explanation)")
    return flags
