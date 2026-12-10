"""Step 8c: the model cards' plots, each with a table of the same numbers (design section 8, K9; guide 17.1).

- The summary plot: the mean absolute contribution of each feature (recalibrated log-odds, development rows).
- A dependence plot per top feature: each development row's contribution against its value (a sample of rows, drawn
  with a fixed seed), with the mean contribution of each bin of values drawn over it. For an additive model the
  points fall on one curve: the shape the model learned for that feature.
The table beside each plot holds the binned values, so every number a reader needs is in the text; a plot only
shows it. Rows where the feature is missing are their own bin: the model gives them one contribution.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                         # no screen: files only
import matplotlib.pyplot as plt               # noqa: E402
import numpy as np                            # noqa: E402
import pandas as pd                           # noqa: E402

MISSING = "missing"


def binned(values: pd.Series, contrib: pd.Series, n_bins: int = 10) -> pd.DataFrame:
    """Mean contribution by bin of the feature's values: one bin per value when there are at most `n_bins`
    distinct values (flags, small counts), else bins of about equal size by quantile; missing values last, in
    their own bin. Columns: bin, rows, low, high, mean_value, mean_contribution."""
    v = pd.Series(values.to_numpy(dtype=float))
    c = pd.Series(contrib.to_numpy(dtype=float))
    seen = v.notna()
    if v[seen].nunique() <= n_bins:
        key = v.where(seen)
    else:
        key = pd.qcut(v[seen], n_bins, duplicates="drop").cat.codes.reindex(v.index)
    d = pd.DataFrame({"key": key, "v": v, "c": c})
    out = (d[seen].groupby("key").agg(rows=("c", "size"), low=("v", "min"), high=("v", "max"),
                                       mean_value=("v", "mean"), mean_contribution=("c", "mean"))
           .reset_index(drop=True))
    out.insert(0, "bin", [str(i + 1) for i in range(len(out))])
    if (~seen).any():
        out.loc[len(out)] = [MISSING, int((~seen).sum()), np.nan, np.nan, np.nan, float(c[~seen].mean())]
    out["rows"] = out["rows"].astype(int)
    return out


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight", metadata={"Software": None})   # no version stamp in the file
    plt.close(fig)


def summary_plot(importance: pd.Series, path: Path, title: str) -> None:
    """Horizontal bars of the mean absolute contributions, largest at the top."""
    imp = importance.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1.2))
    ax.barh(imp.index, imp.to_numpy(), color="#3b6ea5")
    ax.set_xlabel("Mean absolute contribution (recalibrated log-odds)")
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _save(fig, path)


def dependence_plot(values: pd.Series, contrib: pd.Series, bins: pd.DataFrame, path: Path, feature: str,
                    sample: int = 4000, seed: int = 0) -> None:
    """Contribution against value for a sample of rows, with the binned means over it. Missing rows are left out
    of the scatter; their one contribution is in the table."""
    v = pd.Series(values.to_numpy(dtype=float))
    c = pd.Series(contrib.to_numpy(dtype=float))
    seen = v.notna().to_numpy()
    idx = np.flatnonzero(seen)
    if len(idx) > sample:
        idx = np.sort(np.random.default_rng(seed).choice(idx, sample, replace=False))
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.scatter(v.iloc[idx], c.iloc[idx], s=6, alpha=0.25, color="#3b6ea5", linewidths=0)
    b = bins[bins["bin"] != MISSING]
    ax.plot(b["mean_value"], b["mean_contribution"], color="#c0504d", marker="o", markersize=3, linewidth=1.2,
            label="mean by bin")
    ax.axhline(0, color="grey", linewidth=0.6)
    ax.set_xlabel(feature)
    ax.set_ylabel("Contribution (recalibrated log-odds)")
    ax.legend(fontsize=8, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _save(fig, path)
