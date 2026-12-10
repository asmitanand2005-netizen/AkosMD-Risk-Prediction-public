"""Step 8b: the causes of the Phase 8 check's mismatches, shown by code (design section 6, the exit rule).

The check's exit rule lets a mismatch pass only when code shows its cause and the user signs it off. This script
looks for that cause on the development rows (the test rows are not read), using the hidden synthetic truth, which
is a debugging file and never a model input:
- for each mismatched hypertension feature, by fifths of its value (and missing): the rows, the label rate, the
  rate of true loss of control among members truly controlled at the index month (the truth, as in step 7d), the
  label's sensitivity (true losses that are labelled), and the mean number of BP readings (kiosk readings and home
  readings) in the label window. If the true loss rises with the feature while the label falls, and the readings
  fall, the model's direction comes from what the label can see, not from the outcome (a label effect);
- if the true loss does not move with the feature at all, the feature carries no outcome signal in the synthetic
  data (the design marks its generator mechanism "none");
- for the refill gap, the mechanism behind the selection effect: among rows truly controlled at the index month,
  whether the member was in a true treatment lapse at the index time (`lapses.csv`) and the member's true systolic
  BP at joining (`members.csv`), by fifths of the gap, and the gap's link with a true loss within each lapse status;
- for HbA1c and eGFR, an adjusted comparison: a logistic regression of the outcome on the feature (per standard
  deviation) and on age, sex, BMI, the two diabetes flags and the kiosk BP means, against the truth and against the
  label, with 95% intervals from resampling members.
Every number comes from code.

Usage:  python scripts/mismatch_causes_8b.py --cohorts <cohorts> --features <features>
            --chunks <seed42> <seed43> ...   (each chunk folder holds canonical/ and raw/_truth/)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.checks.diabetes_truth import load_truth                     # noqa: E402
from akosmd_risk.checks.hypertension_truth import true_bp_status             # noqa: E402
from akosmd_risk.evaluation.report import evaluation_settings, num, table    # noqa: E402
from akosmd_risk.explain.groups import age_band                               # noqa: E402
from akosmd_risk.labels.hypertension import WINDOW_DAYS                      # noqa: E402
from akosmd_risk.models.data import development_rows                         # noqa: E402

FEATURES = ["rx_bp_days_since_last", "lab_hba1c_last", "lab_egfr_last"]
IDS = ["member_id", "index_time"]


def readings_in_window(rows: pd.DataFrame, vitals: pd.DataFrame, days: int) -> pd.Series:
    """BP readings (kiosk and home systolic rows) with event_time in (T, T + days], per row."""
    v = vitals.loc[vitals["measure"] == "sbp", ["member_id", "event_time"]]
    j = rows[IDS].reset_index().merge(v, on="member_id")
    inside = (j["event_time"] > j["index_time"]) & (j["event_time"] <= j["index_time"] + pd.Timedelta(days=days))
    return j[inside].groupby("index").size().reindex(rows.index, fill_value=0)


def fifths(x: pd.Series) -> pd.Series:
    """Fifths of the measured values, and "missing". Ties are split by row order (rank method "first"), so every
    fifth has the same size even when a value repeats; a fifth's value range can therefore touch the next one's."""
    out = pd.Series("missing", index=x.index, dtype=object)
    m = x.notna()
    if m.sum():
        q = pd.qcut(x[m].rank(method="first"), 5, labels=[f"fifth {i}" for i in range(1, 6)])
        out[m] = q.astype(str)
    return out


def by_fifth(feature: pd.Series, label: np.ndarray, truth: pd.DataFrame, readings: pd.Series) -> pd.DataFrame:
    d = pd.DataFrame({"bin": fifths(feature).to_numpy(), "value": feature.to_numpy(), "label": label,
                      "controlled": truth["controlled_at_index"].to_numpy(), "loss": truth["true_loss"].to_numpy(),
                      "readings": readings.to_numpy()})
    rows = []
    for b, g in d.groupby("bin", sort=True):
        c = g[g["controlled"]]
        losses = c[c["loss"]]
        rows.append({"bin": b, "range": "" if b == "missing" else f"{g['value'].min():.1f} to {g['value'].max():.1f}",
                     "rows": len(g), "label_rate": g["label"].mean(),
                     "true_loss_rate": c["loss"].mean() if len(c) else np.nan,
                     "label_sensitivity": losses["label"].mean() if len(losses) else np.nan,
                     "mean_readings": g["readings"].mean()})
    return pd.DataFrame(rows)


def trend(t: pd.DataFrame, col: str) -> float:
    """The rank correlation between the fifth's position and a column, over the measured fifths (+1 rising)."""
    m = t[t["bin"] != "missing"]
    return float(pd.Series(range(len(m))).corr(m[col].reset_index(drop=True), method="spearman")) if len(m) > 2 else np.nan


def rank_corr(x: pd.Series, y: pd.Series) -> float:
    """Spearman correlation on the rows where the feature was measured (NaN with fewer than 30 rows)."""
    d = pd.DataFrame({"x": np.asarray(x, dtype=float), "y": np.asarray(y, dtype=float)}).dropna()
    return float(d["x"].corr(d["y"], method="spearman")) if len(d) >= 30 and d["x"].nunique() > 1 else np.nan


COVARIATES = ["demo_age", "demo_male", "kiosk_bmi_last", "dx_diabetes", "rx_glucose_lowering", "kiosk_sbp_mean_90",
              "kiosk_dbp_mean_90"]
N_BOOT = 200


def in_lapse_at(rows: pd.DataFrame, lapses: pd.DataFrame) -> pd.Series:
    """Whether each row's member was in a true treatment lapse at the index time (start <= T < end; an open lapse,
    with no end, counts)."""
    j = rows[IDS].reset_index().merge(lapses, on="member_id")
    inside = (j["lapse_start"] <= j["index_time"]) & (j["lapse_end"].isna() | (j["index_time"] < j["lapse_end"]))
    hit = j.loc[inside, "index"].unique()
    return pd.Series(rows.index.isin(hit), index=rows.index)


def adjusted_coef(x: pd.DataFrame, y: np.ndarray) -> float:
    """The feature's coefficient (the last column, per standard deviation) in an essentially unpenalised logistic
    regression of y on the columns."""
    from sklearn.linear_model import LogisticRegression
    return float(LogisticRegression(C=1e6, max_iter=5000).fit(x, y).coef_[0][-1])


def adjusted(feature: str, d: pd.DataFrame, outcomes: dict[str, str], seed: int = 0) -> list[tuple]:
    """For each outcome column, the feature's adjusted coefficient and a 95% interval from resampling members (the
    rows where the feature was measured; missing covariates filled with their median; every column standardised)."""
    x = d[d[feature].notna()]
    cols = COVARIATES + [feature]
    X = x[cols].fillna(x[cols].median())
    X = (X - X.mean()) / X.std()
    members = x["member_id"].to_numpy()
    groups = pd.Series(np.arange(len(x))).groupby(members).apply(np.array).to_list()
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT)]
    out = []
    for name, col in outcomes.items():
        y = x[col].astype(int).to_numpy()
        boot = [adjusted_coef(X.iloc[i], y[i]) for i in draws]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out.append((feature, name, num(len(x)), f"{adjusted_coef(X, y):+.3f}", f"{lo:+.3f} to {hi:+.3f}"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--cohorts", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--chunks", type=Path, nargs="+", required=True)
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "study" / "mismatch_causes_8b.md")
    args = ap.parse_args(argv)
    dev = development_rows("hypertension", args.splits, args.cohorts, args.features)
    truths = [load_truth(c / "raw") for c in args.chunks]
    monthly = pd.concat([t["monthly"] for t in truths], ignore_index=True)
    lapses = pd.concat([t["lapses"] for t in truths], ignore_index=True)
    joined = pd.concat([pd.read_csv(c / "raw" / "_truth" / "members.csv", usecols=["mem_ref", "sbp_at_join"],
                                    dtype={"mem_ref": str}) for c in args.chunks], ignore_index=True)
    sbp_join = joined.set_index("mem_ref")["sbp_at_join"]
    truth = true_bp_status(dev[IDS], monthly, WINDOW_DAYS)
    vitals = pd.concat([pd.read_parquet(c / "canonical" / "vitals.parquet", columns=["member_id", "measure", "event_time"])
                        for c in args.chunks], ignore_index=True)
    readings = readings_in_window(dev, vitals, WINDOW_DAYS)
    out = ["# The causes of the Phase 8 check's mismatches (step 8b)\n",
           "Generated by `scripts/mismatch_causes_8b.py`; do not edit by hand. Hypertension development rows only "
           "(the test rows are not read); the truth is the hidden monthly true BP (a debugging file, never a model "
           f"input), as in step 7d. {num(len(dev))} rows; {num(int(truth['controlled_at_index'].sum()))} truly "
           "controlled in the index month.\n"]
    summary = []
    for f in FEATURES:
        t = by_fifth(dev[f], dev["label"].to_numpy(), truth, readings)
        out.append(f"## `{f}`\n")
        out.append(table(["Fifth", "Values", "Rows", "Label rate", "True loss rate (truly controlled at index)",
                          "Label sensitivity (true losses labelled)", "Mean BP readings in the window"],
                         [(r.bin, r.range, num(r.rows), f"{r.label_rate:.3f}", f"{r.true_loss_rate:.3f}",
                           f"{r.label_sensitivity:.3f}", f"{r.mean_readings:.1f}") for r in t.itertuples()]) + "\n")
        summary.append((f, f"{trend(t, 'label_rate'):+.2f}", f"{trend(t, 'true_loss_rate'):+.2f}",
                        f"{trend(t, 'label_sensitivity'):+.2f}", f"{trend(t, 'mean_readings'):+.2f}"))
    bands = evaluation_settings()["subgroups"]["age_bands"]
    band = age_band(dev["demo_age"], bands)
    ctrl = truth["controlled_at_index"].to_numpy()
    out.append("## Within age bands\n\nAmong rows truly controlled at the index month, the rank correlation between "
               "each feature and a true loss of control, overall and within each age band (age is in the model, so "
               "a feature's own effect in the model is the one left after age). In brackets the controlled rows of "
               "the band; \"too few\" where fewer than 30 of them had the feature measured. Age only: the adjusted "
               "comparison below also holds sex, BMI, the diabetes flags and the kiosk BP means.\n")

    def corr_text(x, y) -> str:
        r = rank_corr(x, y)
        return "too few" if np.isnan(r) else f"{r:+.3f}"

    rows_ = []
    for f in FEATURES:
        cells = [f, corr_text(dev[f][ctrl], truth['true_loss'][ctrl])]
        for b in sorted(band.unique()):
            sel = ctrl & (band == b).to_numpy()
            cells.append(f"{corr_text(dev[f][sel], truth['true_loss'][sel])} ({num(int(sel.sum()))})")
        rows_.append(cells)
    out.append(table(["Feature", "All ages", *sorted(band.unique())], rows_) + "\n")

    # the refill gap: the mechanism behind the selection effect
    c = dev[ctrl].assign(loss=truth["true_loss"].to_numpy()[ctrl].astype(float),
                         in_lapse=in_lapse_at(dev[ctrl], lapses).astype(float),
                         sbp_at_join=dev.loc[ctrl, "member_id"].map(sbp_join).to_numpy())
    gap = "rx_bp_days_since_last"
    out.append("## The refill gap: why a longer gap goes with less true loss of control\n\n"
               "Among rows truly controlled at the index month: whether the member was in a true treatment lapse at "
               "the index time (from `lapses.csv`), the member's true systolic BP at joining (from `members.csv`), "
               "and the true loss rate, by fifths of the refill gap:\n")
    t = c.assign(bin=fifths(c[gap]).to_numpy())
    out.append(table(["Fifth", "Rows", "In a lapse at the index time", "Mean true systolic BP at joining",
                      "True loss rate"],
                     [(b, num(len(g)), f"{g['in_lapse'].mean():.3f}", f"{g['sbp_at_join'].mean():.1f}",
                       f"{g['loss'].mean():.3f}") for b, g in t.groupby("bin", sort=True)]) + "\n")
    out.append(table(["Rank correlation", "Value"], [
        ("refill gap with being in a lapse", f"{rank_corr(c[gap], c['in_lapse']):+.3f}"),
        ("refill gap with true systolic BP at joining", f"{rank_corr(c[gap], c['sbp_at_join']):+.3f}"),
        ("being in a lapse with a true loss", f"{rank_corr(c['in_lapse'], c['loss']):+.3f}"),
        ("true systolic BP at joining with a true loss", f"{rank_corr(c['sbp_at_join'], c['loss']):+.3f}"),
        ("refill gap with a true loss, all rows", f"{rank_corr(c[gap], c['loss']):+.3f}")]) + "\n")
    out.append("Within each lapse status, the refill gap against a true loss (if the gap's link mostly disappears, "
               "it is carried by who is in a lapse yet still controlled):\n")
    out.append(table(["In a lapse at the index time", "Rows", "True loss rate",
                      "Mean true systolic BP at joining", "Refill gap with a true loss"],
                     [("yes" if k else "no", num(len(g)), f"{g['loss'].mean():.3f}", f"{g['sbp_at_join'].mean():.1f}",
                       f"{rank_corr(g[gap], g['loss']):+.3f}") for k, g in c.groupby("in_lapse", sort=True)]) + "\n")

    # HbA1c and eGFR: adjusted for age, sex, BMI, the diabetes flags and the kiosk BP means
    a = c.assign(label=dev.loc[ctrl, "label"].to_numpy())
    out.append("## HbA1c and eGFR, adjusted\n\n"
               "Among rows truly controlled at the index month where the feature was measured: the feature's "
               "coefficient per standard deviation in a logistic regression that also holds "
               f"{', '.join(f'`{x}`' for x in COVARIATES)} (missing values filled with the median, every column "
               f"standardised), against a true loss of control and against the label, with 95% intervals from "
               f"{N_BOOT} resamples of members (seed 0). A positive coefficient means a higher value goes with more "
               "loss of control. An interval that holds 0 shows no clear link after the adjustment.\n")
    adj = []
    for f in ("lab_hba1c_last", "lab_egfr_last"):
        adj += adjusted(f, a, {"true loss of control": "loss", "label": "label"})
    out.append(table(["Feature", "Outcome", "Rows", "Adjusted coefficient per SD", "95% interval"], adj) + "\n")
    out.insert(2, "Trend across the five fifths (rank correlation of the fifth's position with each column; +1 rises "
               "steadily with the feature, -1 falls):\n\n" + table(
                   ["Feature", "Label rate", "True loss rate", "Label sensitivity", "BP readings in the window"],
                   summary) + "\n")
    args.report.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
