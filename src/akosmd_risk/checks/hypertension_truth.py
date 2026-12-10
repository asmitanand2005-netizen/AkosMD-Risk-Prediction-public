"""How good are the hypertension labels against the hidden truth? (design 7.3)

The truth is the monthly true BP after treatment (monthly.parquet, Indian calendar months). The index
month is the month containing T; the window months run from the month after it to the month containing
T + 182 days. Whole months differ from the label window, which biases PPV upwards; the "inner" variant
uses only months fully inside the window and biases the other way, so the two bracket the effect.
"""
from __future__ import annotations

import pandas as pd

IST = "Asia/Kolkata"


def month_start(t: pd.Series) -> pd.Series:
    """The Indian calendar month containing each time, as its first moment in UTC (the truth's month key)."""
    local = t.dt.tz_convert(IST).dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    return local.dt.tz_localize(IST).dt.tz_convert("UTC")


def true_bp_status(X: pd.DataFrame, monthly: pd.DataFrame, window_days: int = 182) -> pd.DataFrame:
    """For each index date: truly controlled or uncontrolled in the index month, and whether any window
    month (all, or only those fully inside the window) was truly uncontrolled (140/90 or more)."""
    m0 = month_start(X["index_time"])
    m1 = month_start(X["index_time"] + pd.Timedelta(days=window_days))
    mon = monthly[["member_id", "month", "true_sbp", "true_dbp"]]
    mon = mon.assign(month=mon["month"].dt.tz_convert("UTC"),
                     uncontrolled=(mon["true_sbp"] >= 140) | (mon["true_dbp"] >= 90))
    q = pd.DataFrame({"member_id": X["member_id"], "m0": m0.astype(mon["month"].dtype),
                      "m1": m1.astype(mon["month"].dtype)}).reset_index()
    j = q.merge(mon, on="member_id")
    at_index = j[j["month"] == j["m0"]].set_index("index")["uncontrolled"]
    window = j[(j["month"] > j["m0"]) & (j["month"] <= j["m1"])]
    inner = window[window["month"] < window["m1"]]
    out = pd.DataFrame(index=X.index)
    out["uncontrolled_at_index"] = at_index.reindex(X.index).fillna(False).astype(bool)
    out["controlled_at_index"] = at_index.reindex(X.index).eq(False)
    out["any_uncontrolled_window"] = X.index.isin(window.loc[window["uncontrolled"], "index"].unique())
    out["any_uncontrolled_inner"] = X.index.isin(inner.loc[inner["uncontrolled"], "index"].unique())
    top = window.groupby("index")[["true_sbp", "true_dbp"]].max().reindex(X.index)
    out["window_max_sbp"], out["window_max_dbp"] = top["true_sbp"], top["true_dbp"]
    out["true_loss"] = out["controlled_at_index"] & out["any_uncontrolled_window"]
    out["true_loss_inner"] = out["controlled_at_index"] & out["any_uncontrolled_inner"]
    return out


# The generator moves diastolic readings by 0.6 times the systolic offset (src/akosmd_risk/synth/care.py,
# the kiosk white-coat offset and the home offsets).
DIASTOLIC_SHARE = 0.6
HOME_SESSIONS = 8


def noise_needed(pos: pd.DataFrame, monthly: pd.DataFrame, care: dict) -> pd.Series:
    """For each label 1: how many standard deviations of measurement noise the completing evidence
    needed, given the true BP in the Indian month of the completion. Kiosk route: one reading against
    140/90 (true BP plus the white-coat offset; noise of one reading). Home route: a mean of 8 sessions
    against 135/85 (true BP minus the smaller, morning home offset; noise of one reading over the root
    of 8). The smaller of the systolic and diastolic needs is taken: either side completes the rule.
    A value near 0 or below means the truth itself was close to the threshold."""
    mon = monthly[["member_id", "month", "true_sbp", "true_dbp"]]
    q = pd.DataFrame({"member_id": pos["member_id"], "route": pos["route"],
                      "month": month_start(pos["completed_time"]).astype(mon["month"].dtype)}).reset_index()
    j = q.merge(mon, on=["member_id", "month"], how="left").set_index("index")
    white, (ks, kd) = care["kiosk_white_coat"], care["kiosk_sd"]
    off, (hs, hd) = care["home_offset"][0], care["home_sd"]
    root = HOME_SESSIONS ** 0.5
    kiosk = pd.concat([(140 - (j["true_sbp"] + white)) / ks,
                       (90 - (j["true_dbp"] + DIASTOLIC_SHARE * white)) / kd], axis=1).min(axis=1)
    home = pd.concat([(135 - (j["true_sbp"] - off)) / (hs / root),
                      (85 - (j["true_dbp"] - DIASTOLIC_SHARE * off)) / (hd / root)], axis=1).min(axis=1)
    return kiosk.where(j["route"] == "kiosk", home).reindex(pos.index)
