"""Step 5b: the as-of engine (design sections 1 to 3).

The building blocks every feature family uses:
- `pairs_from` takes only (member_id, index_time) from a cohort table (the allow-list, F1);
- `visible_rows` joins rows to pairs and keeps those visible at the as-of time and inside a closed
  window [as_of - W days, as_of] by event_time (rules 1, 2 and 9);
- `lab_samples` keeps one version per lab sample, the one visible at the as-of time (rule 3);
- `home_sessions_at` builds home BP sessions from visible device readings only (rule 4);
- the aggregations (`last`, `largest`, `count`, `spread`, `slope_per_year`, `days_since`) apply the
  minimum number of points and the minimum span (F5), returning a missing value when they are not met;
- `with_missing_indicators` adds a `_missing` column per feature (F4).
Every result is one row per pair, in the pairs' order.
"""
from __future__ import annotations

import pandas as pd

from akosmd_risk.labels.bp import bp_readings, home_sessions

DAY = pd.Timedelta(days=1)
YEAR_DAYS = 365.25


# ------------------------------------------------------------------ the pairs (rules 6 and 9)

def pairs_from(cohort: pd.DataFrame, gap_days: int = 0) -> pd.DataFrame:
    """The (member_id, index_time) pairs of a cohort table, and nothing else (F1: the allow-list), with the
    as-of time T minus the gap. Every other cohort column, the label included, is left behind."""
    pairs = cohort[["member_id", "index_time"]].reset_index(drop=True)
    if pairs["index_time"].isna().any():
        raise ValueError("every index_time must be a time")
    if pairs.duplicated().any():
        raise ValueError("each (member_id, index_time) must appear once")
    return pairs.assign(as_of=pairs["index_time"] - gap_days * DAY)


# ------------------------------------------------------------------ visible rows (rules 1, 2, 9)

def visible_rows(pairs: pd.DataFrame, rows: pd.DataFrame, window_days: float | None = None) -> pd.DataFrame:
    """Rows of each pair's member that are visible at its as-of time (available_time at or before it) and,
    when a window is given, have event_time in [as_of - window_days, as_of]. Column `q` is the pair's position."""
    q = pairs[["member_id", "as_of"]].reset_index(names="q")
    j = q.merge(rows, on="member_id")
    keep = (j["available_time"] <= j["as_of"]) & (j["event_time"] <= j["as_of"])
    if window_days is not None:
        keep &= j["event_time"] >= j["as_of"] - window_days * DAY
    return j[keep].reset_index(drop=True)


def lab_samples(pairs: pd.DataFrame, lab_results: pd.DataFrame, loinc: str, window_days: float | None) -> pd.DataFrame:
    """One row per lab sample (member, LOINC, event_time) visible at each as-of time: the version with the
    latest available_time at or before it (Phase 3 design, labs rule 8). A sample counts once."""
    rows = visible_rows(pairs, lab_results[lab_results["loinc"] == loinc], window_days)
    rows = rows.sort_values(["q", "event_time", "available_time"])
    return rows.drop_duplicates(["q", "event_time"], keep="last").reset_index(drop=True)


def kiosk_readings(vitals: pd.DataFrame) -> pd.DataFrame:
    """Kiosk BP readings (systolic and diastolic of one moment)."""
    return bp_readings(vitals, "kiosk")


def kiosk_measure(vitals: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Kiosk rows of one measure (weight_kg, height_cm, pulse ...)."""
    return vitals[(vitals["device_type"] == "kiosk") & (vitals["measure"] == measure)]


def home_sessions_at(pairs: pd.DataFrame, vitals: pd.DataFrame, window_days: float | None,
                     include_manual: bool = False) -> pd.DataFrame:
    """Home BP sessions per pair, built only from the device readings visible at its as-of time, so no session
    spans the as-of time (design rule 4; F7: manual readings are left out unless asked). A session that
    straddles the window's start keeps only its readings inside the window, as the labels' sessions do."""
    home = bp_readings(vitals, "home_bp")
    if not include_manual:
        home = home[home["entry_mode"] != "manual"]
    seen = visible_rows(pairs, home, window_days)
    return home_sessions(seen, group="q")


# ------------------------------------------------------------------ aggregations (one value per pair)

def _per_pair(pairs: pd.DataFrame, values: pd.Series) -> pd.Series:
    return values.reindex(range(len(pairs)))


def last(pairs: pd.DataFrame, rows: pd.DataFrame, column: str = "value") -> pd.Series:
    """The value of the latest row by event_time (ties: the later available_time), per pair."""
    r = rows.sort_values(["q", "event_time", "available_time"]).drop_duplicates("q", keep="last")
    return _per_pair(pairs, r.set_index("q")[column])


def largest(pairs: pd.DataFrame, rows: pd.DataFrame, column: str = "value") -> pd.Series:
    return _per_pair(pairs, rows.groupby("q")[column].max())


def count(pairs: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """How many rows per pair; 0, not missing, when there are none (design section 2)."""
    return _per_pair(pairs, rows.groupby("q").size()).fillna(0).astype(int)


def _enough(rows: pd.DataFrame, min_points: int, min_span_days: float) -> pd.Index:
    """Pairs with at least min_points rows whose first and last event_time are at least min_span_days apart."""
    g = rows.groupby("q")["event_time"]
    span = (g.max() - g.min()) / DAY
    ok = (g.size() >= min_points) & (span >= min_span_days)
    return ok[ok].index


def spread(pairs: pd.DataFrame, rows: pd.DataFrame, min_points: int, min_span_days: float = 0,
           column: str = "value") -> pd.Series:
    """Standard deviation (n - 1) per pair; missing below the minimum points or span."""
    good = rows[rows["q"].isin(_enough(rows, min_points, min_span_days))]
    return _per_pair(pairs, good.groupby("q")[column].std(ddof=1))


def slope_per_year(pairs: pd.DataFrame, rows: pd.DataFrame, min_points: int, min_span_days: float,
                   column: str = "value") -> pd.Series:
    """Least-squares slope of value against event_time, in units per year; missing below the minimum points
    or span (F5: two results days apart would give an extreme slope)."""
    good = rows[rows["q"].isin(_enough(rows, min_points, min_span_days))]
    if good.empty:
        return _per_pair(pairs, pd.Series(dtype=float))
    years = (good["event_time"] - good.groupby("q")["event_time"].transform("min")) / DAY / YEAR_DAYS
    d = pd.DataFrame({"q": good["q"], "x": years, "y": good[column].astype(float)})
    d["dx"] = d["x"] - d.groupby("q")["x"].transform("mean")
    d["dy"] = d["y"] - d.groupby("q")["y"].transform("mean")
    num = (d["dx"] * d["dy"]).groupby(d["q"]).sum()
    den = (d["dx"] ** 2).groupby(d["q"]).sum()
    return _per_pair(pairs, num / den)


def days_since(pairs: pd.DataFrame, rows: pd.DataFrame, to: pd.Series | None = None) -> pd.Series:
    """Days from the latest row's event_time to the as-of time (or to `to`, one time per pair); missing
    when there is no row."""
    latest = _per_pair(pairs, rows.groupby("q")["event_time"].max())
    end = pairs["as_of"] if to is None else to
    return (end - latest) / DAY


# ------------------------------------------------------------------ missing values (design section 2)

def with_missing_indicators(features: pd.DataFrame, never_missing: tuple[str, ...] = ()) -> pd.DataFrame:
    """Every feature that can be missing gets a companion `<name>_missing` (0 or 1), placed after it. Features
    that are never missing (counts, which are 0 when nothing happened; 0 or 1 flags; age) get none (F4)."""
    out = {}
    for name in features.columns:
        out[name] = features[name]
        if name not in never_missing:
            out[f"{name}_missing"] = features[name].isna().astype(int)
    return pd.DataFrame(out, index=features.index)


def member_values(pairs: pd.DataFrame, members: pd.DataFrame, column: str) -> pd.Series:
    """A members-table column for each pair (no time involved; never `left_at`, design rule 7)."""
    if column == "left_at":
        raise ValueError("left_at is future information and is never a feature input")
    values = members.set_index("member_id")[column].reindex(pairs["member_id"].to_numpy())
    return pd.Series(values.array, index=pairs.index)

