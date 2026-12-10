"""BP readings and home sessions from canonical vitals (design section 2 and 4.3). Shared by the
hypertension labels (step 4c) and, later, the vitals features (step 5d)."""
from __future__ import annotations

import numpy as np
import pandas as pd

SESSION_SECONDS = 120     # readings within 2 minutes of a session's first reading are one session (guide 9.3)


def bp_readings(vitals: pd.DataFrame, device: str) -> pd.DataFrame:
    """One row per BP reading: a systolic row and a diastolic row sharing member, device and event
    time (a reading with only one of the two is not used). `high` is the clinic threshold: systolic
    140 or more, or diastolic 90 or more."""
    v = vitals[vitals["device_type"] == device]
    keys = ["member_id", "event_time"]
    extra = ["entry_mode"] if "entry_mode" in v.columns else []
    sbp = v.loc[v["measure"] == "sbp", keys + ["available_time", "value"] + extra].rename(columns={"value": "sbp"})
    dbp = v.loc[v["measure"] == "dbp", keys + ["value"]].rename(columns={"value": "dbp"})
    # One-to-one on valid tables: the vitals key (member, measure, device, event_time) is unique.
    # The adapter writes both rows of a reading from one raw row, so its times and entry mode agree.
    r = sbp.merge(dbp, on=keys, validate="one_to_one").sort_values(keys).reset_index(drop=True)
    r["high"] = (r["sbp"] >= 140) | (r["dbp"] >= 90)
    return r


def session_numbers(group: np.ndarray, seconds: np.ndarray, limit: float = SESSION_SECONDS) -> np.ndarray:
    """Session number of each reading (rows sorted by group, then time). A session holds the readings
    within `limit` seconds (120 for home sessions) of its FIRST reading; the next reading after that starts a
    new session (anchored, not chained, so a session never lasts more than `limit`). The kiosk visit features
    use the same grouping with 10 minutes (step 5d follow-up, 22 Oct 2026)."""
    n = len(seconds)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    new = np.ones(n, dtype=bool)
    new[1:] = (group[1:] != group[:-1]) | (seconds[1:] - seconds[:-1] > limit)
    # Runs longer than the limit (readings each close to the previous one) are split from their anchor.
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], n)
    for s, e in zip(starts, ends):
        if seconds[e - 1] - seconds[s] > limit:
            anchor = seconds[s]
            for i in range(s + 1, e):
                if seconds[i] - anchor > limit:
                    new[i] = True
                    anchor = seconds[i]
    return np.cumsum(new) - 1


def home_sessions(readings: pd.DataFrame, group: str = "member_id") -> pd.DataFrame:
    """Home sessions within each `group`: mean systolic and diastolic of the session's readings, timed
    at its last reading's event_time and available at its latest available_time (design 4.3). `start_time`
    is its first reading's event_time (the step 5d morning and evening features read it)."""
    r = readings.sort_values([group, "event_time"]).reset_index(drop=True)
    seconds = (r["event_time"] - pd.Timestamp("2000-01-01", tz="UTC")) / pd.Timedelta(seconds=1)
    r["session"] = session_numbers(r[group].to_numpy(), seconds.to_numpy())
    return (r.groupby("session", sort=True)
              .agg(**{group: (group, "first"), "start_time": ("event_time", "min"), "event_time": ("event_time", "max"),
                      "available_time": ("available_time", "max"), "sbp": ("sbp", "mean"), "dbp": ("dbp", "mean"),
                      "n_readings": ("sbp", "size")})
              .reset_index(drop=True))


def latest_synced(rows: pd.DataFrame, by) -> pd.DataFrame:
    """Per group `by`, the row with the latest available_time, ties broken by the latest event_time: the
    hypertension index reading, for the cohort and for its features (step 5a design, F11)."""
    return rows.sort_values(["available_time", "event_time"], kind="stable").drop_duplicates(by, keep="last")
