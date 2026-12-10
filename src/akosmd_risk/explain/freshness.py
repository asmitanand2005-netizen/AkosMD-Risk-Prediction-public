"""Step 8b: "data as of" beside a local explanation (design section 7, K7; guide 17.4).

A member's data are as of the latest `available_time`, at or before the index time, among the canonical rows of the
sources the task's model reads (the two-timestamp rule: what our systems could see at T, never what happened later).
The sources come from the features' prefixes: `lab_` reads lab results, `kiosk_` the kiosk vitals, `home_` the home
BP vitals, `rx_` prescriptions and `dx_` diagnoses. Demographics have no available time and are left out.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

# prefix of a model feature -> (canonical table, device_type for vitals or None)
SOURCES = {"lab_": ("lab_results", None), "kiosk_": ("vitals", "kiosk"), "home_": ("vitals", "home_bp"),
           "rx_": ("prescriptions", None), "dx_": ("diagnoses", None)}


def sources_of(features: list[str]) -> list[tuple[str, str | None]]:
    """The (table, device) pairs the features are read from, in the order of SOURCES."""
    return [src for prefix, src in SOURCES.items() if any(f.startswith(prefix) for f in features)]


def available_times(chunks: list[Path], members: list[str], sources: list[tuple[str, str | None]]) -> pd.DataFrame:
    """Every available_time of the members' rows in the sources, from each chunk's canonical tables."""
    out = []
    ids = sorted(set(members))
    for chunk in chunks:
        for table, device in sources:
            cols = ["member_id", "available_time"] + (["device_type"] if device else [])
            t = pq.read_table(Path(chunk) / "canonical" / f"{table}.parquet", columns=cols,
                              filters=[("member_id", "in", ids)]).to_pandas()
            if device:
                t = t[t["device_type"] == device]
            out.append(t[["member_id", "available_time"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["member_id", "available_time"])


def data_as_of(cases: pd.DataFrame, times: pd.DataFrame) -> pd.Series:
    """For each case (member_id, index_time), the latest available_time at or before its index time (NaT when the
    member had no row yet). Indexed like `cases`."""
    j = cases[["member_id", "index_time"]].assign(_row=range(len(cases))).merge(times, on="member_id")
    seen = j[j["available_time"] <= j["index_time"]]
    latest = seen.groupby("_row")["available_time"].max().reindex(range(len(cases)))
    return pd.Series(latest.array, index=cases.index, name="data_as_of")
