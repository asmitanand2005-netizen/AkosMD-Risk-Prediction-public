"""Shared pieces for adapters: reading raw files, times, and the row log.

An adapter turns one source's raw files into the five canonical tables
(Phase 1, `schema.py`). Every raw row gets exactly one disposition in the
row log: used, or dropped with a reason (design: docs/design/phase3_adapter.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
USED, DROPPED = "used", "dropped"
LOG_COLUMNS = ["file", "line", "disposition", "reason", "notes"]


def read_raw(path: Path) -> pd.DataFrame:
    """A raw CSV with every field as text (blanks stay ""), plus its 1-based line number."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.insert(0, "line", np.arange(1, len(df) + 1))
    return df


def local_to_utc(text: pd.Series, pattern: str, tz: str = IST) -> pd.Series:
    """Parse local-time text in one exact format and convert to UTC. Unreadable text gives NaT."""
    t = pd.to_datetime(text, format=pattern, errors="coerce")
    return t.dt.tz_localize(tz).dt.tz_convert("UTC")


def sort_key(times: pd.Series) -> np.ndarray:
    """Times as integers (nanoseconds since 1970) for fast sorting; missing times sort last."""
    ns = times.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]").to_numpy().astype("int64")
    return np.where(times.isna().to_numpy(), np.iinfo("int64").max, ns)


def epoch_ms_to_utc(text: pd.Series) -> pd.Series:
    """Epoch milliseconds (UTC) to times. Absurd numbers (not finite, before 1970 or after 2100)
    become missing first: pandas would otherwise raise on them instead of returning NaT."""
    ms = pd.to_numeric(text.str.strip(), errors="coerce")
    ms = ms.where(np.isfinite(ms) & (ms >= 0) & (ms <= 4_102_444_800_000))
    return pd.to_datetime(ms, unit="ms", utc=True)


def outside_membership(log: "RowLog", ref: pd.Series, when: pd.Series, members: pd.DataFrame) -> None:
    """Drop events after the member left (`after_leaving`) or before they were born
    (`before_birth`). Phase 1 requires both; real members keep using apps after leaving."""
    m = members.set_index("member_id")
    when = when.set_axis(ref.index)
    left = ref.map(m["left_at"])
    born = ref.map(m["birth_date"])
    log.drop((when > left).fillna(False).to_numpy(), "after_leaving")       # comparisons with a missing time are False
    log.drop((when < born).fillna(False).to_numpy(), "before_birth")


class RowLog:
    """Collects one disposition per raw row."""

    def __init__(self, file: str, lines: pd.Series):
        self.file = file
        self.lines = lines.to_numpy()
        self.reason = np.full(len(lines), "", dtype=object)
        self.notes = np.full(len(lines), "", dtype=object)

    def drop(self, mask, reason: str) -> None:
        """Drop rows for a reason, unless an earlier rule already dropped them (first reason wins)."""
        mask = np.asarray(mask, dtype=bool) & (self.reason == "")
        self.reason[mask] = reason

    def note(self, mask, note: str) -> None:
        mask = np.asarray(mask, dtype=bool)
        self.notes = np.where(mask & (self.notes == ""), note,
                              np.where(mask, self.notes.astype(object) + ";" + note, self.notes)).astype(object)

    @property
    def kept(self) -> np.ndarray:
        return self.reason == ""

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({"file": self.file, "line": self.lines,
                             "disposition": np.where(self.kept, USED, DROPPED),
                             "reason": self.reason, "notes": self.notes})


@dataclass
class AdapterResult:
    tables: dict = field(default_factory=dict)      # canonical table name -> DataFrame
    log: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=LOG_COLUMNS))
    unknown: dict = field(default_factory=dict)     # things the reference tables could not map, for the summary
