"""Step 6a: the member-and-time split (docs/design/phase6_models.md section 2; guide 12.2).

Each member is drawn once, by a fixed hash of the member ID, to the development side or the test side (G1).
Development keeps the development-side members' index dates before the test period; the test set keeps the
test-side members' index dates in the test period (G2). Everything else is unused: a member's rows on the
other side of the cut would be close copies of rows they have in the other set. A client named in
`external_clients` (G4) is taken out of both and becomes an external test set.

The draw looks at nothing but the member ID, so it cannot select by outcome (the design review of 22 Oct 2026
found that removing the test period's members from development raised the development label rate).

`load_split` returns development rows only; the test and external sets need `unlock=True` (Phase 7, once), and
then their hash must match the lock recorded in configs/splits.yaml.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from akosmd_risk.labels.lists import settings

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "splits.yaml"
SETS = ("development", "test", "external", "unused")


def split_settings(path: Path = CONFIG) -> dict:
    s = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not 0 < s["test_share"] < 1:
        raise ValueError("test_share must be between 0 and 1")
    if len(s["member_hash_key"]) != 16:
        raise ValueError("member_hash_key must be 16 characters (pandas' hash key length)")
    return s


def drawn_to_test(member_id: pd.Series, share: float, key: str) -> np.ndarray:
    """True for members drawn to the test side: a hash of the member ID alone, so a member's side never
    depends on other members, on their records or on their outcome."""
    h = pd.util.hash_pandas_object(pd.Series(member_id).astype(str), index=False, hash_key=key).to_numpy()
    return (h % 10_000) < share * 10_000


def period_start(task: str, s: dict) -> pd.Timestamp:
    """The first moment of the test period, in UTC."""
    return pd.Timestamp(s["test_from"][task], tz=settings()["timezone"]).tz_convert("UTC")


def assign(cohort: pd.DataFrame, task: str, client: pd.Series, s: dict) -> pd.DataFrame:
    """Each (member_id, index_time) of the cohort with its set. `client` maps member_id to corporate client.
    Only the identifiers are read from the cohort; the label is not looked at."""
    pairs = cohort[["member_id", "index_time"]].reset_index(drop=True)
    later = (pairs["index_time"] >= period_start(task, s)).to_numpy()
    drawn = drawn_to_test(pairs["member_id"], s["test_share"], s["member_hash_key"])
    external = pairs["member_id"].map(client).isin(s["external_clients"]).to_numpy()
    out = np.select([external, ~drawn & ~later, drawn & later], ["external", "development", "test"], "unused")
    return pairs.assign(set=out)


def rows_hash(split: pd.DataFrame, which: tuple[str, ...] = ("test", "external")) -> str:
    """SHA-256 of the chosen sets' (set, member_id, index_time), sorted, so row order does not matter."""
    rows = split[split["set"].isin(which)].sort_values(["set", "member_id", "index_time"])
    text = "\n".join(f"{a}|{b}|{c.isoformat()}" for a, b, c in rows[["set", "member_id", "index_time"]].itertuples(index=False))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check(split: pd.DataFrame, task: str, s: dict) -> list[str]:
    """The Phase 6 check on one split: every problem found, empty when the split is sound."""
    problems = []
    if not split["set"].isin(SETS).all():
        problems.append("unknown set name")
    if split.duplicated(["member_id", "index_time"]).any():
        problems.append("an index date appears twice")
    sides = split[split["set"] != "unused"].groupby("member_id")["set"].nunique()
    if (sides > 1).any():
        problems.append(f"{int((sides > 1).sum())} members in more than one set")
    dev, test = split[split["set"] == "development"], split[split["set"] == "test"]
    if len(dev) and len(test) and dev["index_time"].max() >= test["index_time"].min():
        problems.append("a development index date is not earlier than every test index date")
    if len(dev) and dev["index_time"].max() >= period_start(task, s):
        problems.append("a development index date in the test period")
    if len(test) and test["index_time"].min() < period_start(task, s):
        problems.append("a test index date before the test period")
    return problems


def lock_problem(split: pd.DataFrame, task: str, s: dict) -> str | None:
    """Why a split's test and external rows do not match the lock in configs/splits.yaml, or None when they do.
    It reads the identifiers and sets only (step 7c checks it before the test set is opened)."""
    lock = (s.get("locks") or {}).get(task)
    if not lock:
        return f"no lock recorded for {task}; run scripts/make_splits.py --lock first"
    if rows_hash(split) != lock["sha256"]:
        return f"the {task} test rows do not match the lock recorded on {lock['date']}"
    return None


def load_split(path: Path, task: str, *, unlock: bool = False, s: dict | None = None) -> pd.DataFrame:
    """A task's split file. Without `unlock`, development rows only. With it (Phase 7, once), every row, after
    checking the test and external rows against the lock in configs/splits.yaml."""
    s = s or split_settings()
    split = pd.read_parquet(Path(path) / f"{task}_split.parquet")
    if not unlock:
        return split[split["set"] == "development"].reset_index(drop=True)
    problem = lock_problem(split, task, s)
    if problem:
        raise ValueError(problem)
    return split
