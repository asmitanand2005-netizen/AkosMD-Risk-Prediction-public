"""The feature catalogue (configs/features.yaml; design section 8, guide 13.2) and the entry point that
computes it.

Each feature is defined once in the catalogue: name, tasks, family, source, concept, aggregation, window,
minimum points and span, unit, clinical rationale, leakage notes and who reviewed it. Each feature's
calculation is a function registered under its name by its family module (steps 5c to 5f); the engine
refuses a catalogue entry without a function, and a function in neither configs/features.yaml nor the
catalogue passed in. A catalogue passed in (a test's, or a Phase 7 variant that leaves features out) may be
a subset; the check still runs against configs/. `build_features` imports the family modules, so
registration never depends on import order.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from akosmd_risk.features.asof import pairs_from, with_missing_indicators

ROOT = Path(__file__).resolve().parents[3]
CATALOGUE = ROOT / "configs" / "features.yaml"
TASKS = {"diabetes", "hypertension"}
REQUIRED = ("name", "tasks", "family", "source", "aggregation", "unit", "clinical_rationale", "leakage_notes",
            "reviewed_by")
OPTIONAL = ("concept", "window_days", "min_points", "min_span_days", "never_missing", "thresholds")

# name -> function(tables, pairs, entry) -> Series, one value per pair (filled by the family modules).
# A calculator sees only the pairs' member_id and as_of time, and the members table without left_at.
CALCULATORS: dict[str, Callable] = {}


def calculator(name: str):
    """Register the function that computes catalogue feature `name`."""
    def register(fn):
        if name in CALCULATORS:
            raise ValueError(f"{name} is registered twice")
        CALCULATORS[name] = fn
        return fn
    return register


def register_families() -> None:
    """Import every feature family module; importing one registers its calculators."""
    import akosmd_risk.features.history  # noqa: F401
    import akosmd_risk.features.labs  # noqa: F401
    import akosmd_risk.features.meds  # noqa: F401
    import akosmd_risk.features.vitals  # noqa: F401


def load_catalogue(path: Path = CATALOGUE) -> dict:
    """The catalogue, checked: every entry has the required fields and no others, tasks are known, names are
    unique, and windows, points and spans are non-negative numbers."""
    text = Path(path).read_text(encoding="utf-8")
    cat = yaml.safe_load(text)
    if "catalogue_version" not in cat:
        raise ValueError("the catalogue needs a catalogue_version")
    entries = cat.get("features") or []
    names = [e.get("name") for e in entries]
    if len(names) != len(set(names)):
        raise ValueError("feature names must be unique")
    for e in entries:
        missing = [f for f in REQUIRED if f not in e]
        extra = [f for f in e if f not in REQUIRED + OPTIONAL]
        if missing or extra:
            raise ValueError(f"{e.get('name')}: missing {missing}, unknown {extra}")
        if not set(e["tasks"]) <= TASKS:
            raise ValueError(f"{e['name']}: unknown task in {e['tasks']}")
        for f in ("window_days", "min_points", "min_span_days"):
            if f in e and not (isinstance(e[f], (int, float)) and e[f] >= 0):
                raise ValueError(f"{e['name']}: {f} must be a non-negative number")
    cat["features"] = entries
    cat["hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]      # logged with every run (guide 14.11)
    return cat


def build_features(tables: dict[str, pd.DataFrame], cohort: pd.DataFrame, task: str, gap_days: int = 0,
                   catalogue: dict | None = None) -> pd.DataFrame:
    """All catalogue features of `task` for each (member_id, index_time) of `cohort`, as of index_time minus
    the gap. Only the two identifiers are read from the cohort (F1); the label is joined later by whoever
    trains a model. Returns the identifiers, then every feature with its `_missing` indicator."""
    register_families()
    configured = load_catalogue()
    cat = configured if catalogue is None else catalogue
    entries = [e for e in cat["features"] if task in e["tasks"]]
    unknown = [e["name"] for e in entries if e["name"] not in CALCULATORS]
    if unknown:
        raise ValueError(f"catalogue features without a calculator: {unknown}")
    named = {e["name"] for e in configured["features"]} | {e["name"] for e in cat["features"]}
    orphans = set(CALCULATORS) - named                        # checked whichever catalogue is passed
    if orphans:
        raise ValueError(f"calculators without a catalogue entry: {sorted(orphans)}")
    pairs = pairs_from(cohort, gap_days)
    seen = pairs[["member_id", "as_of"]]                      # with a gap, index_time is after the as-of time
    safe = {**tables, "members": tables["members"].drop(columns=["left_at"])}   # leaving is future information
    values = {}
    for e in entries:
        v = CALCULATORS[e["name"]](safe, seen, e)
        if not v.index.equals(pairs.index):
            raise ValueError(f"{e['name']}: the calculator must return one value per pair, in the pairs' order")
        if e.get("never_missing") and v.isna().any():
            raise ValueError(f"{e['name']} is marked never_missing but has missing values")
        values[e["name"]] = v
    never = tuple(e["name"] for e in entries if e.get("never_missing"))
    out = pd.concat([pairs[["member_id", "index_time"]], with_missing_indicators(pd.DataFrame(values, index=pairs.index), never)],
                    axis=1)
    out.attrs["catalogue_version"], out.attrs["catalogue_hash"] = cat.get("catalogue_version"), cat["hash"]
    return out


def completeness(features: pd.DataFrame) -> pd.DataFrame:
    """Per feature: the share missing and the minimum, median and maximum (design section 8; guide 11.5).
    Reads no labels (design rule 10)."""
    names = [c for c in features.columns if c not in ("member_id", "index_time") and not c.endswith("_missing")]
    rows = [{"feature": n, "share_missing": features[n].isna().mean(), "min": features[n].min(),
             "median": features[n].median(), "max": features[n].max()} for n in names]
    return pd.DataFrame(rows, columns=["feature", "share_missing", "min", "median", "max"])
