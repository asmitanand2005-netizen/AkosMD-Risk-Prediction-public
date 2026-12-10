"""Step 6b: the development rows every Phase 6 model is fitted and scored on (design section 2).

`development_rows` is the one way Phase 6 code gets rows: the split loader's development rows (never the test set),
joined to the cohort's label and the feature file. Only the allow-listed cohort columns are read (member, index time,
label; Phase 4 `banned.py`). Every development row must have a label and features.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from akosmd_risk.labels.banned import BANNED_FEATURE_COLUMNS, IDENTIFIERS, TARGET
from akosmd_risk.splits import load_split

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "models.yaml"


def model_settings(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def development_rows(task: str, splits: Path, cohorts: Path, features: Path) -> pd.DataFrame:
    """The task's development index dates with their label and every feature, in the split file's order."""
    dev = load_split(splits, task)[list(IDENTIFIERS)]
    label = pd.read_parquet(Path(cohorts) / f"{task}_cohort.parquet", columns=[*IDENTIFIERS, TARGET])
    feats = pd.read_parquet(Path(features) / f"{task}_features.parquet")
    leaked = sorted(BANNED_FEATURE_COLUMNS & set(feats.columns))
    if leaked:
        raise ValueError(f"the feature file has label-table columns {leaked}")
    out = dev.merge(label, on=list(IDENTIFIERS), how="left", validate="one_to_one")
    out = out.merge(feats, on=list(IDENTIFIERS), how="left", validate="one_to_one")
    if out[TARGET].isna().any():
        raise ValueError(f"{int(out[TARGET].isna().sum())} development rows have no label")
    feature_cols = [c for c in feats.columns if c not in IDENTIFIERS]
    if out[feature_cols].isna().all(axis=1).any():
        raise ValueError("a development row has no feature row")
    return out
