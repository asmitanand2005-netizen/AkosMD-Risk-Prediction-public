"""The adapter's settings and reference tables, all reviewable files in configs/adapter/."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = ROOT / "configs" / "adapter"


def _csv(name: str, config_dir: Path) -> pd.DataFrame:
    return pd.read_csv(config_dir / name, dtype=str, keep_default_na=False)


def load_settings(config_dir: Path = CONFIG_DIR) -> dict:
    settings = yaml.safe_load((config_dir / "akosmd_v0.yaml").read_text(encoding="utf-8"))
    lists = [{s.lower() for s in settings["order_statuses_used"]},
             {s.lower() for s in settings["order_statuses_not_dispensed"]}, {"cancelled"}]
    if any(a & b for k, a in enumerate(lists) for b in lists[k + 1:]):
        raise ValueError("order status lists overlap: each status must mean exactly one thing")
    return settings


def load_cities(config_dir: Path = CONFIG_DIR) -> dict:
    """Raw city spelling (lower case) to canonical city."""
    t = _csv("city_names.csv", config_dir)
    return dict(zip(t["raw_city"].str.lower(), t["city"]))


def load_test_names(config_dir: Path = CONFIG_DIR) -> dict:
    """Raw lab test name (lower case) to LOINC code."""
    t = _csv("lab_test_names.csv", config_dir)
    return dict(zip(t["raw_name"].str.lower(), t["loinc"]))


def load_drugs():
    """The drug dictionary (configs/drug_dictionary.csv), one row per component molecule."""
    from akosmd_risk.drugs import drug_dictionary
    return drug_dictionary()


def load_dx_rules(config_dir: Path = CONFIG_DIR) -> pd.DataFrame:
    """Diagnosis-text patterns to ICD-10, in the order they are tried (first match wins)."""
    t = _csv("dx_text_icd.csv", config_dir)
    return t.assign(order=t["order"].astype(int)).sort_values("order").reset_index(drop=True)
