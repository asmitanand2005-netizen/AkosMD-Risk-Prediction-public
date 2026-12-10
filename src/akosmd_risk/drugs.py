"""Drug classification from ATC codes.

Canonical prescriptions store only the component-level ATC code. The drug
class (pharmacology, e.g. "beta_blocker") is looked up here from
configs/atc_classes.csv, so there is one source of truth and no stored label
that could drift from the code.

Classes describe what a drug IS, not what it is used FOR. Whether a class
counts as "antihypertensive" or "raises glucose" for a given task is decided
in that task's config (Phases 4 and 5), because many drugs have several uses
(beta-blockers for migraine, SGLT2 inhibitors for heart failure).

Combination ATC codes (A10BD, C09DB, ...) are deliberately absent from the
map: combinations must be split into one row per component molecule, so an
unsplit combination shows up as "unclassified".
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ATC_CLASSES_PATH = ROOT / "configs" / "atc_classes.csv"
DRUG_DICTIONARY_PATH = ROOT / "configs" / "drug_dictionary.csv"


@lru_cache(maxsize=1)
def atc_classes() -> dict[str, str]:
    """ATC prefix -> drug class."""
    table = pd.read_csv(ATC_CLASSES_PATH, dtype=str)
    return dict(zip(table["atc_prefix"], table["drug_class"]))


def classify(atc: str | None) -> str | None:
    """Drug class for an ATC code, using the longest matching prefix.

    Longest match matters: C09DX04 (sacubitril/valsartan) must not fall into a
    shorter, more general prefix. Returns None if nothing matches.
    """
    if not isinstance(atc, str):
        return None
    matches = [prefix for prefix in atc_classes() if atc.startswith(prefix)]
    if not matches:
        return None
    return atc_classes()[max(matches, key=len)]


def drug_dictionary() -> pd.DataFrame:
    """Brand dictionary, one row per component molecule."""
    return pd.read_csv(DRUG_DICTIONARY_PATH, dtype={"brand_key": str, "brand": str, "product_type": str,
                                                    "molecule": str, "atc": str, "strength_mg": float})
