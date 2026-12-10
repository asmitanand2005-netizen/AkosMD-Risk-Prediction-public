"""Helpers for the adapter tests (fixtures are in conftest.py)."""
import numpy as np
import pandas as pd

from akosmd_risk.adapters.base import read_raw
from akosmd_risk.schema import TABLES

DTYPES = {"str": "str", "float": "float64", "bool": "bool", "datetime": "datetime64[ns, UTC]"}


def raw_table(rows: list[dict]) -> pd.DataFrame:
    """A hand-made raw table: every field text, with line numbers, as read_raw gives."""
    df = pd.DataFrame(rows).astype(str)
    df.insert(0, "line", np.arange(1, len(df) + 1))
    return df


def key_for(synthetic, name: str) -> pd.DataFrame:
    key = synthetic["export"].key
    return key[key["file"] == name].reset_index(drop=True)


def read(synthetic, name: str) -> pd.DataFrame:
    return read_raw(synthetic["raw_dir"] / name)


def expected_disposition(key: pd.DataFrame) -> pd.Series:
    """What the answer key says the adapter should do with each line: used, or a drop reason."""
    return key["expect"].map(lambda e: e.split(":", 1)[1] if e.startswith("drop:") else "used")


def canonical_with(**tables) -> dict:
    """All five canonical tables, empty (with the right column types) except those given."""
    empty = {name: pd.DataFrame({c.name: pd.Series([], dtype=DTYPES[c.dtype]) for c in spec.columns})
             for name, spec in TABLES.items()}
    return {**empty, **tables}
