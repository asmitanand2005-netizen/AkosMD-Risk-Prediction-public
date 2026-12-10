"""Render the generated parts of docs/data_dictionary.md from schema.py.

The data dictionary mixes hand-written explanation with tables of columns,
units and limits. The tables are produced here, from the schema itself, so
the document can never drift from the code. Generated blocks sit between
marker comments; everything outside the markers is left untouched.

Regenerate with:  python scripts/make_data_dictionary.py
A test fails if the document is out of date.
"""
from __future__ import annotations

import re

import pandas as pd

from akosmd_risk import drugs
from akosmd_risk.schema import (
    CHECKS, DEVICE_MEASURES, LAB_TESTS, TABLES, VITAL_MEASURES, Column, Measure, Table,
)

BEGIN = "<!-- BEGIN GENERATED: {} -->"
END = "<!-- END GENERATED: {} -->"

TYPE_NAMES = {"str": "text", "float": "number", "bool": "true/false", "datetime": "datetime (UTC)"}


def sections() -> dict[str, str]:
    """Name of each generated block -> its markdown."""
    out = {name: _table(spec) for name, spec in TABLES.items()}
    out["lab_tests"] = _measures(LAB_TESTS, "LOINC")
    out["vital_measures"] = _measures(VITAL_MEASURES, "measure")
    out["devices"] = _devices()
    out["drug_classes"] = _drug_classes()
    out["checks"] = _checks()
    return out


def update(text: str) -> str:
    """Return `text` with every generated block replaced by fresh content."""
    for name, body in sections().items():
        begin, end = BEGIN.format(name), END.format(name)
        pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
        if not pattern.search(text):
            raise ValueError(f"data dictionary is missing the generated block '{name}'")
        text = pattern.sub(lambda _: f"{begin}\n{body}\n{end}", text)
    return text


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _rule(col: Column) -> str:
    if col.allowed:
        return "one of " + ", ".join(f"`{v}`" for v in sorted(col.allowed))
    if col.pattern:
        return f"format `{col.pattern}`"
    if col.positive:
        return "greater than 0"
    return ""


def _table(spec: Table) -> str:
    key = ", ".join(f"`{k}`" for k in spec.key) if spec.key else "none"
    lines = [
        spec.description,
        "",
        f"Key (must be unique): {key}",
        "",
        "| Column | Type | Required | Rule | Meaning |",
        "|---|---|---|---|---|",
    ]
    for col in spec.columns:
        lines.append(
            f"| `{col.name}` | {TYPE_NAMES[col.dtype]} | {'yes' if col.required else 'no'} "
            f"| {_cell(_rule(col))} | {_cell(col.description)} |"
        )
    return "\n".join(lines)


def _measures(measures: dict[str, Measure], code_name: str) -> str:
    lines = [
        f"| {code_name} | Name | Standard unit | Lowest allowed | Highest allowed | Limits from |",
        "|---|---|---|---|---|---|",
    ]
    for code, m in measures.items():
        lines.append(f"| `{code}` | {m.label} | `{m.unit}` | {m.low:g} | {m.high:g} | {m.limits_source} |")
    return "\n".join(lines)


def _devices() -> str:
    lines = ["| device_type | Measures it can report |", "|---|---|"]
    for device, measures in DEVICE_MEASURES.items():
        ordered = [m for m in VITAL_MEASURES if m in measures]
        lines.append(f"| `{device}` | " + ", ".join(f"`{m}`" for m in ordered) + " |")
    return "\n".join(lines)


def _drug_classes() -> str:
    table = pd.read_csv(drugs.ATC_CLASSES_PATH, dtype=str)
    lines = ["| ATC prefix | drug_class | Covers |", "|---|---|---|"]
    for row in table.itertuples(index=False):
        lines.append(f"| `{row.atc_prefix}` | `{row.drug_class}` | {_cell(row.description)} |")
    return "\n".join(lines)


def _checks() -> str:
    lines = ["| Check | What it catches |", "|---|---|"]
    for code, meaning in CHECKS.items():
        lines.append(f"| `{code}` | {_cell(meaning)} |")
    return "\n".join(lines)
