"""Step 8c: the records and reports a model card is built from, read by code and checked by fingerprint (design
section 8, K9).

A card copies its test-side numbers from the reports steps 7c, 7d and 8b wrote, rather than recomputing them: the
test set was opened once (step 7c) and its predictions stayed on the machine that opened it. So every source is
checked before a card is written:
- the frozen record (step 7b) is the one the validation plan was signed with;
- the step 7c report is the one written when the test set was opened (its fingerprint is in the unlock record);
- the model and evaluation settings are the frozen ones, and the split settings those the test set was opened under;
- the frozen lock file kept in `configs/frozen_lock_7b.txt` is the one the freeze recorded, and every one of its
  pins is unchanged in today's lock file (step 8c only added packages, for the plots).
The other sources (the step 7a, 7d and 8b reports, the label, feature and explanation settings, the committed main
models) have no earlier fingerprint; the card lists every source's, and a test fails when a committed card no
longer matches them.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
FROZEN = "configs/frozen_7b.yaml"
SIGNOFF = "configs/validation_signoff.yaml"
UNLOCK = "configs/unlock_7c.yaml"
FROZEN_LOCK = "configs/frozen_lock_7b.txt"
LOCK = "requirements-lock.txt"
REPORT_7A = "docs/study/evaluation_dev_7a.md"
REPORT_7C = "docs/study/test_report_7c.md"
REPORT_7D = "docs/study/test_check_7d.md"
REPORT_8B = "docs/study/explanations_8b.md"
MODELS_YAML = "configs/models.yaml"
EVALUATION_YAML = "configs/evaluation.yaml"
SPLITS_YAML = "configs/splits.yaml"
SOURCES = (FROZEN, SIGNOFF, UNLOCK, "configs/frozen_rebuild_8.yaml", MODELS_YAML, EVALUATION_YAML, SPLITS_YAML,
           "configs/labels.yaml", "configs/features.yaml", "configs/explanations.yaml", "configs/model_cards.yaml",
           "data/models/diabetes_logistic_regression.joblib", "data/models/hypertension_logistic_regression.joblib",
           REPORT_7A, REPORT_7C, REPORT_7D, REPORT_8B)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _yaml(root: Path, name: str) -> dict:
    return yaml.safe_load((root / name).read_text(encoding="utf-8"))


def _pins(text: str) -> dict[str, str]:
    return dict(line.split("==", 1) for line in text.splitlines() if "==" in line and not line.startswith("#"))


def source_problems(root: Path = ROOT) -> list[str]:
    """Every reason the sources cannot be trusted; an empty list means they can."""
    problems = []
    frozen_sha = file_sha256(root / FROZEN)
    if frozen_sha != _yaml(root, SIGNOFF)["sha256"]["frozen_record"]:
        problems.append("the frozen record is not the one the validation plan was signed with")
    unlock = _yaml(root, UNLOCK)
    if unlock["frozen_record_sha256"] != frozen_sha:
        problems.append("the frozen record is not the one the test set was opened under")
    if file_sha256(root / REPORT_7C) != unlock["report_sha256"]:
        problems.append("the step 7c report is not the one written when the test set was opened")
    frozen = _yaml(root, FROZEN)
    for key, name in (("models_yaml", MODELS_YAML), ("evaluation_yaml", EVALUATION_YAML)):
        if file_sha256(root / name) != frozen["sha256"][key]:
            problems.append(f"{name} changed after the freeze")
    if file_sha256(root / SPLITS_YAML) != unlock["splits_yaml_sha256"]:
        problems.append(f"{SPLITS_YAML} is not the one the test set was opened under")
    if file_sha256(root / FROZEN_LOCK) != frozen["sha256"]["requirements_lock"]:
        problems.append("configs/frozen_lock_7b.txt is not the lock file the freeze recorded")
    else:
        now = _pins((root / LOCK).read_text(encoding="utf-8"))
        changed = [f"{k}=={v}" for k, v in _pins((root / FROZEN_LOCK).read_text(encoding="utf-8")).items()
                   if now.get(k) != v]
        if changed:
            problems.append(f"pins of the frozen lock file changed: {changed}")
    return problems


def fingerprints(root: Path = ROOT) -> list[tuple[str, str]]:
    """(file, sha256) of every source of a card."""
    return [(name, file_sha256(root / name)) for name in SOURCES]


# ------------------------------------------------------------------ reading the reports' markdown

def section(text: str, title: str) -> str:
    """The text under the heading `title` (any level), up to the next heading of the same or a higher level.
    Raises unless exactly one heading has that title."""
    lines = text.splitlines()
    found = [i for i, line in enumerate(lines) if re.fullmatch(r"#+ " + re.escape(title), line)]
    if len(found) != 1:
        raise ValueError(f"expected one heading {title!r}, found {len(found)}")
    start = found[0]
    level = len(lines[start]) - len(lines[start].lstrip("#"))
    end = next((i for i in range(start + 1, len(lines))
                if re.match(r"#{1,%d} " % level, lines[i])), len(lines))
    return "\n".join(lines[start + 1:end])


def before(text: str, marker: str) -> str:
    """The text before `marker`, which must occur exactly once."""
    if text.count(marker) != 1:
        raise ValueError(f"expected {marker!r} once, found it {text.count(marker)} times")
    return text.split(marker)[0]


def tables(text: str) -> list[pd.DataFrame]:
    """Every markdown table in the text, in order, as text cells (the header row gives the column names)."""
    out, block = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            block.append(line)
            continue
        if block:
            cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block]
            if len(cells) < 2 or not set("".join(cells[1])) <= set("-: "):
                raise ValueError(f"not a markdown table: {block[0]}")
            out.append(pd.DataFrame(cells[2:], columns=cells[0]))
            block = []
    return out


def first_table(text: str) -> pd.DataFrame:
    found = tables(text)
    if not found:
        raise ValueError("no table found")
    return found[0]


def paragraph(text: str, starts_with: str) -> str:
    """The one line of the text that starts with `starts_with`."""
    found = [line for line in text.splitlines() if line.startswith(starts_with)]
    if len(found) != 1:
        raise ValueError(f"expected one line starting {starts_with!r}, found {len(found)}")
    return found[0]


def as_markdown(df: pd.DataFrame) -> str:
    """A table of text cells back as markdown, unchanged."""
    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(r) + " |" for r in df.astype(str).itertuples(index=False)]
    return "\n".join(rows)
