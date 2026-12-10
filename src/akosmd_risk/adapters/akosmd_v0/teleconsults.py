"""Step 3f: teleconsults.csv to the canonical diagnoses table (design section 3, teleconsults).

Rules run in the design's order (member checks, required text, duplicates, times, membership)
and the first rule that drops a row names the reason. Missing or unreadable ICD codes are
inferred from the text; a rule with a blank code means "do not code this text".
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from akosmd_risk.adapters.base import RowLog, local_to_utc, outside_membership, sort_key
from akosmd_risk.schema import ICD10_PATTERN

TIME_FORMAT = "%Y-%m-%d %H:%M"
NO_DOT = re.compile(r"^([A-Z]\d{2})([0-9A-Z]{1,4})$")        # "E119" -> "E11.9"


def infer_icd(text: str, rules: pd.DataFrame) -> str | None:
    """The code of the first rule (in order) whose pattern appears in the text, ignoring case.
    None if no rule matches, or if the first match is a "do not code" rule (blank code):
    negation, doubt, family history and look-alike conditions are left for a person to read."""
    lower = text.lower()
    for pattern, code in zip(rules["pattern"], rules["icd10"]):
        if re.search(pattern, lower):
            return code or None
    return None


def repair_icd(code: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Format repairs only ("E119", "E11 9", "E11." become "E11.9", "E11.9", "E11").
    Returns the repaired codes and whether each is now a readable ICD-10 code."""
    fixed = code.str.replace(r"\s+", "", regex=True).str.rstrip(".").str.replace(NO_DOT, r"\1.\2", regex=True)
    return fixed, fixed.str.fullmatch(ICD10_PATTERN).fillna(False)


def adapt_teleconsults(raw: pd.DataFrame, rules: pd.DataFrame, members: pd.DataFrame,
                       test_accounts: set) -> tuple[pd.DataFrame, RowLog, dict]:
    """Returns the canonical diagnoses table, the row log, and texts no rule could code, with counts."""
    raw = raw.reset_index(drop=True)
    log = RowLog("teleconsults.csv", raw["line"])
    ref = raw["mem_ref"].str.strip()
    text = raw["provisional_dx"].str.strip()
    log.drop(ref.isin(test_accounts), "test_account")
    log.drop(~ref.isin(set(members["member_id"])), "unknown_member")
    log.drop(text == "", "missing_required")
    consult = local_to_utc(raw["consult_at"].str.strip(), TIME_FORMAT)
    closed = local_to_utc(raw["note_closed_at"].str.strip(), TIME_FORMAT)
    # The same diagnosis for the same member at the same consult time is one row; the note
    # closed first is kept (the canonical key is member, text, consult time), among notes that
    # closed after their consult, so a good copy is never lost to an impossible copy of itself.
    same = pd.DataFrame({"ref": ref, "text": text, "at": raw["consult_at"].str.strip()})
    order = np.lexsort((raw["line"].to_numpy(), sort_key(closed), (closed < consult).to_numpy()))
    later = np.zeros(len(raw), dtype=bool)
    later[order] = same.iloc[order].duplicated(keep="first").to_numpy()
    log.drop(later, "duplicate")
    log.drop(consult.isna() | closed.isna(), "unparseable_time")
    log.drop((closed < consult).to_numpy(), "time_order")                 # a note cannot close before the consult
    outside_membership(log, ref, consult, members)

    # A code still unreadable after format repair ("E11.9, I10") is treated as missing and
    # inferred from the text. A code the doctor entered is never replaced.
    icd = raw["icd_code"].str.strip().str.upper()
    fixed, readable = repair_icd(icd)
    log.note(((fixed != icd) & readable & log.kept).to_numpy(), "icd_format")
    log.note(((icd != "") & ~readable & log.kept).to_numpy(), "icd_unreadable")
    fixed = fixed.where(readable, "")
    missing = (fixed == "").to_numpy()
    inferred = np.array([infer_icd(t, rules) if m else None for t, m in zip(text, missing)], dtype=object)
    has_inferred = np.array([x is not None for x in inferred], dtype=bool)   # bool even for an empty file
    log.note(missing & has_inferred & log.kept, "inferred_icd")
    unknown = text[missing & ~has_inferred & log.kept].value_counts().to_dict()
    code = np.where(missing, inferred, fixed.to_numpy(dtype=object))

    keep = log.kept
    out = pd.DataFrame({
        "member_id": ref, "icd10": code, "dx_text": text, "icd_inferred": missing & has_inferred,
        "event_time": consult, "available_time": closed,
    })[keep].reset_index(drop=True)
    for col in ("member_id", "icd10", "dx_text"):
        out[col] = out[col].astype("str")
    out["icd_inferred"] = out["icd_inferred"].astype(bool)
    return out, log, unknown
