"""Step 5e: medication features (design sections 4 and 5; F6, F9, F12).

Every feature reads dispensings: pharmacy order lines (`rx_source` = pharmacy_order), timed by delivery
(event and available time = delivery, labels design 2), visible at the as-of time. A combination brand is one
line with one row per component molecule; a line counts once, however many components match.

Drugs are selected by drug CLASS, looked up from the ATC code by `drugs.classify` (configs/atc_classes.csv),
never by raw ATC prefix: a prefix would undo the class fixes (N05A also matches lithium, M01A glucosamine;
DECISIONS.md, 13 Oct 2026). The one exception is D7's signed-off list of BP treatment prefixes
(`hypertension_treatment_atc` in configs/labels.yaml), read from there as the labels read it.

For diabetes, every A10 drug and every diabetes supply (strips) is removed before any feature is computed
(guide 8.6; design section 4), so no diabetes feature can see them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from akosmd_risk.drugs import classify
from akosmd_risk.features import asof
from akosmd_risk.features.catalogue import calculator
from akosmd_risk.labels.lists import atc_in, settings

DAY = pd.Timedelta(days=1)
BLOCK_DAYS = 30          # rx_bp_blocks_dispensed_180 counts 30-day blocks before T (F9)


def _per_pair(pairs, values: pd.Series) -> pd.Series:
    return values.reindex(range(len(pairs))).set_axis(pairs.index)


def _as_of(pairs, rows: pd.DataFrame) -> pd.Series:
    """Each row's as-of time (rows carry their pair's position in `q`)."""
    return pd.Series(pairs["as_of"].array.take(rows["q"].to_numpy()), index=rows.index)


def _flag(pairs, rows: pd.DataFrame) -> pd.Series:
    """1 when the pair has any row, else 0."""
    return (asof.count(pairs, rows) > 0).astype(int)


def _lines(pairs, rows: pd.DataFrame) -> pd.Series:
    """Dispensings (distinct order lines) per pair; 0 when none."""
    return asof.count(pairs, rows.drop_duplicates(["q", "rx_line_id"]))


def _rx(tables, pairs, entry, window_days) -> pd.DataFrame:
    """Dispensing rows visible at the as-of time in the window, each with its drug class. For a diabetes
    feature, A10 drugs and diabetes supplies are removed first (guide 8.6). The ban is keyed on the entry, not on
    the task being built: an entry listing both tasks loses A10 rows for hypertension too. That is harmless only
    while no both-task feature can see A10 drugs; pass the task in before adding one that can."""
    rx = tables["prescriptions"]
    rx = rx[rx["rx_source"] == "pharmacy_order"]
    if "diabetes" in entry["tasks"]:
        drugs = settings()["drugs"]
        banned = (atc_in(rx["atc"], drugs["diabetes_exclude_atc"])
                  | rx["product_type"].isin(drugs["diabetes_exclude_product_types"]).to_numpy())
        rx = rx[~banned]
    rows = asof.visible_rows(pairs, rx, window_days)
    return rows.assign(drug_class=rows["atc"].map(classify))


def _bp(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows of D7's BP treatment list (C02, C03, C07, C08, C09; multi-use classes included)."""
    return rows[atc_in(rows["atc"], settings()["drugs"]["hypertension_treatment_atc"])]


def _of_classes(rows: pd.DataFrame, classes) -> pd.DataFrame:
    classes = [classes] if isinstance(classes, str) else list(classes)
    return rows[rows["drug_class"].isin(classes)]


# ------------------------------------------------------------------ both tasks or diabetes

@calculator("rx_statin")
def rx_statin(tables, pairs, entry):
    """1 when a statin was dispensed in the window, else 0."""
    return _flag(pairs, _of_classes(_rx(tables, pairs, entry, entry["window_days"]), entry["concept"]))


@calculator("rx_bp_treated")
def rx_bp_treated(tables, pairs, entry):
    """1 when a dispensing in the window has a component on D7's BP list, else 0."""
    return _flag(pairs, _bp(_rx(tables, pairs, entry, entry["window_days"])))


@calculator("rx_glucose_raising_n")
def rx_glucose_raising_n(tables, pairs, entry):
    """Dispensings with a component of the glucose-raising classes (F12, the catalogue's concept)."""
    return _lines(pairs, _of_classes(_rx(tables, pairs, entry, entry["window_days"]), entry["concept"]))


@calculator("rx_classes_n")
def rx_classes_n(tables, pairs, entry):
    """Distinct drug classes dispensed in the window. A10 and strips are already removed for diabetes; rows
    with no class (products with no ATC code) do not count."""
    rows = _rx(tables, pairs, entry, entry["window_days"]).dropna(subset=["drug_class"])
    return _per_pair(pairs, rows.groupby("q")["drug_class"].nunique()).fillna(0).astype(int)


# ------------------------------------------------------------------ hypertension

@calculator("rx_bp_classes_180")
def rx_bp_classes_180(tables, pairs, entry):
    """Distinct drug classes among the D7-list dispensings in the window."""
    rows = _bp(_rx(tables, pairs, entry, entry["window_days"])).dropna(subset=["drug_class"])
    return _per_pair(pairs, rows.groupby("q")["drug_class"].nunique()).fillna(0).astype(int)


@calculator("rx_bp_days_since_last")
def rx_bp_days_since_last(tables, pairs, entry):
    """Days from the last D7-list dispensing (its delivery) to the as-of time; missing when there is none."""
    return asof.days_since(pairs, _bp(_rx(tables, pairs, entry, None)))


@calculator("rx_bp_blocks_dispensed_180")
def rx_bp_blocks_dispensed_180(tables, pairs, entry):
    """How many of the six 30-day blocks before the as-of time hold a D7-list dispensing (F9). Block k holds
    deliveries from (k + 1) x 30 days before T up to, not including, k x 30 days before T; a delivery exactly
    180 days before T, the window's closed start, belongs to the last block."""
    rows = _bp(_rx(tables, pairs, entry, entry["window_days"]))
    days = (_as_of(pairs, rows) - rows["event_time"]) / DAY
    n_blocks = entry["window_days"] // BLOCK_DAYS
    block = np.minimum(np.floor(days.to_numpy(dtype=float) / BLOCK_DAYS), n_blocks - 1)
    blocks = pd.DataFrame({"q": rows["q"], "block": block}).drop_duplicates()
    return asof.count(pairs, blocks)


def _earlier_period(tables, pairs, entry):
    """D7-list dispensings delivered in the 181 to 360 days before the as-of time: event_time at or after
    T minus 360 days and before T minus 180 days."""
    rows = _bp(_rx(tables, pairs, entry, entry["window_days"]))
    start = _as_of(pairs, rows) - entry["thresholds"]["recent_days"] * DAY
    return rows[rows["event_time"] < start], rows[rows["event_time"] >= start]


@calculator("rx_bp_new_start_180")
def rx_bp_new_start_180(tables, pairs, entry):
    """1 when no D7-list dispensing was delivered in the 181 to 360 days before T, else 0 (F6: treatment just
    started)."""
    earlier, _ = _earlier_period(tables, pairs, entry)
    return 1 - _flag(pairs, earlier)


@calculator("rx_bp_class_added_180")
def rx_bp_class_added_180(tables, pairs, entry):
    """1 when a BP class dispensed in the last 180 days was not dispensed in the 181 to 360 days before, else
    0; missing when there was no D7-list dispensing in those earlier days (F6: treatment just intensified).
    Every ATC code has a class (validate() refuses one without), so "no earlier class" means "no earlier
    dispensing".
    Only dispensings at or before T are read (guide 8.6 bans escalation after T)."""
    earlier, recent = _earlier_period(tables, pairs, entry)
    before = earlier.dropna(subset=["drug_class"]).groupby("q")["drug_class"].agg(set)
    now = recent.dropna(subset=["drug_class"]).groupby("q")["drug_class"].agg(set)
    added = pd.Series({q: int(bool(now.get(q, set()) - classes)) for q, classes in before.items()}, dtype=float)
    return _per_pair(pairs, added)


@calculator("rx_nsaid_n")
def rx_nsaid_n(tables, pairs, entry):
    """Dispensings with an NSAID component in the window (guide 8.5: NSAIDs raise BP)."""
    return _lines(pairs, _of_classes(_rx(tables, pairs, entry, entry["window_days"]), entry["concept"]))


@calculator("rx_glucose_lowering")
def rx_glucose_lowering(tables, pairs, entry):
    """1 when a glucose-lowering drug (any A10 class) was dispensed in the window, else 0. Allowed for
    hypertension only (guide 8.6 bans A10 for diabetes)."""
    return _flag(pairs, _of_classes(_rx(tables, pairs, entry, entry["window_days"]), entry["concept"]))
