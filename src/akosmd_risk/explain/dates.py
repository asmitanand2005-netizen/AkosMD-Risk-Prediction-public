"""Step 8c: the measurement date beside each main value in a reason text (design section 5, K5; guide 17.4:
"HbA1c 6.2% (12 Aug 2026)", written here as "latest HbA1c 6.2% on 12 Aug 2026"; moved from step 8b to 8c by
the user's decision of 3 Nov 2026).

A dated part shows the event_time (when it happened in the body) of the very row its feature read, as an Indian
calendar day. The row is chosen the way the feature's calculator chooses it: the as-of engine's visible rows
(available_time at or before T) in the catalogue window, the latest by event_time, ties by available_time. Each
date is checked against its feature, so a date can never belong to a different reading than the value it sits
beside: where the feature is the row's own value (HbA1c, fasting glucose, cholesterol, the kiosk BP, the pulse) the
two must be equal; eGFR and BMI are computed from the row (with sex, or the heights), so there a value must have a
date (a date without a value is allowed: eGFR is missing when sex is not recorded, BMI without a height).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from akosmd_risk.features import asof
from akosmd_risk.features.catalogue import load_catalogue
from akosmd_risk.labels.lists import settings as label_settings

# dated feature -> (which rows it reads, the row column equal to the feature, or None when computed from the row)
DATED = {
    "lab_hba1c_last": ("lab", "value"),
    "lab_fpg_last": ("lab", "value"),
    "lab_chol_last": ("lab", "value"),
    "lab_egfr_last": ("lab", None),             # creatinine, turned into eGFR with age and sex
    "kiosk_sbp_last": ("kiosk_bp", "sbp"),      # the diastolic of the same reading is joined after it ("128/82")
    "kiosk_pulse_last": ("kiosk", "value"),
    "kiosk_bmi_last": ("kiosk_weight", None),   # the last weight over the median height
}


def load_tables(chunks: list[Path], members: list[str]) -> dict:
    """The canonical tables the dated features read (members without left_at, lab results, vitals), for these
    members only, from each chunk's canonical folder."""
    ids = sorted(set(members))
    out = {}
    for table in ("members", "lab_results", "vitals"):
        parts = [pq.read_table(Path(c) / "canonical" / f"{table}.parquet", filters=[("member_id", "in", ids)]).to_pandas()
                 for c in chunks]
        out[table] = pd.concat(parts, ignore_index=True)
    out["members"] = out["members"].drop(columns=["left_at"])      # leaving is future information
    return out


def _rows(kind: str, tables: dict, pairs: pd.DataFrame, entry: dict) -> pd.DataFrame:
    """The rows the feature's calculator reads, visible at each pair's as-of time."""
    window = entry["window_days"]
    if kind == "lab":
        return asof.lab_samples(pairs, tables["lab_results"], entry["concept"], window)
    if kind == "kiosk_bp":
        return asof.visible_rows(pairs, asof.kiosk_readings(tables["vitals"]), window)
    measure = "weight_kg" if kind == "kiosk_weight" else entry["concept"]
    return asof.visible_rows(pairs, asof.kiosk_measure(tables["vitals"], measure), window)


def measured_on(tables: dict, cases: pd.DataFrame, features: list[str], catalogue: dict | None = None) -> pd.DataFrame:
    """For each case (member_id, index_time and the feature values the model read), the event_time of the row
    behind each dated feature in `features` (NaT when it read none). Indexed like `cases`. Raises when a date and
    its feature disagree."""
    entries = {e["name"]: e for e in (catalogue or load_catalogue())["features"]}
    pairs = asof.pairs_from(cases[["member_id", "index_time"]])
    out = {}
    for name in [f for f in features if f in DATED]:
        kind, column = DATED[name]
        rows = _rows(kind, tables, pairs, entries[name])
        when = asof.last(pairs, rows, "event_time")
        value = pd.Series(cases[name].to_numpy(dtype=float))
        dated = when.notna().to_numpy()
        if column is None:
            bad = value.notna().to_numpy() & ~dated
        else:
            seen = asof.last(pairs, rows, column).to_numpy(dtype=float)
            bad = (value.notna().to_numpy() != dated) | (dated & ~np.isclose(seen, value.to_numpy(), equal_nan=True))
        if bad.any():
            raise ValueError(f"{name}: the dated row disagrees with the feature for {int(bad.sum())} cases")
        out[name] = when.to_numpy()
    return pd.DataFrame(out, index=cases.index)


def day_text(when) -> str | None:
    """A time as its Indian calendar day ("12 Aug 2026"); None when missing."""
    if when is None or pd.isna(when):
        return None
    d = pd.Timestamp(when).tz_convert(label_settings()["timezone"])
    return f"{d.day} {d:%b %Y}"
