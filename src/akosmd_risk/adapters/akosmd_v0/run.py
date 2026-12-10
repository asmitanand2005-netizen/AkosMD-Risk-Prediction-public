"""Step 3g: run the whole AkosMD v0 adapter (design: docs/design/phase3_adapter.md, section 5).

Reads only the raw files and the reference tables in configs/adapter/; never data/raw/_truth/.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from akosmd_risk.adapters.akosmd_v0 import reference
from akosmd_risk.adapters.akosmd_v0.labs import adapt_labs
from akosmd_risk.adapters.akosmd_v0.members import adapt_members
from akosmd_risk.adapters.akosmd_v0.pharmacy import adapt_pharmacy
from akosmd_risk.adapters.akosmd_v0.teleconsults import adapt_teleconsults
from akosmd_risk.adapters.akosmd_v0.vitals import adapt_home, adapt_kiosk
from akosmd_risk.adapters.base import AdapterResult, read_raw
from akosmd_risk.schema import TABLES


def adapt(raw_dir: Path, config_dir: Path = reference.CONFIG_DIR) -> AdapterResult:
    """All six raw files to the five canonical tables, plus the row log and what could not be mapped."""
    s = reference.load_settings(config_dir)
    files = s["files"]
    raw = {key: read_raw(Path(raw_dir) / name) for key, name in files.items()}

    members, m_log, unknown_member_values = adapt_members(raw["members"], s, reference.load_cities(config_dir))
    # Test accounts by the pattern in every file, so one that appears only in an event file is still
    # named a test account (design section 1), not an unknown member.
    pattern = re.compile(s["test_account_pattern"])
    tests = {r for df in raw.values() for r in df["mem_ref"].str.strip().unique() if pattern.match(r)}
    labs, l_log, unknown_tests = adapt_labs(raw["labs"], s, reference.load_test_names(config_dir), members, tests)
    kiosk, k_log = adapt_kiosk(raw["kiosk"], members, tests)
    home, h_log = adapt_home(raw["home_bp"], s, members, tests)
    rx, p_log, unknown_products = adapt_pharmacy(raw["pharmacy"], s, reference.load_drugs(), members, tests)
    dx, t_log, unknown_texts = adapt_teleconsults(raw["teleconsults"], reference.load_dx_rules(config_dir), members, tests)

    # Events of a member whose own row was dropped (sex, dates, missing fields) are named
    # member_dropped, so they are not mistaken for an ID mismatch (unknown_member). A blank reference
    # names no member, so an event with none stays unknown_member.
    dropped = set(raw["members"]["mem_ref"].str.strip()) - set(members["member_id"]) - tests - {""}
    for key, log_ in (("labs", l_log), ("kiosk", k_log), ("home_bp", h_log), ("pharmacy", p_log),
                      ("teleconsults", t_log)):
        ref = raw[key]["mem_ref"].str.strip().to_numpy()
        log_.reason[(log_.reason == "unknown_member") & pd.Series(ref).isin(dropped).to_numpy()] = "member_dropped"
    tables = {"members": members, "lab_results": labs, "vitals": pd.concat([kiosk, home], ignore_index=True),
              "prescriptions": rx, "diagnoses": dx}
    assert set(tables) == set(TABLES)
    log = pd.concat([x.frame() for x in (m_log, l_log, k_log, h_log, p_log, t_log)], ignore_index=True)
    unknown = {**{f"member {k}": v for k, v in unknown_member_values.items()},
               **{f"lab {k}": v for k, v in unknown_tests.items()},
               "product": unknown_products, "diagnosis text": unknown_texts}
    return AdapterResult(tables, log, unknown)


def summary(result: AdapterResult) -> pd.DataFrame:
    """The reconciliation: per raw file, rows in, used and dropped, and drops per reason."""
    log = result.log
    counts = log.groupby("file", sort=False).agg(rows_in=("line", "size"),
                                                 used=("disposition", lambda d: int((d == "used").sum())))
    counts["dropped"] = counts["rows_in"] - counts["used"]
    reasons = log[log["disposition"] == "dropped"].groupby(["file", "reason"]).size().unstack(fill_value=0)
    return counts.join(reasons).fillna(0).astype(int)


def write(result: AdapterResult, out_dir: Path, tables: bool = True) -> None:
    """The row log and the reconciliation summary, and (unless told not to, for example
    because validate() found problems) the canonical tables as parquet."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in (result.tables.items() if tables else []):
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    result.log.to_csv(out_dir / "_row_log.csv", index=False, lineterminator="\n")
    summary(result).to_csv(out_dir / "_summary.csv", lineterminator="\n")
