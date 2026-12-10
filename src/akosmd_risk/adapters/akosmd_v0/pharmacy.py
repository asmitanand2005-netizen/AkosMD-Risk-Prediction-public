"""Step 3e: pharmacy_orders.csv to the canonical prescriptions table (design section 3, pharmacy).

Rules run in the design's order (member checks, duplicates, required fields, order status,
times, membership) and the first rule that drops a row names the reason. Orders are timed at
delivery. Unknown products are kept, unmapped, and reported.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from akosmd_risk.adapters.base import RowLog, local_to_utc, outside_membership

TIME_FORMAT = "%Y/%m/%d %H:%M:%S"
# Pack words e-pharmacies add to a product name; removing them leaves "BRAND STRENGTH".
PACK_WORDS = [
    (r"\(BOX OF (\d+)\)", r"\1"),            # "Accu-Chek Active Strips (Box of 50)" keeps the 50
    (r"\bSTRIP OF \d+ TABLETS?\b", ""),
    (r"\b\d+'S\b", ""),                      # "10's"
    (r"(\d)MG\b", r"\1"),                    # "500mg" -> "500"
    (r"\bMG\b", ""),
    (r"\bTABLETS?\b|\bTAB\b", ""),
]


def brand_key(product_name: str) -> str:
    """Upper-case "BRAND STRENGTH" from a free-text product name."""
    s = product_name.upper().strip()
    for pattern, replacement in PACK_WORDS:
        s = re.sub(pattern, replacement, s)
    return re.sub(r"\s+", " ", s).strip()


def adapt_pharmacy(raw: pd.DataFrame, settings: dict, dictionary: pd.DataFrame, members: pd.DataFrame,
                   test_accounts: set) -> tuple[pd.DataFrame, RowLog, dict]:
    """Returns the canonical prescriptions table, the row log, and unmapped products with counts."""
    raw = raw.reset_index(drop=True)
    log = RowLog("pharmacy_orders.csv", raw["line"])
    ref = raw["mem_ref"].str.strip()
    log.drop(ref.isin(test_accounts), "test_account")
    log.drop(~ref.isin(set(members["member_id"])), "unknown_member")
    # An exact resend of an order line would double pill counts and adherence: one line only.
    log.drop(raw.drop(columns="line").apply(lambda c: c.str.strip()).duplicated(keep="first"), "duplicate")
    log.drop(raw["product_name"].str.strip() == "", "missing_required")
    status = raw["order_status"].str.strip().str.lower()
    log.drop(status == "cancelled", "cancelled")
    log.drop(status.isin([s.lower() for s in settings["order_statuses_not_dispensed"]]), "not_dispensed")
    log.drop(~status.isin([s.lower() for s in settings["order_statuses_used"]]), "unknown_status")
    # Orders are timed at delivery, the dispense date (guide 8.4): only then is it known that the
    # medicine arrived, so an order is neither counted nor visible before it.
    ordered = local_to_utc(raw["ordered_at"].str.strip(), TIME_FORMAT)
    delivered_text = raw["delivered_at"].str.strip()
    delivered = local_to_utc(delivered_text, TIME_FORMAT)
    log.drop((delivered_text == "").to_numpy(), "missing_required")
    log.drop((ordered.isna() | delivered.isna()).to_numpy(), "unparseable_time")
    log.drop((delivered < ordered).fillna(False).to_numpy(), "time_order")
    outside_membership(log, ref, delivered, members)
    qty = pd.to_numeric(raw["qty"].str.strip(), errors="coerce")
    bad_qty = ~(qty > 0)                                            # zero, negative or unreadable
    log.note(bad_qty.to_numpy() & log.kept, "quantity_unknown")
    qty = qty.where(~bad_qty)

    key = raw["product_name"].map(brand_key)
    known = key.isin(set(dictionary["brand_key"]))
    unknown = raw.loc[~known & log.kept, "product_name"].value_counts().to_dict()
    log.note(~known & log.kept, "unmapped_brand")

    # rx_line_id: the order ID plus the line's position in the order (lines sorted by product name).
    lines = pd.DataFrame({"order": raw["order_id"].str.strip(), "name": raw["product_name"], "row": np.arange(len(raw))})
    lines["n"] = lines.sort_values(["order", "name", "row"]).groupby("order").cumcount() + 1
    rx_line = lines["order"] + "-" + lines["n"].astype(str)

    keep = log.kept
    base = pd.DataFrame({"member_id": ref, "rx_line_id": rx_line, "brand_key": key, "raw_name": raw["product_name"],
                         "quantity": qty, "event_time": delivered})[keep]
    rows = base.merge(dictionary, on="brand_key", how="left")         # a combination brand gives one row per molecule
    out = pd.DataFrame({
        "member_id": rows["member_id"], "rx_source": "pharmacy_order", "rx_line_id": rows["rx_line_id"],
        "brand": rows["brand"].fillna(rows["raw_name"].str.strip()), "product_type": rows["product_type"],
        "molecule": rows["molecule"], "atc": rows["atc"], "strength_mg": rows["strength_mg"].astype(float),
        "quantity": rows["quantity"].astype(float), "units_per_pack": np.nan,
        "event_time": rows["event_time"], "available_time": rows["event_time"],   # visible the moment it is delivered
    })
    for col in ("member_id", "rx_source", "rx_line_id", "brand", "product_type", "molecule", "atc"):
        out[col] = out[col].astype("str")
    out["units_per_pack"] = out["units_per_pack"].astype(float)
    return out.reset_index(drop=True), log, unknown
