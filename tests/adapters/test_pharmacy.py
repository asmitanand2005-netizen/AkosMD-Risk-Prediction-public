"""Step 3e: pharmacy_orders.csv to the canonical prescriptions table (design section 3)."""
import pandas as pd
import pytest

from akosmd_risk.adapters.akosmd_v0.members import adapt_members
from akosmd_risk.adapters.akosmd_v0.pharmacy import adapt_pharmacy, brand_key
from akosmd_risk.adapters.akosmd_v0.reference import load_cities, load_drugs, load_settings
from akosmd_risk.schema import validate
from akosmd_risk.synth.export import PRODUCT_FORMS, SUPPLY_FORMS, product_name

from helpers import canonical_with, expected_disposition, key_for, raw_table, read

IST = "Asia/Kolkata"
DRUGS = load_drugs()
MEMBERS = pd.DataFrame({
    "member_id": pd.Series(["AK1"], dtype="str"), "birth_date": [pd.Timestamp("1990-01-01", tz="UTC")],
    "sex": pd.Series(["M"], dtype="str"), "corporate_client": pd.Series(["CL01"], dtype="str"),
    "city": pd.Series(["Pune"], dtype="str"), "fam_hx_diabetes": pd.Series([True], dtype="boolean"),
    "fam_hx_hypertension": pd.Series([False], dtype="boolean"),
    "enrolled_at": [pd.Timestamp("2022-01-01", tz=IST).tz_convert("UTC")],
    "left_at": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]")})


def row(**changes):
    base = {"order_id": "PO1", "mem_ref": "AK1", "product_name": "TELMA 40 MG TABLET", "qty": "1",
            "order_status": "delivered", "ordered_at": "2023/01/10 08:59:00", "delivered_at": "2023/01/12 01:33:43"}
    return {**base, **changes}


def adapt(rows, tests=frozenset()):
    return adapt_pharmacy(raw_table(rows), load_settings(), DRUGS, MEMBERS, set(tests))


# ---------------------------------------------------------------- product names

def test_dictionary_keys_are_upper_case_brands():
    assert (DRUGS["brand_key"] == DRUGS["brand"].str.upper()).all()


@pytest.mark.parametrize("brand", sorted(set(DRUGS["brand"])))
def test_every_printed_form_of_every_brand_maps_back(brand):
    kind = DRUGS.loc[DRUGS["brand"] == brand, "product_type"].iloc[0]
    forms = SUPPLY_FORMS if kind == "diabetes_supply" else PRODUCT_FORMS
    for i in range(len(forms)):
        printed = product_name(brand, kind, (i + 0.5) / len(forms))
        assert brand_key(printed) == brand.upper(), (printed, brand_key(printed))


# ---------------------------------------------------------------- one test per rule

def test_a_clean_line():
    rx, log, unknown = adapt([row()])
    r = rx.iloc[0]
    assert log.kept.all() and unknown == {} and len(rx) == 1
    assert r["brand"] == "Telma 40" and r["molecule"] == "telmisartan" and r["atc"] == "C09CA07"
    assert r["rx_source"] == "pharmacy_order" and r["rx_line_id"] == "PO1-1" and r["quantity"] == 1
    # Timed at delivery, the dispense date (decision 2026-10-14).
    assert r["event_time"] == pd.Timestamp("2023-01-12 01:33:43", tz=IST).tz_convert("UTC") == r["available_time"]
    assert validate(canonical_with(members=MEMBERS, prescriptions=rx)) == []


def test_a_combination_brand_becomes_one_row_per_molecule():
    rx, _, _ = adapt([row(product_name="Telma-AM 40 Tablet")])
    assert sorted(rx["molecule"]) == ["amlodipine", "telmisartan"] and rx["rx_line_id"].nunique() == 1


def test_an_unknown_product_is_kept_unmapped_and_reported():
    rx, log, unknown = adapt([row(product_name="Zincovit Tablet")])
    assert log.kept.all() and log.notes.tolist() == ["unmapped_brand"] and unknown == {"Zincovit Tablet": 1}
    assert pd.isna(rx.iloc[0]["molecule"]) and rx.iloc[0]["brand"] == "Zincovit Tablet"
    assert validate(canonical_with(members=MEMBERS, prescriptions=rx)) == []


def test_lines_of_one_order_are_numbered_by_product_name():
    rx, _, _ = adapt([row(product_name="TELMA 40 TAB"), row(product_name="Atorva 10 Tablet")])
    assert dict(zip(rx["brand"], rx["rx_line_id"])) == {"Atorva 10": "PO1-1", "Telma 40": "PO1-2"}


@pytest.mark.parametrize("status, reason", [("cancelled", "cancelled"), ("CANCELLED", "cancelled"),
                                            ("pending", "not_dispensed"), ("returned", "unknown_status")])
def test_orders_not_dispensed_are_dropped(status, reason):
    rx, log, _ = adapt([row(order_status=status)])
    assert len(rx) == 0 and log.reason.tolist() == [reason]


def test_unreadable_time_and_unknown_members_are_dropped():
    _, log, _ = adapt([row(ordered_at="10-01-2023 08:59"), row(mem_ref="AK9"), row(mem_ref="TEST0001")],
                      tests={"TEST0001"})
    assert log.reason.tolist() == ["unparseable_time", "unknown_member", "test_account"]


# ---------------------------------------------------------------- against the synthetic export

@pytest.fixture(scope="module")
def adapted(synthetic):
    raw_m = read(synthetic, "members.csv")
    members, m_log, _ = adapt_members(raw_m, load_settings(), load_cities())
    tests = set(raw_m.loc[m_log.reason == "test_account", "mem_ref"])
    raw = read(synthetic, "pharmacy_orders.csv")
    rx, log, unknown = adapt_pharmacy(raw, load_settings(), DRUGS, members, tests)
    return members, rx, log, unknown, raw


def test_pharmacy_reconciles_with_the_answer_key(synthetic, adapted):
    members, rx, log, unknown, raw = adapted
    key = key_for(synthetic, "pharmacy_orders.csv")
    got = pd.Series(log.reason).replace("", "used")
    assert (got.to_numpy() == expected_disposition(key).to_numpy()).all()
    assert unknown == {}, "every product the export prints maps to the dictionary"
    assert validate(canonical_with(members=members, prescriptions=rx)) == []


def test_brands_and_quantities_match_the_clean_orders(synthetic, adapted):
    _, rx, log, _, raw = adapted
    key = key_for(synthetic, "pharmacy_orders.csv")
    used = log.kept
    clean = synthetic["care"].pharmacy.iloc[key.loc[used, "src_row"].to_numpy()]
    lines = rx.drop_duplicates("rx_line_id")
    assert len(lines) == used.sum(), "one canonical line per used raw line"
    want = pd.DataFrame({"member_id": raw["mem_ref"].to_numpy()[used], "event_time": clean["delivered_at"].dt.floor("s").to_numpy(),
                         "brand": clean["brand"].to_numpy(), "qty": clean["qty"].astype(float).to_numpy()})
    merged = want.merge(lines, on=["member_id", "event_time", "brand"], how="left")
    assert merged["quantity"].notna().all() and (merged["quantity"] == merged["qty"]).all()


# ---------------------------------------------------------------- review fixes (steps 3d to 3g)

def test_an_exact_resend_is_one_line():
    """Otherwise pill counts and adherence would silently double."""
    rx, log, _ = adapt([row(), row()])
    assert log.reason.tolist() == ["", "duplicate"] and rx["rx_line_id"].nunique() == 1


@pytest.mark.parametrize("qty", ["0", "-1", "two"])
def test_an_impossible_quantity_becomes_unknown(qty):
    rx, log, _ = adapt([row(qty=qty)])
    assert log.kept.all() and pd.isna(rx.iloc[0]["quantity"]) and log.notes.tolist() == ["quantity_unknown"]
    assert validate(canonical_with(members=MEMBERS, prescriptions=rx)) == []


def test_a_blank_product_is_dropped():
    _, log, _ = adapt([row(product_name="  ")])
    assert log.reason.tolist() == ["missing_required"]


def test_status_names_in_the_settings_ignore_case():
    settings = {**load_settings(), "order_statuses_used": ["Delivered"]}
    _, log, _ = adapt_pharmacy(raw_table([row()]), settings, DRUGS, MEMBERS, set())
    assert log.kept.all()


def test_orders_after_leaving_or_before_birth_are_dropped():
    left = MEMBERS.assign(left_at=pd.Series([pd.Timestamp("2022-12-31", tz="UTC")], dtype="datetime64[ns, UTC]"))
    _, log, _ = adapt_pharmacy(raw_table([row(), row(order_id="PO2", ordered_at="1980/01/01 10:00:00",
                                                     delivered_at="1980/01/02 10:00:00")]),
                               load_settings(), DRUGS, left, set())
    assert log.reason.tolist() == ["after_leaving", "before_birth"]


# ---------------------------------------------------------------- timed at delivery (decision 2026-10-14)

def test_an_order_is_not_visible_before_it_is_delivered():
    """Whether an order is kept depends on delivery, so it must not be seen before it."""
    rx, _, _ = adapt([row()])
    assert (rx["available_time"] > pd.Timestamp("2023-01-10 08:59", tz=IST).tz_convert("UTC")).all()


def test_a_delivered_order_without_a_delivery_time_is_dropped():
    _, log, _ = adapt([row(delivered_at="")])
    assert log.reason.tolist() == ["missing_required"]


def test_a_delivery_before_the_order_is_dropped():
    _, log, _ = adapt([row(delivered_at="2023/01/09 10:00:00")])
    assert log.reason.tolist() == ["time_order"]


def test_an_order_delivered_after_leaving_is_dropped():
    left = MEMBERS.assign(left_at=pd.Series([pd.Timestamp("2023-01-11", tz="UTC")], dtype="datetime64[ns, UTC]"))
    _, log, _ = adapt_pharmacy(raw_table([row()]), load_settings(), DRUGS, left, set())
    assert log.reason.tolist() == ["after_leaving"], "ordered before leaving, delivered after"


def test_a_pending_order_as_exported_is_not_dispensed():
    """As the export writes it: pending with no delivery time. Status comes before the blank-time rule."""
    _, log, _ = adapt([row(order_status="pending", delivered_at="")])
    assert log.reason.tolist() == ["not_dispensed"]


def test_overlapping_status_lists_are_refused(tmp_path):
    import shutil
    from akosmd_risk.adapters.akosmd_v0.reference import CONFIG_DIR
    for f in CONFIG_DIR.iterdir():
        shutil.copy(f, tmp_path / f.name)
    text = (tmp_path / "akosmd_v0.yaml").read_text(encoding="utf-8")
    (tmp_path / "akosmd_v0.yaml").write_text(text.replace("order_statuses_not_dispensed: [pending]",
                                                          "order_statuses_not_dispensed: [pending, delivered]"), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        load_settings(tmp_path)
