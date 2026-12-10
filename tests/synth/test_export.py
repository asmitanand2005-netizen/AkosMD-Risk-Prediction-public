"""Step 2e: the raw export and its answer key (design section 7b)."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from akosmd_risk.synth.body import simulate_body
from akosmd_risk.synth.care import simulate_care
from akosmd_risk.synth.config import load_config
from akosmd_risk.synth.export import (LAB_NAMES, RAW_FILES, export_raw, kiosk_sites, n_test_accounts,
                                      product_name, write_export)
from akosmd_risk.synth.hashrand import RowRandom
from akosmd_risk.synth.population import make_population

IST = "Asia/Kolkata"
SOURCE = {"lab_reports.csv": "labs", "vitals_kiosk.csv": "kiosk", "vitals_home_bp.csv": "home_bp",
          "teleconsults.csv": "consults", "pharmacy_orders.csv": "pharmacy"}


def run(n=2_500, seed=13):
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = n, seed
    members = make_population(cfg)
    body = simulate_body(cfg, members)
    care = simulate_care(cfg, members, body)
    return cfg, members, body, care, export_raw(cfg, members, body, care)


@pytest.fixture(scope="module")
def sim():
    return run()


def keyed(ex, name):
    """A raw file with its answer-key columns alongside (test use only)."""
    key = ex.key[ex.key["file"] == name].reset_index(drop=True)
    assert (key["line"].to_numpy() == np.arange(1, len(key) + 1)).all()
    return pd.concat([ex.files[name], key[["src_table", "src_row", "mess", "expect"]]], axis=1)


def ist(text: pd.Series, pattern: str) -> pd.Series:
    """Test-only reader for Indian-time text."""
    return pd.to_datetime(text, format=pattern).dt.tz_localize(IST).dt.tz_convert("UTC")


def close_to_rate(count, n, p):
    """Observed share within sampling error (4 standard errors) of the expected rate."""
    return abs(count / n - p) <= 4 * np.sqrt(p * (1 - p) / n) + 1e-12


# ---------------------------------------------------------------- the answer key

def test_answer_key_covers_every_raw_row(sim):
    *_, ex = sim
    assert set(ex.key["file"]) == set(RAW_FILES)
    for name in RAW_FILES:
        assert (ex.key["file"] == name).sum() == len(ex.files[name]), name
    assert ex.key["expect"].str.match(r"^(keep|fix:\w+|drop:\w+|superseded:\w+)$").all()


@pytest.mark.parametrize("name", list(SOURCE))
def test_every_clean_row_reaches_the_raw_file(sim, name):
    *_, care, ex = sim
    k = keyed(ex, name)
    from_care = k[k["src_table"] == SOURCE[name]]
    assert set(from_care["src_row"]) == set(range(len(getattr(care, SOURCE[name]))))
    assert (k.loc[k["src_table"] == "", "expect"].str.startswith("drop:")).all(), "injected rows are always dropped"


def test_every_member_reaches_the_raw_file_once(sim):
    _, members, *_, ex = sim
    k = keyed(ex, "members.csv")
    real = k[k["src_table"] == "members"]
    assert sorted(real["src_row"]) == list(members["member_idx"])
    assert real["mem_ref"].is_unique


def test_every_mem_ref_in_event_files_is_a_member(sim):
    *_, ex = sim
    refs = set(ex.files["members.csv"]["mem_ref"])
    for name in SOURCE:
        assert set(ex.files[name]["mem_ref"]) <= refs, name


# ---------------------------------------------------------------- nothing leaks

def test_raw_files_have_exactly_the_designed_columns(sim):
    *_, ex = sim
    designed = {
        "members.csv": ["mem_ref", "dob", "gender", "corporate_client", "city", "fam_hx_dm", "fam_hx_htn", "joined",
                        "exit_date"],
        "lab_reports.csv": ["report_id", "mem_ref", "lab_partner", "test_name", "result", "unit", "ref_range",
                            "collected_at", "reported_at", "report_status"],
        "vitals_kiosk.csv": ["kiosk_id", "mem_ref", "sys", "dia", "pulse", "weight", "height", "measured_at",
                             "synced_at"],
        "vitals_home_bp.csv": ["device_id", "device_model", "mem_ref", "systolic", "diastolic", "pulse", "entry_mode",
                               "reading_ts", "uploaded_ts"],
        "teleconsults.csv": ["consult_id", "mem_ref", "consult_at", "doctor_specialty", "provisional_dx", "icd_code",
                             "note_closed_at"],
        "pharmacy_orders.csv": ["order_id", "mem_ref", "product_name", "qty", "order_status", "ordered_at",
                                "delivered_at"],
    }
    assert list(ex.files) == list(designed)
    for name, cols in designed.items():
        assert list(ex.files[name].columns) == cols, name


def test_ids_do_not_contain_member_numbers(sim):
    """Opaque IDs: the generator's member IDs (AKM0000001...) must not appear anywhere."""
    _, members, *_, ex = sim
    internal = set(members["member_id"])
    for name, df in ex.files.items():
        for col in df.columns:
            assert not set(df[col]) & internal, (name, col)


# ---------------------------------------------------------------- clean rows are lossless

def test_clean_lab_rows_read_back_exactly(sim):
    *_, care, ex = sim
    k = keyed(ex, "lab_reports.csv")
    k = k[(k["mess"] == "") & (k["src_table"] == "labs")]
    src = care.labs.iloc[k["src_row"].to_numpy()]
    dec = src["test"].map({"hba1c": 1, "fpg": 0, "creatinine": 2, "total_chol": 0}).to_numpy()
    expected = np.array([round(v, d) for v, d in zip(src["value"], dec)])
    assert np.allclose(k["result"].astype(float).to_numpy(), expected)
    assert (k["unit"].to_numpy() == src["unit"].to_numpy()).all()
    assert (ist(k["collected_at"], "%d-%m-%Y %H:%M").to_numpy() == src["collected_at"].dt.floor("min").to_numpy()).all()
    assert (ist(k["reported_at"], "%d-%m-%Y %H:%M").to_numpy() == src["reported_at"].dt.floor("min").to_numpy()).all()


def test_clean_kiosk_rows_read_back_exactly(sim):
    *_, care, ex = sim
    k = keyed(ex, "vitals_kiosk.csv")
    k = k[(k["mess"] == "") & (k["src_table"] == "kiosk")]
    src = care.kiosk.iloc[k["src_row"].to_numpy()]
    for raw, clean, dec in (("sys", "sbp", 0), ("dia", "dbp", 0), ("pulse", "pulse", 0),
                            ("weight", "weight_kg", 1), ("height", "height_cm", 0)):
        assert np.allclose(k[raw].astype(float), np.round(src[clean].to_numpy(dtype=float), dec)), raw
    t = pd.to_datetime(k["measured_at"], format="%Y-%m-%dT%H:%M:%S%z").dt.tz_convert("UTC")
    assert (t.to_numpy() == src["measured_at"].dt.floor("s").to_numpy()).all()


def test_clean_home_rows_read_back_exactly(sim):
    *_, care, ex = sim
    k = keyed(ex, "vitals_home_bp.csv")
    k = k[(k["mess"] == "") & (k["src_table"] == "home_bp")]
    src = care.home_bp.iloc[k["src_row"].to_numpy()]
    assert len(k) > 1000
    assert (k["systolic"].astype(int).to_numpy() == np.round(src["sbp"].to_numpy(dtype=float))).all()
    assert (k["diastolic"].astype(int).to_numpy() == np.round(src["dbp"].to_numpy(dtype=float))).all()
    assert (k["pulse"].astype(int).to_numpy() == np.round(src["pulse"].to_numpy(dtype=float))).all()
    assert (k["device_model"].to_numpy() == src["device"].to_numpy()).all()
    assert (k["entry_mode"] == "device").all()
    for raw, clean in (("reading_ts", "reading_at"), ("uploaded_ts", "uploaded_at")):
        t = pd.to_datetime(k[raw].astype("int64"), unit="ms", utc=True)
        assert (t.to_numpy() == src[clean].to_numpy()).all(), raw


def test_clean_consult_and_pharmacy_rows_read_back(sim):
    *_, care, ex = sim
    c = keyed(ex, "teleconsults.csv")
    c = c[c["mess"] == ""]
    src = care.consults.iloc[c["src_row"].to_numpy()]
    assert (c["icd_code"].to_numpy() == src["icd10"].to_numpy()).all()
    assert (c["provisional_dx"].to_numpy() == src["text"].to_numpy()).all()
    assert (ist(c["consult_at"], "%Y-%m-%d %H:%M").to_numpy() == src["consult_at"].dt.floor("min").to_numpy()).all()
    p = keyed(ex, "pharmacy_orders.csv")
    p = p[p["src_table"] == "pharmacy"]
    src = care.pharmacy.iloc[p["src_row"].to_numpy()]
    assert (p["qty"].astype(int).to_numpy() == src["qty"].astype(int).to_numpy()).all()
    for name, brand in zip(p["product_name"], src["brand"]):
        stem, _, strength = brand.rpartition(" ")
        assert stem.upper() in name.upper() and strength in name, (name, brand)
    t = ist(p["ordered_at"], "%Y/%m/%d %H:%M:%S")
    assert (t.to_numpy() == src["ordered_at"].dt.floor("s").to_numpy()).all()


def test_member_rows_read_back(sim):
    _, members, *_, ex = sim
    k = keyed(ex, "members.csv")
    k = k[k["src_table"] == "members"]
    src = members.set_index("member_idx").loc[k["src_row"]]
    recorded = ~k["mess"].str.contains("gender_not_recorded").to_numpy()
    gender = k["gender"].map({"M": "M", "Male": "M", "F": "F", "Female": "F"}).to_numpy()
    assert (gender[recorded] == src["sex"].to_numpy()[recorded]).all()
    assert set(k.loc[~recorded, "gender"]) <= {"", "Other", "Not specified", "Prefer not to say"} and (~recorded).sum() > 0
    assert (k["dob"].to_numpy() == src["birth_date"].dt.strftime("%d/%m/%Y").to_numpy()).all()
    joined_day = src["joined_at"].dt.tz_convert(IST).dt.strftime("%Y-%m-%d").to_numpy()
    assert (k["joined"].to_numpy() == joined_day).all()
    left = src["left_at"].notna().to_numpy()
    assert ((k["exit_date"] != "").to_numpy() == left).all()
    last_day = src["left_at"].dt.tz_convert(IST).dt.strftime("%d/%m/%Y").to_numpy()
    assert (k["exit_date"].to_numpy()[left] == last_day[left]).all(), "exit_date is the Indian date of leaving"
    fam = k["fam_hx_dm"]
    shown = fam != ""
    assert (fam[shown].map({"Y": True, "N": False}).to_numpy() == src["fam_hx_diabetes"].to_numpy()[shown]).all()
    plain = k["mess"].str.contains("city_variant") == False   # noqa: E712
    assert (k.loc[plain, "city"].to_numpy() == src["city"].to_numpy()[plain.to_numpy()]).all()


def test_last_working_day_covers_every_event(sim):
    """Read as the end of that Indian day, exit_date is never before a member's events."""
    _, members, _, care, ex = sim
    m = members.set_index("member_idx")
    leavers = m[m["left_at"].notna()]
    end_of_day = (leavers["left_at"].dt.tz_convert(IST).dt.normalize() + pd.Timedelta(days=1)).dt.tz_convert("UTC")
    last = care.consults.groupby("member_idx")["consult_at"].max()
    both = last.index.intersection(leavers.index)
    assert len(both) > 0 and (last.loc[both] < end_of_day.loc[both]).all()


# ---------------------------------------------------------------- each kind of mess

def test_unit_conversions_are_correct(sim):
    *_, care, ex = sim
    k = keyed(ex, "lab_reports.csv")
    k = k[k["src_table"] == "labs"]
    value = care.labs["value"].to_numpy()[k["src_row"].to_numpy()]
    number = pd.to_numeric(k["result"].str.replace(r" [HL]$", "", regex=True), errors="coerce").to_numpy()
    readable = ~np.isnan(number) & ~k["mess"].str.contains("amended_original").to_numpy()   # not rejected or wrong
    mmol = k["mess"].str.contains("fpg_mmol").to_numpy() & readable
    assert mmol.sum() > 0 and np.allclose(number[mmol] * 18.016, value[mmol], atol=0.05 * 18.016 + 1e-6)
    ifcc = k["mess"].str.contains("hba1c_ifcc").to_numpy() & readable
    assert ifcc.sum() > 0 and np.allclose(number[ifcc] / 10.929 + 2.15, value[ifcc], atol=0.5 / 10.929 + 1e-6)
    assert (k.loc[k["mess"].str.contains("hba1c_ifcc"), "unit"] == "mmol/mol").all()
    assert (k.loc[k["mess"].str.contains("fpg_mmol_mislabelled"), "unit"] == "mg/dL").all()


def test_mislabelled_stretch_covers_the_whole_window_for_that_lab(sim):
    cfg, _, _, care, ex = sim
    mis = cfg["export"]["fpg_mislabelled"]
    labs = care.labs
    day = labs["collected_at"].dt.tz_convert(IST).dt.tz_localize(None)
    inside = ((labs["test"] == "fpg") & (labs["lab_partner"] == mis["partner"])
              & (day >= pd.Timestamp(str(mis["from"]))) & (day < pd.Timestamp(str(mis["to"]))))
    k = keyed(ex, "lab_reports.csv")
    flagged = set(k.loc[k["mess"].str.contains("fpg_mmol_mislabelled") & (k["src_table"] == "labs"), "src_row"])
    assert inside.sum() > 0 and flagged == set(np.flatnonzero(inside.to_numpy()))


def test_duplicates_are_identical_to_their_original(sim):
    *_, ex = sim
    for name in ("lab_reports.csv", "vitals_home_bp.csv"):
        k = keyed(ex, name)
        dup = k[k["expect"] == "drop:duplicate"]
        assert len(dup) > 0
        cols = list(ex.files[name].columns)
        for _, row in dup.head(50).iterrows():
            twins = k[(k["src_row"] == row["src_row"]) & (k["src_table"] == row["src_table"])]
            same = (twins[cols] == row[cols]).all(axis=1)
            assert same.sum() >= 2, (name, row["src_row"])


def test_amended_reports_correct_an_earlier_wrong_value(sim):
    *_, care, ex = sim
    k = keyed(ex, "lab_reports.csv")
    first = k[k["mess"].str.contains("amended_original") & (k["expect"] != "drop:duplicate")]
    fix = k[k["report_status"] == "amended"]
    assert len(first) > 0 and len(first) == len(fix)
    # An impossible wrong value is dropped (guide 6.5); a plausible one is kept as the earlier version.
    hba1c = first["unit"].eq("%") & first["test_name"].str.lower().str.contains("hb")
    number = pd.to_numeric(first["result"].str.replace(r" [HL]$", "", regex=True))
    impossible = hba1c & ((number < 2) | (number > 25))
    assert (first.loc[impossible, "expect"] == "drop:implausible_value").all()
    assert set(first["expect"]) <= {"superseded:amended", "drop:implausible_value", "drop:ambiguous_unit",
                                    "drop:superseded_before_visible"}
    in_stretch = first["mess"].str.contains("mislabelled") & ~impossible
    assert (first.loc[in_stretch, "expect"] == "drop:superseded_before_visible").all()
    glucose = first["unit"].eq("mg/dL") & first["test_name"].str.lower().str.contains("glucose|fbs|sugar")
    low = glucose & (number < 30) & ~first["mess"].str.contains("mislabelled")
    assert (first.loc[low, "expect"] == "drop:ambiguous_unit").all()
    pairs = first.merge(fix, on="src_row", suffixes=("_wrong", "_right"))
    assert len(pairs) == len(first)
    assert (pairs["report_id_wrong"] == pairs["report_id_right"]).all()
    assert (pairs["result_wrong"] != pairs["result_right"]).all()
    wrong_t = ist(pairs["reported_at_wrong"], "%d-%m-%Y %H:%M")
    right_t = ist(pairs["reported_at_right"], "%d-%m-%Y %H:%M")
    assert (right_t > wrong_t).all()


def test_mess_rates_match_the_config(sim):
    cfg, members, _, care, ex = sim
    e = cfg["export"]
    k = ex.key
    labs = k[(k["file"] == "lab_reports.csv") & (k["src_table"] == "labs")]
    n_labs = len(care.labs)
    assert close_to_rate((labs["expect"] == "drop:duplicate").sum(), n_labs, e["lab_duplicate"])
    assert close_to_rate((labs["expect"] == "drop:specimen_rejected").sum(), n_labs, e["specimen_rejected"])
    kiosk = k[(k["file"] == "vitals_kiosk.csv") & (k["src_table"] == "kiosk")]
    assert close_to_rate(kiosk["mess"].str.contains("cuff_").sum(), len(care.kiosk), e["cuff_error"])
    assert close_to_rate(kiosk["mess"].str.contains("height_blank").sum(), len(care.kiosk), e["height_blank"])
    home = k[(k["file"] == "vitals_home_bp.csv")]
    assert close_to_rate((home["expect"] == "drop:duplicate").sum(), len(care.home_bp), e["home_duplicate"])
    cons = k[k["file"] == "teleconsults.csv"]
    with_code = care.consults["icd10"].fillna("").ne("").sum()
    assert close_to_rate(cons["mess"].str.contains("icd_missing").sum(), with_code, e["icd_missing"])
    mem = k[(k["file"] == "members.csv") & (k["src_table"] == "members")]
    assert close_to_rate(mem["mess"].str.contains("city_variant").sum(), len(members), e["city_variant"])
    assert close_to_rate(mem["mess"].str.contains("gender_not_recorded").sum(), len(members), e["gender_not_recorded"])
    # Cancelled orders never precede joining, so the rate is a little under the config's.
    cancelled = (k["expect"] == "drop:cancelled").sum() / len(care.pharmacy)
    assert e["order_cancelled"] * 0.8 < cancelled <= e["order_cancelled"] * 1.15


def test_test_accounts_are_marked_and_dropped(sim):
    cfg, members, *_, ex = sim
    k = keyed(ex, "members.csv")
    tests = k[k["mem_ref"].str.startswith("TEST")]
    assert len(tests) == n_test_accounts(cfg["export"], len(members))
    assert (tests["expect"] == "drop:test_account").all()
    kiosk = keyed(ex, "vitals_kiosk.csv")
    assert (kiosk.loc[kiosk["mem_ref"].str.startswith("TEST"), "expect"] == "drop:test_account").all()


def test_manual_entries_show_digit_preference(sim):
    *_, ex = sim
    k = keyed(ex, "vitals_home_bp.csv")
    manual = k[k["entry_mode"] == "manual"]
    assert len(manual) > 100
    assert (manual["systolic"].astype(int) % 5 == 0).all() and (manual["diastolic"].astype(int) % 5 == 0).all()
    device = k[k["entry_mode"] == "device"]
    assert (device["systolic"].astype(int) % 5 == 0).mean() < 0.3


def test_rows_are_shuffled(sim):
    """Real exports are not sorted: neighbouring rows rarely belong to the same member."""
    *_, ex = sim
    for name in ("lab_reports.csv", "vitals_home_bp.csv", "teleconsults.csv"):
        refs = ex.files[name]["mem_ref"].to_numpy()
        assert (refs[1:] == refs[:-1]).mean() < 0.05, name


def test_clock_reset_readings_are_far_from_their_upload(sim):
    *_, ex = sim
    k = keyed(ex, "vitals_home_bp.csv")
    reset = k[k["mess"].str.contains("clock_reset")]
    assert len(reset) > 0
    reading = pd.to_datetime(reset["reading_ts"].astype("int64"), unit="ms", utc=True)
    upload = pd.to_datetime(reset["uploaded_ts"].astype("int64"), unit="ms", utc=True)
    assert (reading.dt.year <= 2001).all()
    assert ((upload - reading) > pd.Timedelta(hours=24)).all()


def test_cancelled_orders_have_no_delivery_and_follow_joining(sim):
    _, members, *_, ex = sim
    k = keyed(ex, "pharmacy_orders.csv")
    c = k[k["order_status"] == "cancelled"]
    assert len(c) > 0 and (c["delivered_at"] == "").all() and (c["expect"] == "drop:cancelled").all()
    joined = c["mem_ref"].map(keyed(ex, "members.csv").set_index("mem_ref")["joined"])
    ordered_day = ist(c["ordered_at"], "%Y/%m/%d %H:%M:%S").dt.tz_convert(IST).dt.strftime("%Y-%m-%d")
    assert (ordered_day >= joined).all()


def test_members_mostly_use_their_usual_kiosk(sim):
    cfg, *_, ex = sim
    k = ex.files["vitals_kiosk.csv"]
    k = k[~k["mem_ref"].str.startswith("TEST")]
    top_share = k.groupby("mem_ref")["kiosk_id"].agg(lambda s: s.value_counts().iloc[0] / len(s))
    counts = k.groupby("mem_ref").size()
    assert top_share[counts >= 5].mean() > 0.85
    sites = {x for v in kiosk_sites(cfg).values() for x in v}
    assert set(k["kiosk_id"]) <= sites


def test_product_names_keep_brand_and_strength():
    for u in np.linspace(0, 0.99, 10):
        name = product_name("Telma-AM 40", "drug", u)
        assert "TELMA-AM" in name.upper() and "40" in name
    assert "50" in product_name("Accu-Chek Active Strips 50", "diabetes_supply", 0.9)


# ---------------------------------------------------------------- truth file

def test_monthly_truth_matches_the_care_layer(sim):
    _, _, body, care, ex = sim
    monthly = ex.truth["monthly.parquet"]
    merged = care.treated_bp.merge(monthly, on=["member_idx", "month"], suffixes=("_care", ""))
    assert len(merged) == len(care.treated_bp)
    assert np.allclose(merged["true_sbp"], merged["true_sbp_care"], atol=1e-3)
    assert np.allclose(merged["true_dbp"], merged["true_dbp_care"], atol=1e-3)
    assert (merged["taking"] == merged["taking_care"]).all()
    untreated = monthly[~monthly["on_treatment"]]
    col = body.months.get_indexer(untreated["month"])
    expected = body.glycaemia()[untreated["member_idx"].to_numpy(), col]
    assert np.allclose(untreated["true_glycaemia"], expected, atol=1e-4)
    assert monthly["on_treatment"].sum() == len(care.treatment)
    treated = monthly.merge(care.treatment, on=["member_idx", "month"], suffixes=("", "_care"))
    col = body.months.get_indexer(treated["month"])
    untreated_glyc = body.glycaemia()[treated["member_idx"].to_numpy(), col]
    assert (treated["dm_effect"] > 0).sum() > 50
    assert np.allclose(treated["true_glycaemia"], untreated_glyc - treated["dm_effect"], atol=1e-4)


def test_truth_links_mem_ref_to_member(sim):
    _, members, *_, ex = sim
    t = ex.truth["members.csv"]
    raw = ex.files["members.csv"]
    assert set(t["mem_ref"]) == set(raw.loc[~raw["mem_ref"].str.startswith("TEST"), "mem_ref"])
    assert list(t["member_idx"]) == list(members["member_idx"])


# ---------------------------------------------------------------- reproducibility

def test_adding_members_does_not_change_existing_rows():
    """1,499 and 1,501 members have different numbers of test accounts too (1 and 2)."""
    cfg_small, *_, small = run(n=1_499, seed=4)
    cfg_large, *_, large = run(n=1_501, seed=4)
    assert n_test_accounts(cfg_small["export"], 1_499) != n_test_accounts(cfg_large["export"], 1_501)
    for name in RAW_FILES:
        a = small.files[name]
        b = large.files[name]
        b = b[b["mem_ref"].isin(set(a["mem_ref"]))]
        sort = list(a.columns)
        pd.testing.assert_frame_equal(a.sort_values(sort).reset_index(drop=True),
                                      b.sort_values(sort).reset_index(drop=True), obj=name)


def test_same_seed_gives_byte_identical_files(tmp_path):
    cfg, members, body, care, ex = run(n=300, seed=5)
    write_export(ex, tmp_path / "a")
    write_export(export_raw(cfg, members, body, care), tmp_path / "b")
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert len(files) == len(RAW_FILES) + 4
    for f in files:
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes(), f


# ---------------------------------------------------------------- row-keyed random numbers

def test_row_random_is_uniform_and_order_free():
    m, r = np.repeat(np.arange(2000), 5), np.tile(np.arange(5), 2000)
    u = RowRandom(1, "t", m, r).uniform("x")
    assert u.min() >= 0 and u.max() < 1 and abs(u.mean() - 0.5) < 0.01
    counts = np.histogram(u, bins=10, range=(0, 1))[0]
    assert counts.min() > 850 and counts.max() < 1150
    perm = np.random.default_rng(0).permutation(len(m))
    assert np.array_equal(RowRandom(1, "t", m[perm], r[perm]).uniform("x"), u[perm])


def test_row_random_purposes_seeds_and_tables_are_independent():
    m, r = np.arange(5000), np.zeros(5000)
    a = RowRandom(1, "t", m, r)
    assert abs(np.corrcoef(a.uniform("x"), a.uniform("y"))[0, 1]) < 0.05
    assert not np.array_equal(a.uniform("x"), RowRandom(2, "t", m, r).uniform("x"))
    assert not np.array_equal(a.uniform("x"), RowRandom(1, "s", m, r).uniform("x"))
    ints = a.integers("k", 3, 7)
    assert ints.min() == 3 and ints.max() == 6


# ---------------------------------------------------------------- every kind of mess at its rate

def test_every_kind_of_mess_occurs_at_its_rate(sim):
    cfg, members, _, care, ex = sim
    e, k = cfg["export"], ex.key

    def rows(name, table):
        return k[(k["file"] == name) & (k["src_table"] == table)]

    def count(df, kind):
        return df["mess"].str.split(";").apply(lambda kinds: kind in kinds).sum()

    mem = rows("members.csv", "members")
    assert close_to_rate(count(mem, "fam_hx_blank"), len(mem), 1 - (1 - e["fam_hx_blank"]) ** 2)
    labs = rows("lab_reports.csv", "labs")
    first = labs[~labs["expect"].eq("drop:duplicate") & ~labs["mess"].str.contains("amendment")]
    tests = care.labs["test"].to_numpy()[first["src_row"].to_numpy()]
    expected_variants = sum(e["lab_name_variant"] * (len(LAB_NAMES[t]) - 1) / len(LAB_NAMES[t]) for t in tests)
    assert abs(count(first, "name_variant") - expected_variants) <= 4 * np.sqrt(expected_variants)
    fpg = first[(tests == "fpg") & ~first["mess"].str.contains("mislabelled").to_numpy()]
    assert close_to_rate(count(fpg, "fpg_mmol"), len(fpg), e["fpg_in_mmol"])
    hba1c = first[tests == "hba1c"]
    assert close_to_rate(count(hba1c, "hba1c_ifcc"), len(hba1c), e["hba1c_ifcc"])
    assert close_to_rate(count(first, "amended_original"), len(first), e["lab_amended"] * (1 - e["specimen_rejected"]))
    kiosk = rows("vitals_kiosk.csv", "kiosk")
    assert close_to_rate(count(kiosk, "weight_blank"), len(kiosk), e["weight_blank"])
    home = keyed(ex, "vitals_home_bp.csv")
    home = home[home["expect"] != "drop:duplicate"]
    owners = home.groupby("mem_ref")["entry_mode"].first()
    assert close_to_rate((owners == "manual").sum(), len(owners), e["home_manual_owner"])
    manual = home[home["entry_mode"] == "manual"]
    assert close_to_rate(count(manual, "manual_swapped"), len(manual), e["manual_swap"])
    reset_devices = home.loc[home["mess"].str.contains("clock_reset"), "device_id"].nunique()
    assert reset_devices <= len(owners) * e["clock_reset_device"] + 4 * np.sqrt(len(owners) * e["clock_reset_device"])
    assert reset_devices >= 1
    cons = rows("teleconsults.csv", "consults")
    coded = cons[~cons["mess"].str.contains("icd_missing")]
    coded = coded[care.consults["icd10"].fillna("").to_numpy()[coded["src_row"].to_numpy()] != ""]
    assert close_to_rate(count(coded, "icd_no_dot"), len(coded), e["icd_no_dot"])


def test_lab_flags_appear_on_half_of_out_of_range_results(sim):
    cfg, *_, ex = sim
    k = keyed(ex, "lab_reports.csv")
    rejected = k["mess"].str.contains("specimen_rejected")
    assert not k.loc[rejected, "mess"].str.contains("flag_suffix").any(), "a rejected specimen has no number to flag"
    k = k[(k["src_table"] == "labs") & ~rejected]
    flagged = k["result"].str.endswith((" H", " L"))
    assert (flagged == k["mess"].str.contains("flag_suffix")).all(), "the key records exactly the flagged rows"
    n_out = flagged.sum() / cfg["export"]["lab_flag_suffix"]
    assert n_out > 200


def test_clock_reset_is_one_stretch_of_3_to_20_days_per_device(sim):
    cfg, _, _, care, ex = sim
    lo, hi = cfg["export"]["clock_reset_days"]
    k = keyed(ex, "vitals_home_bp.csv")
    k = k[k["expect"] != "drop:duplicate"]
    true_time = care.home_bp["reading_at"].to_numpy()[k["src_row"].to_numpy()]
    k = k.assign(true_time=true_time, reset=k["mess"].str.contains("clock_reset"))
    for device, g in k[k["reset"]].groupby("device_id"):
        span = g["true_time"].max() - g["true_time"].min()
        assert span <= pd.Timedelta(days=hi), device
        mine = k[k["device_id"] == device]
        inside = mine[(mine["true_time"] >= g["true_time"].min()) & (mine["true_time"] <= g["true_time"].max())]
        assert inside["reset"].all(), "the reset stretch is unbroken"
        shift = (pd.to_datetime(g["reading_ts"].astype("int64"), unit="ms", utc=True) - g["true_time"]).unique()
        assert len(shift) == 1, "one reset per device: every reading shifted by the same amount"
    assert lo > 0


# ---------------------------------------------------------------- the rules design 7b hands to Phase 3

def test_bp_plausibility_rule_finds_exactly_the_planted_errors(sim):
    """Guide 9.3: reject systolic below 60 or above 280, diastolic below 30 or above 180,
    or systolic not above diastolic. Applied to the raw text alone, it must find exactly
    the rows the key drops as implausible."""
    *_, ex = sim
    for name, s, d in (("vitals_kiosk.csv", "sys", "dia"), ("vitals_home_bp.csv", "systolic", "diastolic")):
        k = keyed(ex, name)
        sbp, dbp = k[s].astype(int), k[d].astype(int)
        reject = (sbp < 60) | (sbp > 280) | (dbp < 30) | (dbp > 180) | (sbp <= dbp)
        planted = k["mess"].str.contains("cuff_|manual_swapped")
        assert planted.sum() > 0 and (reject == planted).all(), name


def test_device_clock_rule_finds_exactly_the_resets(sim):
    """Design 7b rule: a home reading is wrong if it is timed after its upload or before
    the member joined. Late uploads (1 to 5 days) are real and kept."""
    *_, ex = sim
    k = keyed(ex, "vitals_home_bp.csv")
    joined = k["mem_ref"].map(ex.files["members.csv"].set_index("mem_ref")["joined"])
    joined_utc = pd.to_datetime(joined, format="%Y-%m-%d").dt.tz_localize(IST).dt.tz_convert("UTC")
    reading = pd.to_datetime(k["reading_ts"].astype("int64"), unit="ms", utc=True)
    upload = pd.to_datetime(k["uploaded_ts"].astype("int64"), unit="ms", utc=True)
    wrong = (reading > upload) | (reading < joined_utc)
    assert (wrong == k["mess"].str.contains("clock_reset")).all()
    late = (upload - reading) > pd.Timedelta(hours=24)
    assert (late & ~wrong).sum() > 1000, "plenty of genuinely late uploads stay"


def test_dedupe_rule_keeps_the_first_identical_row(sim):
    """Identical rows: the first line is kept, every later one is the duplicate."""
    *_, ex = sim
    for name in ("lab_reports.csv", "vitals_home_bp.csv"):
        k = keyed(ex, name)
        later = ex.files[name].duplicated(keep="first")
        assert later.sum() > 0 and (later == (k["expect"] == "drop:duplicate")).all(), name


def test_mislabelled_stretch_must_cover_whole_months():
    """Phase 3 judges a lab's units per calendar month (design 7b and Phase 3 design)."""
    from akosmd_risk.synth.config import ConfigError, check_config
    cfg = load_config()
    cfg["export"]["fpg_mislabelled"] = {**cfg["export"]["fpg_mislabelled"], "from": "2024-03-15"}
    with pytest.raises(ConfigError, match="1st of a month"):
        check_config(cfg)


def test_orders_are_timed_at_delivery_pending_ones_have_no_delivery(sim):
    """Orders delivered after the extract are pending; ones delivered after the member left
    are marked to drop (design 7b; decision 2026-10-14)."""
    cfg, members, _, care, ex = sim
    k = keyed(ex, "pharmacy_orders.csv")
    real = k[k["src_table"] == "pharmacy"]
    pending = real["order_status"] == "pending"
    assert (real.loc[pending, "delivered_at"] == "").all()
    assert (real.loc[pending, "expect"] == "drop:not_dispensed").all()
    from akosmd_risk.synth.config import window
    _, end = window(cfg)
    clean = care.pharmacy.iloc[real["src_row"].to_numpy()]
    assert ((clean["delivered_at"] > end).to_numpy() == pending.to_numpy()).all()
    # Recomputed from the raw text alone: delivered after 23:59:59 Indian time on the exit date.
    exits = ex.files["members.csv"].set_index("mem_ref")["exit_date"]
    exit_text = real["mem_ref"].map(exits)
    last = pd.to_datetime(exit_text, format="%d/%m/%Y", errors="coerce") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    delivered = pd.to_datetime(real["delivered_at"], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    after = (delivered > last).fillna(False)                   # both are Indian wall-clock times
    assert after.sum() > 0
    assert ((real["expect"] == "drop:after_leaving") == after).all()



@pytest.mark.parametrize("printed, expect", [(13.2, "drop:superseded_before_visible"), (29.9, "drop:superseded_before_visible"),
                                             (30.0, "drop:ambiguous_unit"), (45.0, "drop:ambiguous_unit"),
                                             (45.1, "superseded:amended"), (51.4, "superseded:amended")])
def test_the_key_for_a_mislabelled_amended_original_follows_the_printed_number(printed, expect):
    """Rare (about once in 40 runs of 100,000 members), so tested directly rather than by seed."""
    from akosmd_risk.synth.export import mislabelled_original_expect
    assert mislabelled_original_expect(printed) == expect


def test_the_key_bands_match_the_adapter_settings():
    from akosmd_risk.adapters.akosmd_v0.reference import load_settings
    s = load_settings()
    assert (s["glucose_mg_dl_floor"], s["glucose_ambiguous_upper_mg_dl"]) == (30, 45)
    from akosmd_risk.synth import export
    assert s["glucose_mmol_l_ceiling"] == export.GLUCOSE_MMOL_L_CEILING
    assert s["hba1c_mmol_mol_floor"] == export.HBA1C_MMOL_MOL_FLOOR


def test_a_swap_can_print_a_stated_mmol_glucose_above_the_ceiling():
    """So the answer key must mark such an amended original drop:ambiguous_unit."""
    from akosmd_risk.synth.export import _swap_digits
    assert _swap_digits("14.2") == "41.2"


def test_a_swap_can_print_an_ifcc_hba1c_below_the_floor():
    """Any two-digit IFCC value ending in 1 (41 mmol/mol is 5.9%) swaps to 12 to 19, so the answer key
    must mark such an amended original drop:ambiguous_unit (tests/adapters/test_full_run.py checks it)."""
    from akosmd_risk.synth.export import HBA1C_MMOL_MOL_FLOOR, _swap_digits
    assert _swap_digits("41") == "14"
    assert float(_swap_digits("41")) < HBA1C_MMOL_MOL_FLOOR


def test_gender_not_recorded_changes_only_the_gender_text():
    """The new mess (21 Oct 2026) draws from its own row-hash names: at rate 0 and 0.5 every other raw file,
    every other members column and every key column but `mess` are identical, all four texts occur, and
    the draw is independent of the Male/M and Female/F spelling draws (a reused name would not be)."""
    cfg, members, body, care, _ = run(n=2_000, seed=7)
    exports = []
    for rate in (0, 0.5):
        cfg["export"]["gender_not_recorded"] = rate
        exports.append(export_raw(cfg, members, body, care))
    ex0, ex = exports
    for name in RAW_FILES:
        if name != "members.csv":
            pd.testing.assert_frame_equal(ex0.files[name], ex.files[name], obj=name)
    a, b = ex0.files["members.csv"], ex.files["members.csv"]
    pd.testing.assert_frame_equal(a.drop(columns="gender"), b.drop(columns="gender"))
    k0, k = ex0.key, ex.key
    pd.testing.assert_frame_equal(k0.drop(columns="mess"), k.drop(columns="mess"))
    differs = k0["mess"] != k["mess"]
    assert set(k.loc[differs, "file"]) == {"members.csv"}
    unrecorded = keyed(ex, "members.csv")["mess"].str.contains("gender_not_recorded")
    assert set(b.loc[unrecorded, "gender"]) == {"", "Other", "Not specified", "Prefer not to say"}
    # Independent of the Male/M and Female/F draws: about half of each spelling is replaced.
    share = unrecorded.groupby(a["gender"]).mean()
    assert set(share.index) == {"Male", "M", "Female", "F"} and share.between(0.4, 0.6).all(), share


def test_an_ifcc_hba1c_below_the_floor_is_expected_dropped():
    """Found at 170,000 members (22 Oct 2026): a true HbA1c near 3.9% prints as 19 mmol/mol, below the adapter's
    floor of 20, so the answer key must expect the adapter's ambiguous_unit drop, not a conversion."""
    from akosmd_risk.synth.export import HBA1C_MMOL_MOL_FLOOR, ifcc_below_floor
    text = np.array(["19", "20", "41", "5.6"], dtype=object)
    ifcc = np.array([True, True, True, False])
    assert ifcc_below_floor(text, ifcc).tolist() == [True, False, False, False]
    assert HBA1C_MMOL_MOL_FLOOR == 20
