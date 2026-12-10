"""Step 3c: lab_reports.csv to the canonical lab_results table (design section 3)."""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.adapters.akosmd_v0.labs import adapt_labs, ifcc_to_ngsp
from akosmd_risk.adapters.base import local_to_utc
from akosmd_risk.adapters.akosmd_v0.members import adapt_members
from akosmd_risk.adapters.akosmd_v0.reference import load_cities, load_settings, load_test_names
from akosmd_risk.schema import LOINC, validate

from helpers import canonical_with, expected_disposition, key_for, raw_table, read

IST = "Asia/Kolkata"
MEMBERS_FULL = pd.DataFrame({
    "member_id": pd.Series(["AK1"], dtype="str"), "birth_date": [pd.Timestamp("1990-01-01", tz="UTC")],
    "sex": pd.Series(["M"], dtype="str"), "corporate_client": pd.Series(["CL01"], dtype="str"),
    "city": pd.Series(["Pune"], dtype="str"), "fam_hx_diabetes": pd.Series([True], dtype="boolean"),
    "fam_hx_hypertension": pd.Series([False], dtype="boolean"), "enrolled_at": [pd.Timestamp("2022-01-01", tz="UTC")],
    "left_at": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]")})
MEMBERS = MEMBERS_FULL


def row(**changes):
    base = {"report_id": "LR1", "mem_ref": "AK1", "lab_partner": "LabPartner-A", "test_name": "HbA1c",
            "result": "5.8", "unit": "%", "ref_range": "4.0-5.6", "collected_at": "24-06-2024 10:34",
            "reported_at": "26-06-2024 02:36", "report_status": "final"}
    return {**base, **changes}


def adapt(rows, tests=frozenset()):
    return adapt_labs(raw_table(rows), load_settings(), load_test_names(), MEMBERS, set(tests))


# ---------------------------------------------------------------- one test per rule

def test_a_clean_row():
    labs, log, _ = adapt([row()])
    r = labs.iloc[0]
    assert log.kept.all() and r["loinc"] == LOINC["hba1c"] and r["value"] == 5.8 and r["unit"] == "%"
    assert r["test"] == "HbA1c" and r["lab_partner"] == "LabPartner-A"
    assert r["event_time"] == pd.Timestamp("2024-06-24 10:34", tz=IST).tz_convert("UTC")
    assert r["available_time"] == pd.Timestamp("2024-06-26 02:36", tz=IST).tz_convert("UTC")


@pytest.mark.parametrize("name, code", [("GLYCOSYLATED HB", "hba1c"), (" hba1c ", "hba1c"), ("FBS", "fpg"),
                                        ("Glucose - Fasting", "fpg"), ("CREATININE", "creatinine"),
                                        ("Cholesterol - Total", "total_chol")])
def test_test_names_map_to_loinc(name, code):
    unit = {"hba1c": "%"}.get(code, "mg/dL")
    value = {"hba1c": "5.8", "fpg": "98", "creatinine": "0.9", "total_chol": "180"}[code]
    labs, _, _ = adapt([row(test_name=name, unit=unit, result=value)])
    assert labs.iloc[0]["loinc"] == LOINC[code]


def test_unknown_test_name_is_dropped_and_reported():
    labs, log, unknown = adapt([row(test_name="Vitamin B12")])
    assert len(labs) == 0 and log.reason.tolist() == ["unknown_test"] and unknown["test name"] == {"Vitamin B12": 1}


@pytest.mark.parametrize("text, value", [("5.8 H", 5.8), ("3.9 L", 3.9), (" 6.1 ", 6.1)])
def test_flags_are_removed(text, value):
    labs, log, _ = adapt([row(result=text)])
    assert labs.iloc[0]["value"] == value


@pytest.mark.parametrize("text", ["Hemolysed", "QNS", "Clotted", "NA", ""])
def test_rejected_specimens_are_dropped(text):
    labs, log, _ = adapt([row(result=text)])
    assert len(labs) == 0 and log.reason.tolist() == ["specimen_rejected"]


def test_hba1c_in_mmol_per_mol_is_converted():
    labs, log, _ = adapt([row(result="40", unit="mmol/mol")])
    assert labs.iloc[0]["value"] == pytest.approx(40 / 10.929 + 2.15) and labs.iloc[0]["unit"] == "%"
    assert ifcc_to_ngsp(48) == pytest.approx(6.54, abs=0.01), "48 mmol/mol is the 6.5% diabetes threshold"
    assert "converted_unit" in log.notes[0]


def test_glucose_in_mmol_per_litre_is_converted():
    labs, log, _ = adapt([row(test_name="FBS", result="5.4", unit="mmol/L")])
    assert labs.iloc[0]["value"] == pytest.approx(5.4 * 18.016) and labs.iloc[0]["unit"] == "mg/dL"


@pytest.mark.parametrize("value, reason", [("40", ""), ("40.1", "ambiguous_unit"), ("98", "ambiguous_unit"),
                                           ("120", "ambiguous_unit")])
def test_a_glucose_stated_in_mmol_per_litre_above_40_is_ambiguous(value, reason):
    """D19c: \"98 mmol/L\" is really 98 mg/dL; converted it would be 1,766 mg/dL and pass the 2,000 limit."""
    _, log, _ = adapt([row(test_name="FBS", result=value, unit="mmol/L")])
    assert log.reason.tolist() == [reason]


def test_an_amended_original_above_the_mmol_ceiling_leaves_its_amendment_alone():
    """The dropped original takes no part in the version rules: the amendment is the only version."""
    labs, log, _ = adapt([row(test_name="FBS", result="98", unit="mmol/L"),
                          row(test_name="FBS", result="5.4", unit="mmol/L", reported_at="30-06-2024 11:00",
                              report_status="amended")])
    assert log.reason.tolist() == ["ambiguous_unit", ""]
    assert len(labs) == 1 and labs.iloc[0]["value"] == pytest.approx(5.4 * 18.016)


def test_the_mmol_ceiling_is_the_signed_off_40():
    assert load_settings()["glucose_mmol_l_ceiling"] == 40


def fbs(result, day, lab="LabPartner-C"):
    return row(test_name="FBS", unit="mg/dL", result=result, lab_partner=lab, collected_at=f"{day:02d}-03-2024 09:00",
               reported_at=f"{day:02d}-03-2024 18:00", report_id=f"LR{day}")


def test_glucose_below_the_floor_is_mmol_in_a_lab_month_that_reports_mmol():
    """Guide 11.6: a lab reporting mmol/L without saying so, for a stretch of time."""
    rows = [fbs(v, d + 1) for d, v in enumerate(["6.4", "5.1", "7.0", "4.9", "98"])]
    labs, log, _ = adapt(rows)
    assert labs["value"].tolist() == pytest.approx([6.4 * 18.016, 5.1 * 18.016, 7.0 * 18.016, 4.9 * 18.016, 98.0])
    assert log.notes.tolist() == ["assumed_mmol"] * 4 + [""]


def test_too_few_results_cannot_show_a_lab_reports_mmol():
    labs, log, _ = adapt([fbs("6.4", 1), fbs("5.1", 2)])
    assert len(labs) == 0 and log.reason.tolist() == ["ambiguous_unit", "ambiguous_unit"]


def test_a_single_low_glucose_in_a_normal_lab_month_is_ambiguous():
    """Guide 6.3: never guess a unit from one row. A 92 typed as 29 must not become 522 mg/dL."""
    labs, log, _ = adapt([fbs("29", 1), fbs("98", 2), fbs("104", 3), fbs("6.2", 4, lab="LabPartner-A")])
    assert labs["value"].tolist() == [98.0, 104.0]
    assert log.reason.tolist() == ["ambiguous_unit", "", "", "ambiguous_unit"]


@pytest.mark.parametrize("text", ["<5", "> 600"])
def test_censored_results_are_dropped_with_their_own_reason(text):
    labs, log, _ = adapt([row(result=text)])
    assert len(labs) == 0 and log.reason.tolist() == ["censored_value"]


def test_the_same_result_sent_again_later_is_a_duplicate_and_the_earliest_is_kept():
    labs, log, _ = adapt([row(reported_at="27-06-2024 10:00"), row(result="5.8 H", reported_at="26-06-2024 02:36")])
    assert log.reason.tolist() == ["duplicate", ""]
    assert labs.iloc[0]["available_time"] == pd.Timestamp("2024-06-26 02:36", tz=IST).tz_convert("UTC")


def test_a_copy_of_a_rejected_specimen_is_logged_as_a_duplicate():
    """Rule order: duplicates come before the result-text rules."""
    _, log, _ = adapt([row(result="Hemolysed"), row(result="Hemolysed")])
    assert log.reason.tolist() == ["specimen_rejected", "duplicate"]


@pytest.mark.parametrize("test, unit", [("HbA1c", "mg/dL"), ("FBS", "g/L"), ("CREATININE", "umol/L")])
def test_unknown_units_are_dropped(test, unit):
    labs, log, _ = adapt([row(test_name=test, unit=unit, result="90")])
    assert len(labs) == 0 and log.reason.tolist() == ["unknown_unit"]


@pytest.mark.parametrize("test, unit, value", [("HbA1c", "%", "58"), ("FBS", "mg/dL", "2500"), ("CREATININE", "mg/dL", "45")])
def test_impossible_values_are_dropped(test, unit, value):
    labs, log, _ = adapt([row(test_name=test, unit=unit, result=value)])
    assert len(labs) == 0 and log.reason.tolist() == ["implausible_value"]


def test_identical_rows_keep_the_first():
    labs, log, _ = adapt([row(), row(), row(result="Hemolysed", collected_at="01-07-2024 09:00")])
    assert len(labs) == 1 and log.reason.tolist() == ["", "duplicate", "specimen_rejected"]


def test_an_amended_report_keeps_both_versions():
    """Guide 6.7: before the amendment a prediction must see the original value."""
    labs, log, _ = adapt([row(result="8.5"), row(result="5.8", reported_at="30-06-2024 11:00", report_status="amended")])
    assert labs["value"].tolist() == [8.5, 5.8]
    assert labs["event_time"].nunique() == 1 and labs["available_time"].is_monotonic_increasing
    assert log.notes.tolist() == ["earlier_version", "amendment"]
    assert labs[["member_id", "loinc", "event_time"]].drop_duplicates().shape[0] == 1, "versions share the sample's key"
    assert validate(canonical_with(members=MEMBERS_FULL, lab_results=labs)) == []


def test_unreadable_times_are_dropped():
    labs, log, _ = adapt([row(collected_at="2024-06-24 10:34")])
    assert len(labs) == 0 and log.reason.tolist() == ["unparseable_time"]


def test_rows_of_test_accounts_and_unknown_members_are_dropped():
    labs, log, _ = adapt([row(mem_ref="TEST0001"), row(mem_ref="AK9")], tests={"TEST0001"})
    assert len(labs) == 0 and log.reason.tolist() == ["test_account", "unknown_member"]


# ---------------------------------------------------------------- against the synthetic export

@pytest.fixture(scope="module")
def adapted(synthetic):
    raw_m = read(synthetic, "members.csv")
    members, m_log, _ = adapt_members(raw_m, load_settings(), load_cities())
    tests = set(raw_m.loc[m_log.reason == "test_account", "mem_ref"])
    raw = read(synthetic, "lab_reports.csv")
    labs, log, unknown = adapt_labs(raw, load_settings(), load_test_names(), members, tests)
    return members, labs, log, unknown, raw


def test_labs_reconcile_with_the_answer_key(synthetic, adapted):
    members, labs, log, unknown, raw = adapted
    key = key_for(synthetic, "lab_reports.csv")
    got = pd.Series(log.reason).replace("", "used")
    disagree = got.to_numpy() != expected_disposition(key).to_numpy()
    assert not disagree.any(), pd.concat([key[disagree], got[disagree].rename("got")], axis=1).head()
    assert all(not v for v in unknown.values()), unknown
    assert len(labs) + (~log.kept).sum() == len(raw), "rows in = rows used + rows dropped"
    assert validate(canonical_with(members=members, lab_results=labs)) == []
    # The log's notes say exactly which rows the key says need a unit fix or are earlier versions.
    notes = pd.Series(log.notes)
    converted = notes.str.contains("converted_unit|assumed_mmol").to_numpy() & log.kept
    key_fix = key["mess"].str.contains("fpg_mmol|hba1c_ifcc").to_numpy() & log.kept
    assert (converted == key_fix).all()
    assert ((notes.str.contains("earlier_version").to_numpy() & log.kept)
            == (key["expect"] == "superseded:amended").to_numpy()).all()


def test_lab_values_match_the_clean_values(synthetic, adapted):
    """Used rows carry the clean value, within the rounding printed (and of any unit conversion)."""
    _, labs, log, _, raw = adapted
    key = key_for(synthetic, "lab_reports.csv")
    used = log.kept & (key["src_table"] == "labs").to_numpy() & ~key["expect"].str.startswith("superseded").to_numpy()
    clean = synthetic["care"].labs.iloc[key.loc[used, "src_row"].to_numpy()]
    rows = np.flatnonzero(log.kept)                       # labs rows are in raw order of the kept lines
    pos = np.searchsorted(rows, np.flatnonzero(used))
    got = labs.iloc[pos]
    tolerance = clean["test"].map({"hba1c": 0.06, "fpg": 1.0, "creatinine": 0.006, "total_chol": 0.51}).to_numpy()
    assert (np.abs(got["value"].to_numpy() - clean["value"].to_numpy()) <= tolerance).all()
    assert (got["event_time"].to_numpy() == clean["collected_at"].dt.floor("min").to_numpy()).all()
    # Earlier versions carry a swapped value, but never a unit misread (that would be 18 times off).
    earlier = log.kept & (key["expect"] == "superseded:amended").to_numpy()
    e_src = synthetic["care"].labs.iloc[key.loc[earlier, "src_row"].to_numpy()]
    e_got = labs.iloc[np.searchsorted(rows, np.flatnonzero(earlier))]["value"].to_numpy()
    sugar = e_src["test"].isin(["hba1c", "fpg"]).to_numpy()                 # where unit misreads happen
    e_clean, e_got = e_src["value"].to_numpy()[sugar], e_got[sugar]
    assert len(e_got) > 0 and (np.abs(np.log(e_got / e_clean)) < np.log(10)).all()
    assumed = pd.Series(log.notes).str.contains("assumed_mmol").to_numpy()[used]
    plain = ~key.loc[used, "mess"].str.contains("amendment").to_numpy() & ~assumed
    assert (got["available_time"].to_numpy()[plain] == clean["reported_at"].dt.floor("min").to_numpy()[plain]).all()
    # Values converted by the lab-month rule become usable only when the month's results are in.
    delayed = got["available_time"].to_numpy()[assumed] >= clean["reported_at"].dt.floor("min").to_numpy()[assumed]
    assert assumed.sum() > 0 and delayed.all()


# ---------------------------------------------------------------- review fixes (step 3c)

def mmol_month(extra=()):
    """Five glucose results from one lab in March 2024, all in mmol/L but labelled mg/dL."""
    return [fbs(v, d + 1) for d, v in enumerate(["6.4", "5.1", "7.0", "4.9", "5.5"])] + list(extra)


def test_converted_values_become_usable_only_when_the_month_is_in():
    """No look-ahead: the unit is known only once the lab-month's results are reported."""
    labs, log, _ = adapt(mmol_month())
    last_report = pd.Timestamp("2024-03-05 18:00", tz=IST).tz_convert("UTC")
    assert (labs["available_time"] == last_report).all()


def test_an_original_that_could_never_be_seen_is_dropped():
    """In a converted month the original and its amendment become usable together."""
    labs, log, _ = adapt(mmol_month([fbs("6.9", 1) | {"report_status": "amended", "reported_at": "03-03-2024 10:00"}]))
    assert log.reason.tolist()[0] == "superseded_before_visible" and len(labs) == 5


def test_a_chain_of_amendments_keeps_every_version():
    labs, log, _ = adapt([row(result="8.5"), row(result="5.8", reported_at="30-06-2024 11:00", report_status="amended"),
                          row(result="8.5", reported_at="05-07-2024 11:00", report_status="amended")])
    assert log.kept.all() and labs["value"].tolist() == [8.5, 5.8, 8.5]


def test_a_final_report_released_after_an_amendment_is_dropped_and_the_amendment_seen_before_stays():
    """The order breaks when the final report arrives (30 June); the amendment was usable from 25 June."""
    labs, log, _ = adapt([row(result="8.5", reported_at="30-06-2024 11:00"),
                          row(result="5.8", reported_at="25-06-2024 11:00", report_status="amended")])
    assert log.reason.tolist() == ["conflicting_result", ""] and labs["value"].tolist() == [5.8]


def test_two_final_reports_released_together_with_different_values_drop_the_sample():
    labs, log, _ = adapt([row(result="5.8"), row(result="6.1")])
    assert len(labs) == 0 and log.reason.tolist() == ["conflicting_result", "conflicting_result"]


def test_a_report_released_before_collection_is_dropped():
    _, log, _ = adapt([row(reported_at="23-06-2024 10:00")])
    assert log.reason.tolist() == ["time_order"]


def test_any_row_index_works():
    raw = raw_table([row(), row(test_name="FBS", unit="mg/dL", result="98")])
    raw.index = [10, 11]
    labs, log, _ = adapt_labs(raw, load_settings(), load_test_names(), MEMBERS, set())
    assert log.kept.all() and labs["value"].tolist() == [5.8, 98.0]


def test_a_low_glucose_with_an_unreadable_time_is_an_unreadable_time():
    _, log, _ = adapt(mmol_month([fbs("6.0", 9) | {"collected_at": "2024-03-09 09:00"}]))
    assert log.reason.tolist()[-1] == "unparseable_time"


def test_lab_months_are_indian_calendar_months():
    """03:00 on 1 April in India is still 31 March in UTC; it belongs to April here."""
    early_april = fbs("6.2", 1) | {"collected_at": "01-04-2024 03:00", "reported_at": "01-04-2024 18:00"}
    _, log, _ = adapt(mmol_month([early_april]))
    assert log.reason.tolist()[-1] == "ambiguous_unit", "alone in April, so its unit cannot be judged"


def test_boundaries_30_is_not_below_and_half_is_not_most():
    labs, log, _ = adapt([fbs("30", 1, lab="LabPartner-B")])
    assert log.kept.all() and labs["value"].tolist() == [30.0]
    half = [fbs(v, d + 1) for d, v in enumerate(["6.4", "5.1", "7.0", "98", "104", "91"])]
    _, log, _ = adapt(half)
    assert log.reason.tolist()[:3] == ["ambiguous_unit"] * 3



def test_in_a_mmol_month_glucose_just_above_the_floor_is_ambiguous():
    """38 could be a low reading in mg/dL or 685 mg/dL written in mmol/L (decision 14 Oct 2026)."""
    labs, log, _ = adapt(mmol_month([fbs("38", 9), fbs("98", 10)]))
    assert log.reason.tolist()[-2:] == ["ambiguous_unit", ""]


def test_in_a_normal_month_a_low_glucose_above_the_floor_is_kept_as_mg_dl():
    labs, log, _ = adapt([fbs("38", 1, lab="LabPartner-B"), fbs("98", 2, lab="LabPartner-B")])
    assert log.kept.all() and labs["value"].tolist() == [38.0, 98.0]



@pytest.mark.parametrize("value, reason", [("29.9", ""), ("30", "ambiguous_unit"), ("45", "ambiguous_unit"),
                                           ("45.1", "")])
def test_the_ambiguous_band_in_a_mmol_month_is_30_to_45_inclusive(value, reason):
    """29.9 is converted as mmol/L, 30 and 45 are ambiguous, 45.1 is kept as mg/dL."""
    _, log = adapt(mmol_month([fbs(value, 9)]))[:2]
    assert log.reason.tolist()[-1] == reason



# ---------------------------------------------------------------- version order (fix before step 5b)

def normal_month(extra=()):
    """Glucose results from one lab in March 2024, all in mg/dL."""
    return [fbs(v, d + 1, lab="LabPartner-B") for d, v in enumerate(["98", "104", "91", "88", "101"])] + list(extra)


def early(value):
    """A glucose collected and reported on 2 March, before the month's last report (5 March)."""
    return fbs(value, 9, lab="LabPartner-B") | {"collected_at": "02-03-2024 08:00", "reported_at": "02-03-2024 12:00"}


def test_a_low_glucose_kept_as_mg_dl_waits_for_its_month():
    """No look-ahead: whether 38 is kept depends on the month's verdict, known when the month is in."""
    labs, log, _ = adapt(normal_month([early("38")]))
    last_report = pd.Timestamp("2024-03-05 18:00", tz=IST).tz_convert("UTC")
    assert log.reason.tolist()[-1] == "" and labs.iloc[-1]["available_time"] == last_report


@pytest.mark.parametrize("value, waits", [("45", True), ("45.1", False)])
def test_only_values_up_to_45_wait_for_their_month(value, waits):
    labs, _, _ = adapt(normal_month([early(value)]))
    own = pd.Timestamp("2024-03-02 12:00", tz=IST).tz_convert("UTC")
    month_end = pd.Timestamp("2024-03-05 18:00", tz=IST).tz_convert("UTC")
    assert labs.iloc[-1]["available_time"] == (month_end if waits else own)


def test_a_wrong_value_waiting_for_its_month_is_never_seen_after_its_correction():
    """93 printed as 39, corrected 3 days later: by the time 39 could be used, 93 already was."""
    wrong = fbs("39", 9, lab="LabPartner-B") | {"reported_at": "09-03-2024 18:00"}
    right = fbs("93", 9, lab="LabPartner-B") | {"reported_at": "12-03-2024 18:00", "report_status": "amended"}
    labs, log, _ = adapt(normal_month([wrong, right]))
    assert log.reason.tolist()[-2:] == ["superseded_before_visible", ""]


def test_a_converted_original_corrected_in_mg_dl_is_never_seen():
    """A mmol value waiting for its month, corrected by a mg/dL report released before the month is in."""
    right = fbs("92", 1) | {"reported_at": "02-03-2024 18:00", "report_status": "amended", "unit": "mg/dL"}
    labs, log, _ = adapt(mmol_month([right]))
    assert log.reason.tolist()[0] == "superseded_before_visible" and log.reason.tolist()[-1] == ""


def test_kept_versions_become_available_in_release_order(synthetic):
    raw_m = read(synthetic, "members.csv")
    members, m_log, _ = adapt_members(raw_m, load_settings(), load_cities())
    raw = read(synthetic, "lab_reports.csv")
    labs, log, _ = adapt_labs(raw, load_settings(), load_test_names(), members, set())
    released = local_to_utc(raw["reported_at"].str.strip(), "%d-%m-%Y %H:%M")[log.kept].reset_index(drop=True)
    labs = labs.assign(released=released)
    for _, g in labs.groupby(["member_id", "loinc", "event_time"]):
        if len(g) > 1:
            g = g.sort_values("released")
            assert g["available_time"].is_monotonic_increasing and g["available_time"].is_unique


# ---------------------------------------------------------------- the outside review, judged (16 Oct 2026)

@pytest.mark.parametrize("text", ["5.8 %", "98 mg/dl", "1.23 (H)", "5.8H", "5,8", "Negative"])
def test_an_unreadable_result_is_not_called_a_rejected_specimen_and_is_reported(text):
    labs, log, unknown = adapt([row(result=text)])
    assert len(labs) == 0 and log.reason.tolist() == ["unreadable_result"] and unknown["result text"] == {text: 1}


@pytest.mark.parametrize("text", ["haemolysed", "Lipemic", "Insufficient sample"])
def test_listed_rejection_texts_in_any_case_are_rejected_specimens(text):
    labs, log, unknown = adapt([row(result=text)])
    assert log.reason.tolist() == ["specimen_rejected"] and unknown["result text"] == {}


@pytest.mark.parametrize("result, reason", [("5.8", "ambiguous_unit"), ("19.9", "ambiguous_unit"), ("20", ""), ("48", "")])
def test_an_hba1c_in_mmol_mol_below_20_is_a_mislabelled_percent(result, reason):
    """The user's decision of 16 Oct 2026, the mirror of D19c: 8.0 "mmol/mol" would become 2.9%, a falsely normal
    result. 20 mmol/mol (about 4.0%) is the lowest real IFCC value kept."""
    labs, log, _ = adapt([row(result=result, unit="mmol/mol")])
    assert log.reason.tolist() == [reason]
    if not reason:
        assert labs["value"].iloc[0] == pytest.approx(ifcc_to_ngsp(float(result)))


def test_unknown_units_and_statuses_are_reported():
    labs, log, unknown = adapt([row(unit="mg/dl", test_name="Serum Creatinine", result="0.9"),
                                row(report_status="Corrected", collected_at="25-06-2024 10:34")])
    assert unknown["unit"] == {"Serum Creatinine: mg/dl": 1} and unknown["report status"] == {"corrected": 1}
    assert log.reason.tolist() == ["unknown_unit", ""]


def test_an_unknown_status_is_reported_even_when_its_reading_drops_the_row():
    """A "corrected" report read as final, released with the original, makes the sample untrustworthy:
    the status caused the drop, so it must still be reported."""
    labs, log, unknown = adapt([row(result="8.5"), row(result="5.8", report_status="Corrected")])
    assert log.reason.tolist() == ["conflicting_result", "conflicting_result"]
    assert unknown["report status"] == {"corrected": 1}


# ---------------------------------------------------------------- second-pass outside review (16 Oct 2026)

def test_an_amendment_chain_returning_to_an_earlier_value_keeps_every_version():
    """Final 8.5, amended 5.8, amended 6.2, amended 5.8: the last 5.8 corrects the 6.2, so it is a
    version of its own (it used to be dropped as a duplicate, leaving 6.2 as the latest)."""
    labs, log, _ = adapt([row(result="8.5"), row(result="5.8", reported_at="30-06-2024 11:00", report_status="amended"),
                          row(result="6.2", reported_at="02-07-2024 11:00", report_status="amended"),
                          row(result="5.8", reported_at="05-07-2024 11:00", report_status="amended")])
    assert log.kept.all() and labs["value"].tolist() == [8.5, 5.8, 6.2, 5.8]
    latest = labs.loc[labs["available_time"].idxmax(), "value"]
    assert latest == 5.8


def test_a_resend_inside_an_amendment_chain_is_still_a_duplicate():
    """Guide 6.7: identical content re-sent with no other version in between is one report."""
    _, log, _ = adapt([row(result="8.5"), row(result="8.5", reported_at="27-06-2024 11:00"),
                       row(result="5.8", reported_at="30-06-2024 11:00", report_status="amended"),
                       row(result="5.8", reported_at="01-07-2024 11:00", report_status="amended")])
    assert log.reason.tolist() == ["", "duplicate", "", "duplicate"]


def test_an_impossible_copy_does_not_cost_the_good_copy():
    """A copy released before collection used to win as the earliest, then fall to time_order, and
    the good copy was dropped as its duplicate: the sample was lost."""
    labs, log, _ = adapt([row(reported_at="23-06-2024 10:00"), row()])
    assert log.reason.tolist() == ["duplicate", ""] and len(labs) == 1
    assert labs.iloc[0]["available_time"] == pd.Timestamp("2024-06-26 02:36", tz=IST).tz_convert("UTC")


LEFT_30_JUNE = MEMBERS.assign(left_at=pd.Series([pd.Timestamp("2024-06-30 23:59:59", tz=IST).tz_convert("UTC")],
                                                dtype="datetime64[ns, UTC]"))


def test_a_sample_collected_after_leaving_or_before_birth_is_dropped():
    raw = raw_table([row(collected_at="01-07-2024 10:00", reported_at="02-07-2024 10:00"),
                     row(collected_at="01-01-1985 10:00", reported_at="02-01-1985 10:00")])
    labs, log, _ = adapt_labs(raw, load_settings(), load_test_names(), LEFT_30_JUNE, set())
    assert log.reason.tolist() == ["after_leaving", "before_birth"] and len(labs) == 0


def test_a_sample_collected_before_leaving_but_reported_after_is_kept():
    """The canonical rule: event_time decides (Phase 1)."""
    raw = raw_table([row(collected_at="30-06-2024 10:00", reported_at="03-07-2024 10:00")])
    labs, log, _ = adapt_labs(raw, load_settings(), load_test_names(), LEFT_30_JUNE, set())
    assert log.kept.all()
    assert validate(canonical_with(members=LEFT_30_JUNE, lab_results=labs)) == []


def test_samples_after_leaving_do_not_vote_in_their_lab_month():
    """Four low glucose values after leaving would otherwise make a lone low value look like mmol/L."""
    leaver = MEMBERS.assign(left_at=pd.Series([pd.Timestamp("2024-03-02 23:59:59", tz=IST).tz_convert("UTC")],
                                              dtype="datetime64[ns, UTC]"))
    raw = raw_table(mmol_month())
    labs, log, _ = adapt_labs(raw, load_settings(), load_test_names(), leaver, set())
    assert log.reason.tolist() == ["ambiguous_unit", "ambiguous_unit"] + ["after_leaving"] * 3


def test_a_blank_lab_partner_is_null_and_valid():
    labs, log, _ = adapt([row(lab_partner=" ")])
    assert log.kept.all() and labs["lab_partner"].isna().all()
    assert validate(canonical_with(members=MEMBERS, lab_results=labs)) == []


def test_unknown_labs_are_not_pooled_into_one_lab_month():
    """Five low glucose values from blank partners say nothing about any one lab: each is ambiguous.
    A value from 30 to 45 from an unknown lab is kept as mg/dL, usable at its own release."""
    rows = [fbs(v, d + 1, lab="") for d, v in enumerate(["6.4", "5.1", "7.0", "4.9", "5.5"])]
    labs, log, _ = adapt(rows + [fbs("38", 9, lab="")])
    assert log.reason.tolist() == ["ambiguous_unit"] * 5 + [""]
    assert labs.iloc[0]["value"] == 38.0
    assert labs.iloc[0]["available_time"] == pd.Timestamp("2024-03-09 18:00", tz=IST).tz_convert("UTC")


def test_a_later_conflict_does_not_change_what_an_earlier_cut_saw():
    """Second-pass outside review, challenge C2: a conflict released on 28 June used to drop the
    whole sample, so the extract taken on 29 June hid a result an extract taken on 27 June showed.
    Now each cut of the raw rows by release time agrees with the full output as of that cut."""
    rows = [row(result="8.5", reported_at="26-06-2024 02:36"),
            row(result="5.8", reported_at="27-06-2024 10:00", report_status="amended"),
            row(result="6.0", reported_at="28-06-2024 10:00")]
    full, log, _ = adapt(rows)
    assert log.reason.tolist() == ["", "", "conflicting_result"]
    for k in (1, 2, 3):
        cut, _, _ = adapt(rows[:k])
        released_by = cut["available_time"].max()
        seen = full[full["available_time"] <= released_by].reset_index(drop=True)
        pd.testing.assert_frame_equal(cut, seen)
