"""Step 3b: members.csv to the canonical members table (design section 3)."""
import pandas as pd
import pytest

from akosmd_risk.adapters.akosmd_v0.members import adapt_members
from akosmd_risk.adapters.akosmd_v0.reference import load_cities, load_settings
from akosmd_risk.schema import validate

from helpers import canonical_with, expected_disposition, key_for, raw_table, read

IST = "Asia/Kolkata"


def row(**changes):
    base = {"mem_ref": "AK0000000001", "dob": "26/07/1989", "gender": "Male", "corporate_client": "CL01",
            "city": "Bengaluru", "fam_hx_dm": "Y", "fam_hx_htn": "N", "joined": "2022-02-12", "exit_date": ""}
    return {**base, **changes}


def adapt(rows):
    return adapt_members(raw_table(rows), load_settings(), load_cities())


# ---------------------------------------------------------------- one test per rule

def test_a_clean_row_becomes_a_valid_member():
    members, log, _ = adapt([row()])
    assert log.kept.all()
    m = members.iloc[0]
    assert m["member_id"] == "AK0000000001" and m["sex"] == "M" and m["city"] == "Bengaluru"
    assert m["birth_date"] == pd.Timestamp("1989-07-26", tz="UTC")
    assert bool(m["fam_hx_diabetes"]) is True and bool(m["fam_hx_hypertension"]) is False
    assert pd.isna(m["left_at"])


@pytest.mark.parametrize("raw, sex", [("Male", "M"), ("M", "M"), ("Female", "F"), ("F", "F"), (" female ", "F")])
def test_gender_spellings(raw, sex):
    members, _, _ = adapt([row(gender=raw)])
    assert members.iloc[0]["sex"] == sex


@pytest.mark.parametrize("raw", ["", "X", "Other", "O", "Transgender", "U", "Not specified", "Prefer not to say"])
def test_other_or_missing_gender_keeps_the_member_with_a_null_sex(raw):
    """Decided 16 Oct 2026: only M and F are sexes in the contract; anything else, blank included, is null
    and the member keeps their history. A non-blank value is counted for a person to look at."""
    members, log, unknown = adapt([row(gender=raw)])
    assert log.kept.all() and len(members) == 1 and pd.isna(members.iloc[0]["sex"])
    assert unknown["sex"] == ({raw: 1} if raw else {})
    assert validate(canonical_with(members=members)) == []


@pytest.mark.parametrize("genders", [["", "F"], ["Other", "F"], ["F", ""], ["F", "Other"]])
def test_a_row_with_a_recorded_sex_wins_over_one_without(genders):
    """Review of the missing-sex change: a blank or "Other" row must not hide an "F" row, in either order."""
    members, log, _ = adapt([row(gender=g) for g in genders])
    assert members["sex"].tolist() == ["F"]
    assert log.reason.tolist() == ["" if g == "F" else "duplicate" for g in genders]
    assert log.notes.tolist() == ["" if g == "F" else "conflict" for g in genders]


def test_two_recorded_sexes_keep_the_first_and_note_a_conflict():
    members, log, _ = adapt([row(gender="F"), row(gender="M")])
    assert members["sex"].tolist() == ["F"] and log.notes.tolist() == ["", "conflict"]


def test_unknown_sex_counts_only_kept_rows_and_m_f_spellings_are_not_counted():
    rows = [row(mem_ref="AK1", gender="Other"), row(mem_ref="AK2", gender="Other"), row(mem_ref="AK3", gender="F"),
            row(mem_ref="TEST0001", gender="Other"), row(mem_ref="AK4", gender="Other", dob="")]
    members, log, unknown = adapt(rows)
    assert unknown["sex"] == {"Other": 2}
    assert members["sex"].isna().tolist() == [True, True, False]


def test_blank_family_history_is_unknown_not_no():
    members, _, _ = adapt([row(fam_hx_dm="", fam_hx_htn="N")])
    assert pd.isna(members.iloc[0]["fam_hx_diabetes"]) and bool(members.iloc[0]["fam_hx_hypertension"]) is False


@pytest.mark.parametrize("raw, city", [("Bangalore", "Bengaluru"), ("BANGALORE", "Bengaluru"), ("Bengaluru ", "Bengaluru"),
                                       ("Gurugram", "Delhi NCR"), ("Noida", "Delhi NCR"), ("Bombay", "Mumbai"),
                                       ("Madras", "Chennai"), ("Secunderabad", "Hyderabad")])
def test_city_spellings_are_mapped(raw, city):
    members, log, unknown = adapt([row(city=raw)])
    assert members.iloc[0]["city"] == city and unknown["city"] == {}
    assert log.notes.tolist() == ["city_name"], "every changed spelling is noted"


def test_unknown_city_is_kept_as_written_and_reported():
    members, log, unknown = adapt([row(city="Kochi")])
    assert members.iloc[0]["city"] == "Kochi" and unknown["city"] == {"Kochi": 1} and log.kept.all()


def test_joining_is_the_start_of_that_indian_day():
    members, _, _ = adapt([row(joined="2022-02-12")])
    assert members.iloc[0]["enrolled_at"] == pd.Timestamp("2022-02-12 00:00", tz=IST).tz_convert("UTC")


def test_exit_date_is_the_end_of_that_indian_day():
    """The last working day: events on that day must not look like events after leaving."""
    members, _, _ = adapt([row(exit_date="03/08/2022")])
    assert members.iloc[0]["left_at"] == pd.Timestamp("2022-08-03 23:59:59", tz=IST).tz_convert("UTC")


def test_test_accounts_are_dropped():
    members, log, _ = adapt([row(), row(mem_ref="TEST0001")])
    assert list(members["member_id"]) == ["AK0000000001"] and log.reason.tolist() == ["", "test_account"]


def test_a_repeated_reference_keeps_the_first_row_and_notes_a_conflict():
    members, log, _ = adapt([row(), row(city="Pune"), row()])
    assert len(members) == 1 and members.iloc[0]["city"] == "Bengaluru"
    assert log.reason.tolist() == ["", "duplicate", "duplicate"]
    assert log.notes.tolist() == ["", "conflict", ""], "only a disagreeing copy is a conflict"


def test_a_broken_first_row_does_not_cost_the_member():
    members, log, _ = adapt([row(dob="not a date"), row()])
    assert len(members) == 1 and log.reason.tolist() == ["unparseable_time", ""]


@pytest.mark.parametrize("field", ["mem_ref", "corporate_client", "dob", "joined"])
def test_missing_required_fields_are_dropped(field):
    members, log, _ = adapt([row(**{field: ""})])
    assert len(members) == 0 and log.reason.tolist() == ["missing_required"]


@pytest.mark.parametrize("changes", [{"dob": "01/01/2023"}, {"exit_date": "01/01/2022"}])
def test_impossible_date_order_is_dropped(changes):
    members, log, _ = adapt([row(**changes)])
    assert len(members) == 0 and log.reason.tolist() == ["bad_dates"]


def test_odd_family_history_values_are_unknown_and_reported():
    members, log, unknown = adapt([row(fam_hx_dm="Yes")])
    assert pd.isna(members.iloc[0]["fam_hx_diabetes"]) and unknown["family_history"] == {"YES": 1}


def test_a_test_account_that_repeats_is_still_a_test_account():
    _, log, _ = adapt([row(mem_ref="TEST0001"), row(mem_ref="TEST0001")])
    assert log.reason.tolist() == ["test_account", "test_account"]


@pytest.mark.parametrize("field, value", [("dob", "1989-07-26"), ("joined", "12/02/2022"), ("exit_date", "2022-08-03")])
def test_unreadable_dates_are_dropped(field, value):
    members, log, _ = adapt([row(**{field: value})])
    assert len(members) == 0 and log.reason.tolist() == ["unparseable_time"]


def test_output_passes_the_phase_1_contract():
    members, _, _ = adapt([row(), row(mem_ref="AK2", gender="F", city="Gurugram", fam_hx_dm="", exit_date="01/01/2024"),
                           row(mem_ref="TEST0001")])
    assert validate(canonical_with(members=members)) == []


# ---------------------------------------------------------------- against the synthetic export

def test_members_reconcile_with_the_answer_key(synthetic):
    raw = read(synthetic, "members.csv")
    members, log, unknown = adapt_members(raw, load_settings(), load_cities())
    key = key_for(synthetic, "members.csv")
    got = pd.Series(log.reason).replace("", "used")
    assert (got.to_numpy() == expected_disposition(key).to_numpy()).all()
    assert unknown["city"] == {} and unknown["family_history"] == {}, "every planted spelling is in the reference tables"
    planted = raw["gender"].str.strip()[key["mess"].str.contains("gender_not_recorded").to_numpy() & log.kept]
    assert unknown["sex"] == planted[planted != ""].value_counts().to_dict(), "unrecorded sexes are counted"
    fixed_city = (key["expect"] == "fix:city_name").to_numpy()
    noted = pd.Series(log.notes).str.contains("city_name").to_numpy()
    assert (fixed_city == noted).all(), "the log notes exactly the city spellings the key says to fix"
    assert len(members) + (~log.kept).sum() == len(raw), "rows in = rows used + rows dropped"
    assert validate(canonical_with(members=members)) == []


def test_member_values_match_the_hidden_truth(synthetic):
    raw = read(synthetic, "members.csv")
    members, _, _ = adapt_members(raw, load_settings(), load_cities())
    truth = synthetic["export"].truth["members.csv"].set_index("mem_ref")
    t = truth.loc[members["member_id"]]
    m = members.set_index("member_id")
    assert (m["birth_date"].to_numpy() == t["birth_date"].to_numpy()).all()
    key = key_for(synthetic, "members.csv").set_index(raw["mem_ref"].str.strip())
    unrecorded = key.loc[members["member_id"], "mess"].str.contains("gender_not_recorded").to_numpy()
    assert unrecorded.sum() > 0 and m["sex"].isna().to_numpy().tolist() == unrecorded.tolist()
    assert (m["sex"].to_numpy()[~unrecorded] == t["sex"].to_numpy()[~unrecorded]).all()
    assert (m["city"].to_numpy() == t["city"].to_numpy()).all()
    assert (m["corporate_client"].to_numpy() == t["corporate_client"].to_numpy()).all()
    day = pd.Timedelta(days=1)
    joined, start = t["joined_at"].reset_index(drop=True), m["enrolled_at"].reset_index(drop=True)
    assert ((start <= joined) & (joined < start + day)).all(), "joined during the first Indian day"
    truly_left, left = t["left_at"].reset_index(drop=True), m["left_at"].reset_index(drop=True)
    assert (left.notna() == truly_left.notna()).all()
    has = left.notna()
    assert ((left[has] >= truly_left[has]) & (left[has] < truly_left[has] + day)).all(), "left during the last day"
    for col in ("fam_hx_diabetes", "fam_hx_hypertension"):
        shown = m[col].notna().to_numpy()
        assert (m[col].to_numpy()[shown].astype(bool) == t[col].to_numpy()[shown]).all(), col


# ---------------------------------------------------------------- second-pass outside review (16 Oct 2026)

def test_references_differing_only_in_spaces_are_one_member():
    """Rows are matched on the trimmed reference; the conflict lookup used the raw one and crashed."""
    members, log, _ = adapt([row(), row(mem_ref=" AK0000000001 ", city="Pune"), row(mem_ref="AK0000000001 ")])
    assert len(members) == 1 and members.iloc[0]["member_id"] == "AK0000000001"
    assert log.reason.tolist() == ["", "duplicate", "duplicate"]
    assert log.notes.tolist() == ["", "conflict", ""]


def test_a_birth_before_1900_is_a_bad_date_and_a_corrected_row_wins():
    """The contract's earliest birth date: 1890 typed for 1990 is dropped, so the corrected row is used."""
    members, log, _ = adapt([row(dob="26/07/1889"), row(dob="26/07/1989")])
    assert log.reason.tolist() == ["bad_dates", ""]
    assert members.iloc[0]["birth_date"] == pd.Timestamp("1989-07-26", tz="UTC")
    assert validate(canonical_with(members=members)) == []
    _, log, _ = adapt([row(dob="01/01/1900")])
    assert log.kept.all(), "1 January 1900 itself is allowed"
