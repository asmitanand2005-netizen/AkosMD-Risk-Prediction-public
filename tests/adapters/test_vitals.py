"""Step 3d: kiosk and home BP readings to the canonical vitals table (design section 3)."""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.adapters.akosmd_v0.members import adapt_members
from akosmd_risk.adapters.akosmd_v0.reference import load_cities, load_settings
from akosmd_risk.adapters.akosmd_v0.vitals import adapt_home, adapt_kiosk
from akosmd_risk.adapters.base import epoch_ms_to_utc
from akosmd_risk.schema import validate

from helpers import canonical_with, expected_disposition, key_for, raw_table, read

IST = "Asia/Kolkata"
MEMBERS = pd.DataFrame({
    "member_id": pd.Series(["AK1"], dtype="str"), "birth_date": [pd.Timestamp("1990-01-01", tz="UTC")],
    "sex": pd.Series(["M"], dtype="str"), "corporate_client": pd.Series(["CL01"], dtype="str"),
    "city": pd.Series(["Pune"], dtype="str"), "fam_hx_diabetes": pd.Series([True], dtype="boolean"),
    "fam_hx_hypertension": pd.Series([False], dtype="boolean"),
    "enrolled_at": [pd.Timestamp("2022-01-01", tz=IST).tz_convert("UTC")],
    "left_at": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]")})
MS = lambda text: str(int(pd.Timestamp(text, tz="UTC").value // 1_000_000))   # noqa: E731


def kiosk_row(**changes):
    base = {"kiosk_id": "KSK-001", "mem_ref": "AK1", "sys": "133", "dia": "85", "pulse": "81", "weight": "66.1",
            "height": "169", "measured_at": "2024-10-03T17:37:27+05:30", "synced_at": "2024-10-03T17:38:47+05:30"}
    return {**base, **changes}


def home_row(**changes):
    base = {"device_id": "DV1", "device_model": "Omron HEM-7120", "mem_ref": "AK1", "systolic": "125",
            "diastolic": "78", "pulse": "70", "entry_mode": "device", "reading_ts": MS("2024-02-23 15:58:50"),
            "uploaded_ts": MS("2024-02-23 16:17:29")}
    return {**base, **changes}


def kiosk(rows, tests=frozenset()):
    return adapt_kiosk(raw_table(rows), MEMBERS, set(tests))


def home(rows, tests=frozenset()):
    return adapt_home(raw_table(rows), load_settings(), MEMBERS, set(tests))


# ---------------------------------------------------------------- kiosk

def test_a_kiosk_reading_becomes_five_measures():
    v, log = kiosk([kiosk_row()])
    assert log.kept.all() and sorted(v["measure"]) == ["dbp", "height_cm", "pulse", "sbp", "weight_kg"]
    assert (v["device_type"] == "kiosk").all()
    sbp = v[v["measure"] == "sbp"].iloc[0]
    assert sbp["value"] == 133 and sbp["unit"] == "mm[Hg]"
    assert sbp["event_time"] == pd.Timestamp("2024-10-03 12:07:27", tz="UTC")
    assert sbp["available_time"] == pd.Timestamp("2024-10-03 12:08:47", tz="UTC")
    assert validate(canonical_with(members=MEMBERS, vitals=v)) == []


def test_blank_height_gives_no_height_row():
    v, log = kiosk([kiosk_row(height="")])
    assert "height_cm" not in set(v["measure"]) and len(v) == 4 and log.kept.all()


def test_an_impossible_weight_is_left_out_and_noted():
    v, log = kiosk([kiosk_row(weight="0")])
    assert "weight_kg" not in set(v["measure"]) and log.notes.tolist() == ["weight_kg_out_of_range"]


@pytest.mark.parametrize("s, d", [("0", "0"), ("85", "133"), ("300", "85"), ("133", "200"), ("120", "120"), ("", "80")])
def test_implausible_bp_drops_the_cuffs_measures_but_keeps_the_scales(s, d):
    """Guide 9.3; a cuff that got BP wrong cannot be trusted for pulse either, but weight and
    height come from the scale (decision 14 Oct 2026)."""
    v, log = kiosk([kiosk_row(sys=s, dia=d)])
    assert sorted(v["measure"]) == ["height_cm", "weight_kg"]
    assert log.kept.all() and log.notes.tolist() == ["bp_removed"]


def test_implausible_bp_with_no_weight_or_height_drops_the_visit():
    v, log = kiosk([kiosk_row(sys="0", dia="0", weight="", height="")])
    assert len(v) == 0 and log.reason.tolist() == ["implausible_bp"]


def test_280_is_still_plausible_and_281_is_not():
    v, log = kiosk([kiosk_row(sys="280"), kiosk_row(sys="281", measured_at="2024-10-04T09:00:00+05:30")])
    assert log.notes.tolist() == ["", "bp_removed"]
    assert (v["measure"] == "sbp").sum() == 1 and v.loc[v["measure"] == "sbp", "value"].tolist() == [280.0]


def test_a_kiosk_reading_synced_twice_keeps_the_earliest_sync():
    v, log = kiosk([kiosk_row(synced_at="2024-10-05T10:00:00+05:30"), kiosk_row()])
    assert log.reason.tolist() == ["duplicate", ""]
    assert (v["available_time"] == pd.Timestamp("2024-10-03 12:08:47", tz="UTC")).all()


def test_a_copy_of_a_bad_reading_is_logged_as_a_duplicate():
    _, log = kiosk([kiosk_row(sys="0", dia="0", weight="", height=""), kiosk_row(sys="0", dia="0", weight="", height="")])
    assert log.reason.tolist() == ["implausible_bp", "duplicate"]


def test_unreadable_kiosk_time_is_dropped():
    _, log = kiosk([kiosk_row(measured_at="03/10/2024 17:37")])
    assert log.reason.tolist() == ["unparseable_time"]


def test_a_kiosk_reading_synced_before_it_was_measured_is_dropped():
    _, log = kiosk([kiosk_row(synced_at="2024-10-03T17:00:00+05:30")])
    assert log.reason.tolist() == ["time_order"]


def test_test_accounts_and_unknown_members_are_dropped():
    _, log = kiosk([kiosk_row(mem_ref="TEST0001"), kiosk_row(mem_ref="AK9")], tests={"TEST0001"})
    assert log.reason.tolist() == ["test_account", "unknown_member"]


# ---------------------------------------------------------------- home BP

def test_a_home_reading_becomes_three_measures():
    v, log = home([home_row()])
    assert log.kept.all() and sorted(v["measure"]) == ["dbp", "pulse", "sbp"] and (v["device_type"] == "home_bp").all()
    assert (v["event_time"] == pd.Timestamp("2024-02-23 15:58:50", tz="UTC")).all()
    assert (v["available_time"] == pd.Timestamp("2024-02-23 16:17:29", tz="UTC")).all()


def test_a_device_clock_reset_to_2000_is_dropped():
    _, log = home([home_row(reading_ts=MS("2000-01-03 10:00"))])
    assert log.reason.tolist() == ["device_clock"]


def test_a_reading_timed_after_its_upload_is_dropped():
    _, log = home([home_row(reading_ts=MS("2024-02-24 10:00"))])
    assert log.reason.tolist() == ["device_clock"]


def test_a_late_upload_is_kept_and_seen_only_from_its_upload():
    """Guide 9.2 says flag, not drop; available_time is the upload, so it is never seen early."""
    v, log = home([home_row(uploaded_ts=MS("2024-02-27 09:00"))])
    assert log.kept.all() and log.notes.tolist() == ["late_upload"]
    assert (v["available_time"] == pd.Timestamp("2024-02-27 09:00", tz="UTC")).all()


def test_manual_entries_are_kept_and_noted():
    v, log = home([home_row(entry_mode="manual")])
    assert log.kept.all() and log.notes.tolist() == ["manual_entry"]
    assert (v["entry_mode"] == "manual").all()


@pytest.mark.parametrize("raw_mode, mode, note", [("device", "device", ""), (" Manual ", "manual", "manual_entry"),
                                                  ("", None, "unknown_entry_mode"),
                                                  ("voice", None, "unknown_entry_mode")])
def test_home_entry_mode_is_carried_to_canonical(raw_mode, mode, note):
    """D8 (step 4a): the label leaves out manual entries, so the canonical table must say which they are.
    An unrecognised value is unknown (null), never guessed."""
    v, log = home([home_row(entry_mode=raw_mode)])
    assert log.kept.all() and log.notes.tolist() == [note] and len(v) == 3
    assert v["entry_mode"].tolist() == [mode] * 3 if mode else v["entry_mode"].isna().all()
    assert validate(canonical_with(members=MEMBERS, vitals=v)) == []


def test_kiosk_readings_have_no_entry_mode():
    v, _ = kiosk([kiosk_row()])
    assert v["entry_mode"].isna().all() and str(v["entry_mode"].dtype) == "str"


def test_a_home_reading_uploaded_twice_keeps_the_earliest_upload():
    v, log = home([home_row(uploaded_ts=MS("2024-02-25 08:00")), home_row()])
    assert log.reason.tolist() == ["duplicate", ""]
    assert (v["available_time"] == pd.Timestamp("2024-02-23 16:17:29", tz="UTC")).all()


# ---------------------------------------------------------------- against the synthetic export

@pytest.fixture(scope="module")
def adapted(synthetic):
    raw_m = read(synthetic, "members.csv")
    members, m_log, _ = adapt_members(raw_m, load_settings(), load_cities())
    tests = set(raw_m.loc[m_log.reason == "test_account", "mem_ref"])
    k_raw, h_raw = read(synthetic, "vitals_kiosk.csv"), read(synthetic, "vitals_home_bp.csv")
    k, k_log = adapt_kiosk(k_raw, members, tests)
    h, h_log = adapt_home(h_raw, load_settings(), members, tests)
    return members, k, k_log, h, h_log


@pytest.mark.parametrize("name, which", [("vitals_kiosk.csv", "kiosk"), ("vitals_home_bp.csv", "home")])
def test_vitals_reconcile_with_the_answer_key(synthetic, adapted, name, which):
    members, k, k_log, h, h_log = adapted
    log = k_log if which == "kiosk" else h_log
    key = key_for(synthetic, name)
    got = pd.Series(log.reason).replace("", "used")
    disagree = got.to_numpy() != expected_disposition(key).to_numpy()
    assert not disagree.any(), pd.concat([key[disagree], got[disagree].rename("got")], axis=1).head()
    if which == "home":
        manual = pd.Series(log.notes).str.contains("manual_entry").to_numpy()
        assert (manual == (key["mess"].str.contains("manual_entry").to_numpy() & log.kept)).all()
        # D8: the canonical column says the same as the answer key, reading by reading.
        assert h["entry_mode"].notna().all()
        raw = read(synthetic, name)
        typed = key["mess"].str.contains("manual_entry").to_numpy() & log.kept
        want = set(zip(raw["mem_ref"].to_numpy()[typed], epoch_ms_to_utc(raw["reading_ts"])[typed]))
        got = set(h.loc[h["entry_mode"] == "manual", ["member_id", "event_time"]].itertuples(index=False, name=None))
        assert want and got == want


def test_vitals_pass_the_contract(adapted):
    members, k, _, h, _ = adapted
    assert validate(canonical_with(members=members, vitals=pd.concat([k, h], ignore_index=True))) == []


def test_kiosk_values_match_the_clean_readings(synthetic, adapted):
    _, k, k_log, _, _ = adapted
    key = key_for(synthetic, "vitals_kiosk.csv")
    fixed = (key["expect"] == "fix:bp_removed").to_numpy()
    noted = pd.Series(k_log.notes).str.contains("bp_removed").to_numpy()
    assert ((noted & k_log.kept) == (fixed & k_log.kept)).all(), "only the planted cuff errors lose their BP"
    used = k_log.kept & (key["src_table"] == "kiosk").to_numpy() & ~fixed
    clean = synthetic["care"].kiosk.iloc[key.loc[used, "src_row"].to_numpy()]
    refs = read(synthetic, "vitals_kiosk.csv")["mem_ref"].to_numpy()[used]
    sbp = k[k["measure"] == "sbp"].set_index(["member_id", "event_time"])["value"]
    got = sbp.loc[list(zip(refs, clean["measured_at"].dt.floor("s")))].to_numpy()
    assert np.array_equal(got, np.round(clean["sbp"].to_numpy(dtype=float)))


def test_home_values_match_the_clean_readings(synthetic, adapted):
    """Manual entries are rounded to 5 by the member, so they may differ by up to 2.5."""
    _, _, _, h, h_log = adapted
    key = key_for(synthetic, "vitals_home_bp.csv")
    used = h_log.kept
    clean = synthetic["care"].home_bp.iloc[key.loc[used, "src_row"].to_numpy()]
    refs = read(synthetic, "vitals_home_bp.csv")["mem_ref"].to_numpy()[used]
    sbp = h[h["measure"] == "sbp"].set_index(["member_id", "event_time"])["value"]
    got = sbp.loc[list(zip(refs, clean["reading_at"]))].to_numpy()
    assert (np.abs(got - clean["sbp"].to_numpy(dtype=float)) <= 2.5 + 1e-9).all()


# ---------------------------------------------------------------- review fixes (steps 3d to 3g)

def test_the_same_reading_written_differently_is_one_reading():
    _, log = kiosk([kiosk_row(), kiosk_row(sys="133.0", measured_at="2024-10-03T12:07:27+00:00",
                                           synced_at="2024-10-04T10:00:00+05:30")])
    assert log.reason.tolist() == ["", "duplicate"]


def test_different_readings_at_the_same_moment_arriving_together_are_dropped():
    v, log = kiosk([kiosk_row(), kiosk_row(sys="150", kiosk_id="KSK-002")])
    assert len(v) == 0 and log.reason.tolist() == ["conflicting_reading"] * 2


def test_a_conflicting_reading_that_arrives_later_does_not_remove_the_first():
    """The user's decision of 16 Oct 2026 (no look-ahead): a prediction made before the second reading arrived
    saw the first, so the first stays and the later one is dropped, whatever the row order."""
    late = kiosk_row(sys="150", kiosk_id="KSK-002", synced_at="2024-10-09T09:00:00+05:30")
    for rows, reasons in (([kiosk_row(), late], ["", "conflicting_reading"]), ([late, kiosk_row()], ["conflicting_reading", ""])):
        v, log = kiosk(rows)
        assert log.reason.tolist() == reasons and v.loc[v["measure"] == "sbp", "value"].tolist() == [133.0]
    first = home_row()
    later = home_row(device_id="DV2", systolic="160", uploaded_ts=MS("2024-02-25 09:00:00"))
    v, log = home([later, first])
    assert log.reason.tolist() == ["conflicting_reading", ""] and v.loc[v["measure"] == "sbp", "value"].tolist() == [125.0]


def test_a_visit_without_bp_keeps_weight_and_height():
    v, log = kiosk([kiosk_row(sys="", dia="")])
    assert log.kept.all() and log.notes.tolist() == ["bp_not_taken"]
    assert sorted(v["measure"]) == ["height_cm", "pulse", "weight_kg"]


def test_a_kiosk_clock_before_joining_is_a_device_clock():
    _, log = kiosk([kiosk_row(measured_at="2000-01-01T10:00:00+05:30", synced_at="2000-01-01T10:01:00+05:30")])
    assert log.reason.tolist() == ["device_clock"]


def test_readings_after_leaving_are_dropped():
    left = MEMBERS.assign(left_at=pd.Series([pd.Timestamp("2024-01-01", tz="UTC")], dtype="datetime64[ns, UTC]"))
    _, k_log = adapt_kiosk(raw_table([kiosk_row()]), left, set())
    _, h_log = adapt_home(raw_table([home_row()]), load_settings(), left, set())
    assert k_log.reason.tolist() == ["after_leaving"] and h_log.reason.tolist() == ["after_leaving"]


@pytest.mark.parametrize("ts", ["99999999999999999999", "1e30", "inf", "-5"])
def test_an_absurd_epoch_value_is_unreadable_not_a_crash(ts):
    _, log = home([home_row(reading_ts=ts)])
    assert log.reason.tolist() == ["unparseable_time"]


def test_an_empty_result_keeps_its_time_types():
    v, log = kiosk([kiosk_row(sys="0", dia="0", weight="", height="")])
    h, _ = home([home_row()])
    both = pd.concat([v, h], ignore_index=True)
    assert len(v) == 0 and validate(canonical_with(members=MEMBERS, vitals=both)) == []


def test_every_kiosk_measure_and_time_matches_the_clean_readings(synthetic, adapted):
    _, k, k_log, _, _ = adapted
    key = key_for(synthetic, "vitals_kiosk.csv")
    used = k_log.kept & (key["src_table"] == "kiosk").to_numpy()
    clean = synthetic["care"].kiosk.iloc[key.loc[used, "src_row"].to_numpy()].reset_index(drop=True)
    refs = read(synthetic, "vitals_kiosk.csv")["mem_ref"].to_numpy()[used]
    idx = list(zip(refs, clean["measured_at"].dt.floor("s")))
    for measure, col, dec in (("sbp", "sbp", 0), ("dbp", "dbp", 0), ("pulse", "pulse", 0),
                              ("weight_kg", "weight_kg", 1), ("height_cm", "height_cm", 0)):
        m = k[k["measure"] == measure].set_index(["member_id", "event_time"])
        present = np.array([i in m.index for i in idx])
        got = m.loc[[i for i, p in zip(idx, present) if p]]
        want = np.round(clean.loc[present, col].to_numpy(dtype=float), dec)
        assert present.sum() > 100 and np.allclose(got["value"].to_numpy(), want), measure
        assert (got["available_time"].to_numpy() == clean.loc[present, "synced_at"].dt.floor("s").to_numpy()).all()


def test_every_home_measure_matches_the_clean_readings(synthetic, adapted):
    _, _, _, h, h_log = adapted
    key = key_for(synthetic, "vitals_home_bp.csv")
    clean = synthetic["care"].home_bp.iloc[key.loc[h_log.kept, "src_row"].to_numpy()].reset_index(drop=True)
    refs = read(synthetic, "vitals_home_bp.csv")["mem_ref"].to_numpy()[h_log.kept]
    idx = list(zip(refs, clean["reading_at"]))
    for measure, col, tol in (("dbp", "dbp", 2.5), ("pulse", "pulse", 0.5)):
        got = h[h["measure"] == measure].set_index(["member_id", "event_time"]).loc[idx]
        assert (np.abs(got["value"].to_numpy() - clean[col].to_numpy(dtype=float)) <= tol + 1e-9).all(), measure
        assert (got["available_time"].to_numpy() == clean["uploaded_at"].to_numpy()).all()



def test_a_failed_cuff_keeps_the_scale_reading_in_the_synthetic_export(synthetic, adapted):
    """Cuff errors with a weight or height are used without BP; the key says so (fix:bp_removed)."""
    _, k, k_log, _, _ = adapted
    key = key_for(synthetic, "vitals_kiosk.csv")
    fixed = (key["expect"] == "fix:bp_removed").to_numpy()
    assert fixed.sum() > 0 and k_log.kept[fixed].all()
    assert pd.Series(k_log.notes)[fixed].str.contains("bp_removed").all()



def test_a_garbled_copy_does_not_cost_the_good_reading():
    """A good reading and a 0/0 copy of the same moment: the copy is the bad cuff reading."""
    v, log = kiosk([kiosk_row(), kiosk_row(sys="0", dia="0", kiosk_id="KSK-002")])
    assert log.reason.tolist() == ["", "implausible_bp"]
    assert len(v) == 5


@pytest.mark.parametrize("weight, height", [("999", ""), ("0", ""), ("", "40")])
def test_a_bad_cuff_with_no_usable_scale_value_is_dropped(weight, height):
    _, log = kiosk([kiosk_row(sys="0", dia="0", weight=weight, height=height)])
    assert log.reason.tolist() == ["implausible_bp"]


# ---------------------------------------------------------------- the outside review, judged (16 Oct 2026)

@pytest.mark.parametrize("changes", [
    {"sys": "", "dia": "", "pulse": "", "weight": "", "height": ""},          # an aborted visit
    {"sys": "", "dia": "", "pulse": "300", "weight": "", "height": ""},       # only an out-of-range pulse
    {"sys": "", "dia": "", "pulse": "", "weight": "5", "height": "40"}])      # only out-of-range scale values
def test_a_kiosk_visit_with_nothing_usable_is_dropped_not_kept_empty(changes):
    """Before, these were logged as used and gave no canonical row: invisible to the reconciliation."""
    out, log = kiosk([kiosk_row(**changes)])
    assert len(out) == 0 and log.reason.tolist() == ["no_usable_measure"] and log.notes.tolist() == [""]


def test_a_kiosk_visit_with_only_a_weight_is_kept():
    out, log = kiosk([kiosk_row(sys="", dia="", pulse="", height="")])
    assert out["measure"].tolist() == ["weight_kg"] and log.reason.tolist() == [""]


def test_two_unreadable_times_are_not_duplicates():
    """An unreadable time is no moment, so the rows are not copies of one reading; both are named for their
    real problem."""
    out, log = kiosk([kiosk_row(measured_at="garbage"), kiosk_row(measured_at="rubbish")])
    assert log.reason.tolist() == ["unparseable_time", "unparseable_time"]
    out, log = home([home_row(reading_ts="x"), home_row(reading_ts="y")])
    assert log.reason.tolist() == ["unparseable_time", "unparseable_time"]


# ---------------------------------------------------------------- second-pass outside review (16 Oct 2026)

def test_an_impossible_kiosk_copy_does_not_cost_the_good_copy():
    """A copy synced before it was measured used to win as the earliest upload and fall to time_order,
    taking the good copy with it as a duplicate."""
    out, log = kiosk([kiosk_row(synced_at="2024-10-03T17:00:00+05:30"), kiosk_row()])
    assert log.reason.tolist() == ["duplicate", ""] and len(out) == 5


def test_an_impossible_home_copy_does_not_cost_the_good_copy():
    out, log = home([home_row(uploaded_ts=MS("2024-02-23 15:00:00")), home_row()])
    assert log.reason.tolist() == ["duplicate", ""] and len(out) == 3
