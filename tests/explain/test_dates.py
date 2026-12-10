"""Step 8c: each main value's measurement date (src/akosmd_risk/explain/dates.py; the user's decision of 3 Nov 2026).
The date must be the event_time of the very row the feature read, as an Indian calendar day, and must never sit
beside a value from a different reading."""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.explain.dates import DATED, day_text, measured_on
from akosmd_risk.explain.groups import settings
from akosmd_risk.explain.reasons import describe
from akosmd_risk.features.catalogue import CALCULATORS, load_catalogue, register_families

T0 = pd.Timestamp("2025-06-30 04:00", tz="UTC")       # the index time of member A
CAT = load_catalogue()
S = settings()


def t(text):
    return pd.Timestamp(text, tz="UTC")


def tables():
    """Member A: three HbA1c samples (the last in the body is reported only after T, so the one before it counts;
    two versions of one sample); two kiosk visits; one creatinine. Member B: nothing. Member C: one HbA1c, older
    than the feature's window."""
    labs = pd.DataFrame([
        ("A", "4548-4", t("2024-01-10 03:00"), t("2024-01-11 03:00"), 5.6),
        ("A", "4548-4", t("2025-02-01 03:00"), t("2025-02-02 03:00"), 5.9),
        ("A", "4548-4", t("2025-02-01 03:00"), t("2025-02-05 03:00"), 6.0),      # a corrected report of that sample
        ("A", "4548-4", t("2025-06-29 03:00"), t("2025-07-02 03:00"), 6.4),      # seen only after T
        ("A", "2160-0", t("2025-03-01 20:00"), t("2025-03-02 03:00"), 0.9),      # 1 Mar 20:00 UTC is 2 Mar in India
        ("C", "4548-4", t("2022-03-01 03:00"), t("2022-03-02 03:00"), 5.8),      # outside the 730-day window
    ], columns=["member_id", "loinc", "event_time", "available_time", "value"])
    rows = []
    for when, sbp, dbp, weight, pulse in ((t("2025-01-05 05:00"), 150, 95, 80.0, 70),
                                          (t("2025-05-20 05:00"), 128, 82, 78.0, 66)):
        for measure, value in (("sbp", sbp), ("dbp", dbp), ("weight_kg", weight), ("pulse", pulse)):
            rows.append(("A", "kiosk", measure, when, when + pd.Timedelta(minutes=5), float(value), "device"))
    when = t("2024-11-02 05:00")                          # height measured once, at an earlier visit
    rows.append(("A", "kiosk", "height_cm", when, when + pd.Timedelta(minutes=5), 175.0, "device"))
    vitals = pd.DataFrame(rows, columns=["member_id", "device_type", "measure", "event_time", "available_time",
                                         "value", "entry_mode"])
    members = pd.DataFrame({"member_id": ["A", "B", "C"], "birth_date": [t("1985-01-01"), t("1990-01-01"),
                                                                         t("1980-01-01")], "sex": ["M", "F", "F"]})
    return {"lab_results": labs, "vitals": vitals, "members": members}


def cases_from_calculators(tb):
    """The cases with each dated feature computed by its real calculator, as the feature files hold them."""
    register_families()
    cases = pd.DataFrame({"member_id": ["A", "B", "C"], "index_time": [T0, T0, T0]})
    pairs = cases.assign(as_of=cases["index_time"])
    entries = {e["name"]: e for e in CAT["features"]}
    for name in DATED:
        cases[name] = CALCULATORS[name](tb, pairs, entries[name]).to_numpy()
    return cases


def test_the_date_is_that_of_the_row_the_feature_read():
    tb = tables()
    cases = cases_from_calculators(tb)
    assert cases.loc[0, "lab_hba1c_last"] == 6.0               # the corrected report; the later sample is unseen
    when = measured_on(tb, cases, list(DATED))
    assert when.loc[0, "lab_hba1c_last"] == t("2025-02-01 03:00")
    assert when.loc[0, "kiosk_sbp_last"] == t("2025-05-20 05:00")
    assert when.loc[0, "kiosk_bmi_last"] == t("2025-05-20 05:00")          # the weight's date, not the height's
    assert day_text(when.loc[0, "lab_egfr_last"]) == "2 Mar 2025"          # the Indian calendar day
    assert when.loc[1].isna().all()                                         # nothing measured, no date
    assert pd.isna(cases.loc[2, "lab_hba1c_last"]) and pd.isna(when.loc[2, "lab_hba1c_last"])   # only too old


def test_a_value_from_another_reading_is_refused():
    tb = tables()
    cases = cases_from_calculators(tb)
    cases.loc[0, "lab_hba1c_last"] = 5.9                       # the first report of the sample, not the corrected one
    with pytest.raises(ValueError, match="lab_hba1c_last"):
        measured_on(tb, cases, ["lab_hba1c_last"])
    cases = cases_from_calculators(tb)
    cases.loc[1, "kiosk_sbp_last"] = 120.0                     # a value with no reading behind it
    with pytest.raises(ValueError, match="kiosk_sbp_last"):
        measured_on(tb, cases, ["kiosk_sbp_last"])


def test_a_computed_value_needs_a_date_but_a_date_may_have_no_value():
    tb = tables()
    cases = cases_from_calculators(tb)
    cases.loc[0, "lab_egfr_last"] = np.nan                     # as when sex is not recorded
    assert measured_on(tb, cases, ["lab_egfr_last"]).loc[0, "lab_egfr_last"] == t("2025-03-01 20:00")
    cases.loc[1, "kiosk_bmi_last"] = 25.0                      # a BMI with no weight behind it
    with pytest.raises(ValueError, match="kiosk_bmi_last"):
        measured_on(tb, cases, ["kiosk_bmi_last"])


def test_only_dated_features_in_the_model_are_dated():
    tb = tables()
    cases = cases_from_calculators(tb)
    assert list(measured_on(tb, cases, ["lab_hba1c_last", "demo_age"]).columns) == ["lab_hba1c_last"]


def test_the_date_follows_the_whole_value_in_the_reason_text():
    v = pd.Series({"kiosk_sbp_last": 128.0, "kiosk_dbp_last": 82.0, "kiosk_sbp_index": np.nan})
    assert describe("Kiosk BP", v, S["reason_texts"], set(v.index), S["when_none"],
                    {"kiosk_sbp_last": "20 May 2025"}) == "BP at this kiosk reading not measured; last kiosk BP 128/82 mmHg on 20 May 2025"
    v = pd.Series({"lab_hba1c_last": np.nan, "lab_fpg_last": 95.0})
    assert describe("Blood sugar", v, S["reason_texts"], set(v.index), S["when_none"],
                    {"lab_hba1c_last": None, "lab_fpg_last": "4 Feb 2024"}) == (
        "latest HbA1c not measured; latest fasting glucose 95 mg/dL on 4 Feb 2024")


def test_every_dated_feature_is_a_latest_value_with_a_reason_text_part():
    parts = {p[0]: p[1] for ps in S["reason_texts"].values() for p in ps}
    entries = {e["name"]: e for e in CAT["features"]}
    for name in DATED:
        assert name in entries and parts[name] != "/" and name.endswith("_last")
