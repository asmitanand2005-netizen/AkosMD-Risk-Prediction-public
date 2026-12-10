"""Step 4e: the leakage tests of design section 8 (the Phase 4 check), on a synthetic export run
through the adapter. Tests 5 to 8 (hand-built members) live in test_diabetes.py and test_hypertension.py;
the other half of test 4 (the label code never opens data/raw or the truth) is
test_the_label_code_never_opens_raw_files_or_the_truth in test_diabetes_pipeline.py; the planted bugs of
test 9 are run by scripts/plant_leakage_bugs.py.

Test 3, the cut-time test: the cohort is fixed at the index time. Pick a cut time C and compare, one way,
from a "full" version of the data to a "cut" version in which every row available after C is removed and
leaving dates after C move to another time after C. Every candidate of the full data whose index time is
at or before C must appear in the cut data with the same index time, inclusion, exclusion or at-risk
status and reason. A check-up whose last result arrives after C has its index time after C, so it is
not compared. The design asks for two full versions, and both are run:
- the original data;
- a "future" version in which rows available after C are changed to the worst case, and evidence that
  happened before C but was released after it is added for every member (a leak hides exactly there:
  a rule that reads event_time instead of available_time).
"""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.labels.banned import BANNED_FEATURE_COLUMNS, IDENTIFIERS
from akosmd_risk.labels.bp import bp_readings
from akosmd_risk.labels.cohort import final_cohort
from akosmd_risk.labels.diabetes import EXCLUSIONS, diabetes_labels
from akosmd_risk.labels.hypertension import hypertension_labels, rule_completed
from akosmd_risk.labels.lists import settings
from akosmd_risk.schema import validate

IST = "Asia/Kolkata"
CUTS = [pd.Timestamp(t, tz=IST).tz_convert("UTC") for t in ("2023-06-30 12:00", "2024-12-31 23:00", "2026-03-31 09:00")]
DAY = pd.Timedelta(days=1)
CLINICAL = ("lab_results", "vitals", "prescriptions", "diagnoses")
LOOKBACK_DAYS = settings()["diabetes"]["diabetic_lookback_days"]      # D3


def late_rows(ids: pd.Series, C: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """For every member: the worst evidence a leak could see, events 10 to 60 days before C released one
    second after C, so many index dates fall after the events but before their release. A diabetic
    HbA1c pair; a diabetic HbA1c released before C and corrected after it; a known-case, a type 1 and a
    gestational consult; an A10 teleconsult prescription; two high kiosk readings."""
    late = C + pd.Timedelta(seconds=1)
    m = ids.to_numpy()

    def rows(**cols):
        return pd.DataFrame({"member_id": m, **cols})

    labs = pd.concat([rows(loinc="4548-4", test="HbA1c", value=9.5, unit="%", event_time=C - d * DAY,
                           available_time=late, lab_partner="LabPartner-A") for d in (60, 40)]
                     # a diabetic result visible before C (released a day after collection), corrected after C
                     + [rows(loinc="4548-4", test="HbA1c", value=v, unit="%", event_time=C - 50 * DAY,
                             available_time=a, lab_partner="LabPartner-A") for v, a in ((9.5, C - 49 * DAY), (5.5, late))])
    dx = pd.concat([rows(icd10=code, dx_text=text, icd_inferred=False, event_time=C - 60 * DAY, available_time=late)
                    for code, text in (("E11.9", "k/c/o T2DM on OHA, HTN"), ("E10.9", "Type 1 DM"), ("O24.4", "GDM"))])
    # A teleconsult prescription may be released after its consult (a pharmacy order may not: validate).
    rx = rows(rx_source="teleconsult_rx", rx_line_id="LATE-" + pd.Series(m).astype(str).to_numpy(), brand="Amaryl 1mg",
              product_type="drug", molecule="glimepiride", atc="A10BB12", strength_mg=1.0, quantity=1.0, units_per_pack=30.0,
              event_time=C - 60 * DAY, available_time=late)
    vitals = pd.concat([rows(measure=measure, value=value, unit="mm[Hg]", device_type="kiosk", entry_mode=None,
                             event_time=C - d * DAY, available_time=late)
                        for d in (20, 10) for measure, value in (("sbp", 175.0), ("dbp", 108.0))])
    return {"lab_results": labs, "diagnoses": dx, "prescriptions": rx, "vitals": vitals}


def members_cut_at(members: pd.DataFrame, C: pd.Timestamp) -> pd.DataFrame:
    """Leaving dates after C move to another time after C (10 days after C, or after joining if later)."""
    out = members.copy()
    later = out["left_at"] > C
    out.loc[later, "left_at"] = out.loc[later, "enrolled_at"].clip(lower=C) + 10 * DAY
    return out


def plain_cut(tables: dict, C: pd.Timestamp) -> dict:
    """The cut version of the original data: every row available after C removed."""
    return {"members": members_cut_at(tables["members"], C),
            **{n: tables[n][tables[n]["available_time"] <= C].reset_index(drop=True) for n in CLINICAL}}


def future_and_cut(tables: dict, C: pd.Timestamp) -> tuple[dict, dict]:
    """The future version (rows available after C changed to the worst case, late rows added, leaving
    dates as they are) and its cut version (rows available after C removed, the late rows that were
    visible by C kept, leaving dates moved). Late rows go only to members still enrolled at C, so both
    versions pass validate()."""
    m = tables["members"]
    added = late_rows(m.loc[(m["enrolled_at"] < C - 60 * DAY) & ~(m["left_at"] <= C), "member_id"], C)
    future, cut = {"members": m}, {"members": members_cut_at(m, C)}
    for name in CLINICAL:
        t = tables[name]
        after = t["available_time"] > C
        future_t = t.copy()
        if name == "lab_results":
            future_t.loc[after & (future_t["loinc"] == "4548-4"), "value"] = 9.0
            future_t.loc[after & (future_t["loinc"] == "1558-6"), "value"] = 220.0
            # Every HbA1c visible at C within the lookback gets a correction released after C that flips it.
            last = t.sort_values("available_time").drop_duplicates(["member_id", "loinc", "event_time"], keep="last")
            amend = last[(last["loinc"] == "4548-4") & (last["available_time"] <= C)
                         & (last["event_time"] >= C - LOOKBACK_DAYS * DAY)].copy()
            amend["value"] = np.where(amend["value"] >= 6.5, 5.5, 9.0)
            amend["available_time"] = C + pd.Timedelta(seconds=1)
            future_t = pd.concat([future_t, amend], ignore_index=True)
        elif name == "vitals":
            future_t.loc[after & (future_t["measure"] == "sbp"), "value"] = 175.0
            future_t.loc[after & (future_t["measure"] == "dbp"), "value"] = 108.0
        elif name == "diagnoses":
            future_t.loc[after, ["icd10", "dx_text"]] = ["E11.9", "k/c/o T2DM on OHA, HTN"]
        # give the added rows the canonical column types, so the concatenated table keeps them
        new = added[name][future_t.columns].astype(future_t.dtypes.to_dict())
        future[name] = pd.concat([future_t, new], ignore_index=True)
        cut[name] = pd.concat([t[~after], new[new["available_time"] <= C]], ignore_index=True)
    return future, cut


def at_t(X: pd.DataFrame, decided_statuses: tuple, columns: list) -> pd.DataFrame:
    """The decisions fixed at T: inclusion and exclusion or at-risk status with its reason (an index date
    that reached the label steps is simply "at risk"), plus the given columns."""
    out = X[["member_id", "index_time", *columns]].copy()
    decided = X["status"].isin(decided_statuses)
    out["at_t"] = np.where(decided, X["status"] + ": " + X["reason"], "at risk")
    return out


def compare(full: pd.DataFrame, cut: pd.DataFrame, C, keys) -> None:
    """One way, from the full data to the cut data: every index date at or before C is in the cut data,
    with the same value in every other column."""
    compared = full[full["index_time"] <= C]
    assert len(compared) > 0
    joined = compared.merge(cut, on=keys, how="left", suffixes=("", "_cut"), indicator=True)
    missing = joined[joined["_merge"] != "both"]
    assert missing.empty, missing.head()
    for col in [c for c in compared.columns if c not in keys]:
        diff = joined[col].astype(str) != joined[f"{col}_cut"].astype(str)
        assert not diff.any(), joined.loc[diff, keys + [col, f"{col}_cut"]].head()


DM_DECIDED, HTN_DECIDED = ("not_included", "excluded"), ("not_included", "not_at_risk")


def dm_at_t(tables):
    return at_t(diabetes_labels(tables).index_dates, DM_DECIDED, list(EXCLUSIONS))


def htn_at_t(tables):
    return at_t(hypertension_labels(tables).index_dates, HTN_DECIDED, ["reading_time", "cuff_before"])


# ---------------------------------------------------------------- test 3: the cohort is fixed at the index time

@pytest.mark.parametrize("C", CUTS, ids=["2023", "2024", "2026"])
def test_3_diabetes_cohort_is_fixed_at_the_index_time(adapted, C):
    t = adapted["tables"]
    future, cut = future_and_cut(t, C)
    compare(dm_at_t(future), dm_at_t(cut), C, ["member_id", "index_time"])
    compare(dm_at_t(t), dm_at_t(plain_cut(t, C)), C, ["member_id", "index_time"])


@pytest.mark.parametrize("C", CUTS, ids=["2023", "2024", "2026"])
def test_3_hypertension_at_risk_set_is_fixed_at_the_index_time(adapted, C):
    t = adapted["tables"]
    keys = ["member_id", "index_time", "reading_time"]
    future, cut = future_and_cut(t, C)
    compare(htn_at_t(future), htn_at_t(cut), C, keys)
    compare(htn_at_t(t), htn_at_t(plain_cut(t, C)), C, keys)


def test_3_every_version_is_valid_canonical_data(adapted):
    C = CUTS[0]
    future, cut = future_and_cut(adapted["tables"], C)
    for version in (future, cut, plain_cut(adapted["tables"], C)):
        assert validate(version) == []


def test_3_the_future_version_really_changes_decisions_after_c(adapted):
    """Guard: the cut-time test is only worth something if the future data changes decisions; here it
    must change some decision of an index date after C, in both tasks."""
    t, C = adapted["tables"], CUTS[1]
    future, _ = future_and_cut(t, C)
    for task_at_t, keys in ((dm_at_t, ["member_id", "index_time"]), (htn_at_t, ["member_id", "index_time", "reading_time"])):
        a, b = task_at_t(t), task_at_t(future)
        j = a[a["index_time"] > C].merge(b, on=keys, suffixes=("", "_future"))
        assert (j["at_t"] != j["at_t_future"]).any()


# ---------------------------------------------------------------- tests 1 and 2: labels come after T, from visible rows

@pytest.fixture(scope="module")
def labels(adapted):
    t = adapted["tables"]
    return {"diabetes": diabetes_labels(t), "hypertension": hypertension_labels(t).index_dates, "vitals": t["vitals"]}


def test_1_no_prevalent_case_is_labelled(labels):
    """Guide 12.4 test_prevalent_cases_excluded: diabetes onset (onset at joining included) after T for
    every labelled index date; for hypertension, every completion after T, and the rule recomputed over
    [T - 90 days, T] from rows available at T not completed (the at-risk check of D16)."""
    res = labels["diabetes"]
    K = res.index_dates[res.index_dates["status"] == "labelled"]
    onset = K["member_id"].map(res.phenotype.set_index("member_id")["onset_time"])
    assert not (onset <= K["index_time"]).any()
    H = labels["hypertension"]
    KH = H[H["status"] == "labelled"]
    assert (KH.loc[KH["label"] == 1, "completed_time"] > KH.loc[KH["label"] == 1, "index_time"]).all()
    v = labels["vitals"]
    home = bp_readings(v, "home_bp")
    Q = pd.DataFrame({"g": KH.index, "member_id": KH["member_id"], "lo": KH["index_time"] - 90 * DAY,
                      "hi": KH["index_time"], "cut": KH["index_time"]})
    assert rule_completed(Q, bp_readings(v, "kiosk"), home[home["entry_mode"] != "manual"])["completed"].isna().all()


def test_2_every_event_behind_a_label_1_is_after_t_and_visible_by_the_extract(labels):
    extract = settings()["extract"]
    res = labels["diabetes"]
    K = res.index_dates[res.index_dates["label"] == 1]
    ph = res.phenotype.set_index("member_id")
    assert (K["member_id"].map(ph["onset_time"]) > K["index_time"]).all()
    assert (K["member_id"].map(ph["confirmed_time"]) <= extract).all()
    H = labels["hypertension"]
    pos = H[H["label"] == 1]
    assert ((pos["completed_time"] > pos["index_time"]) & (pos["completed_time"] <= extract)).all()


def test_2_rows_released_after_the_extract_change_nothing(adapted):
    """The extract is a cut time for everything, labels included (design 8.2). A backstop: on this
    export few rows arrive after the extract; the hand-built tests in test_diabetes.py and
    test_hypertension.py pin each case."""
    t, extract = adapted["tables"], settings()["extract"]
    seen = {**t, **{n: t[n][t[n]["available_time"] <= extract].reset_index(drop=True) for n in CLINICAL}}
    pd.testing.assert_frame_equal(diabetes_labels(t).index_dates, diabetes_labels(seen).index_dates)
    pd.testing.assert_frame_equal(diabetes_labels(t).phenotype, diabetes_labels(seen).phenotype)
    pd.testing.assert_frame_equal(hypertension_labels(t).index_dates, hypertension_labels(seen).index_dates)


def test_2_each_label_reads_only_its_own_sources(adapted):
    """Diabetes reads labs, diagnoses and pharmacy, never vitals; hypertension reads vitals, diagnoses
    and pharmacy, never labs. There is no home glucometer or camera table to read (guide 12.4
    test_labels_use_no_camera_data)."""
    t = adapted["tables"]
    no_vitals = {**t, "vitals": t["vitals"].iloc[0:0]}
    pd.testing.assert_frame_equal(diabetes_labels(t).index_dates, diabetes_labels(no_vitals).index_dates)
    no_labs = {**t, "lab_results": t["lab_results"].iloc[0:0]}
    pd.testing.assert_frame_equal(hypertension_labels(t).index_dates, hypertension_labels(no_labs).index_dates)


# ---------------------------------------------------------------- test 4: no label-table column reaches the features

@pytest.mark.parametrize("task", ["diabetes", "hypertension"])
def test_4_every_label_table_column_is_banned_as_a_feature(adapted, task):
    t = adapted["tables"]
    X = diabetes_labels(t).index_dates if task == "diabetes" else hypertension_labels(t).index_dates
    columns = set(final_cohort(X, task).columns) - set(IDENTIFIERS)
    assert columns <= BANNED_FEATURE_COLUMNS, sorted(columns - BANNED_FEATURE_COLUMNS)
    assert "glucose_tested_in_window" in BANNED_FEATURE_COLUMNS and "label" in BANNED_FEATURE_COLUMNS
    if task == "diabetes":
        assert set(diabetes_labels(t).phenotype.columns) - set(IDENTIFIERS) <= BANNED_FEATURE_COLUMNS
