"""Step 5f: the change-the-future test, the Phase 5 check (CLAUDE.md: "changing any data after the prediction
date leaves features identical"; design section 11, built on step 4e's lessons in tests/labels/test_leakage.py).

Pick a cut time C. Every feature as of a time at or before C must be exactly the same, a missing value equal
to a missing value, whatever is released after C. Two comparisons, both one way from a "full" version to its
"cut" version (every row released after C removed, leaving dates after C moved):
- the original data;
- a "future" version: every value column a feature reads is changed to the worst case in the rows released
  after C, and every member the check compares gets rows that happened before C but were released after it, in every family
  (a leak hides exactly there: a filter on event_time instead of available_time).
Both run with no gap and with a 15-day gap (outside review 4, F6), at as-of times exactly at C, one second
before, and exactly at a row's release time and one second before it. Every version passes validate().
The planted bugs it must catch are run by scripts/plant_future_bugs.py.
"""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.features.catalogue import build_features
from akosmd_risk.schema import LAB_TESTS, VITAL_MEASURES, validate

IST = "Asia/Kolkata"
CUTS = [pd.Timestamp(t, tz=IST).tz_convert("UTC") for t in ("2023-06-30 12:00", "2025-03-31 21:00")]
GAPS = (0, 15)
DAY, SECOND = pd.Timedelta(days=1), pd.Timedelta(seconds=1)
CLINICAL = ("lab_results", "vitals", "prescriptions", "diagnoses")
TASKS = ("diabetes", "hypertension")
N_MEMBERS = 400            # members given as-of times (the test's run time grows with it)

# the worst-case values written into every row released after C
FUTURE_LABS = {"4548-4": 9.0, "1558-6": 220.0, "2160-0": 3.0, "2093-3": 300.0}
FUTURE_VITALS = {"sbp": 175.0, "dbp": 108.0, "pulse": 130.0, "weight_kg": 120.0, "height_cm": 140.0}
# (ATC, molecule) of every class a feature names, one of each core BP class, A10 included (allowed for hypertension)
DRUGS = [("A10BA02", "metformin"), ("C10AA05", "atorvastatin"), ("C09CA07", "telmisartan"), ("C08CA01", "amlodipine"),
         ("C03AA03", "hydrochlorothiazide"), ("C07AB02", "metoprolol"), ("H02AB06", "prednisolone"),
         ("N05AH03", "olanzapine"), ("M01AE01", "ibuprofen"), ("C03BA11", "indapamide"), ("L04AD01", "ciclosporin"),
         ("C09AA02", "enalapril")]
DIAGNOSES = [("E11.9", "k/c/o T2DM on OHA"), ("R73.9", "Raised sugars"), ("E28.2", "PCOS"), ("O24.4", "H/o GDM"),
             (None, "Steroid induced diabetes"), ("I10", "k/c/o HTN")]


# ---------------------------------------------------------------- the versions

def members_cut_at(members: pd.DataFrame, C) -> pd.DataFrame:
    """Leaving dates after C move to another time after C (step 4e: the cut data cannot know them)."""
    out = members.copy()
    later = out["left_at"] > C
    out.loc[later, "left_at"] = out.loc[later, "enrolled_at"].clip(lower=C) + 10 * DAY
    return out


def plain_cut(tables: dict, C) -> dict:
    return {"members": members_cut_at(tables["members"], C),
            **{n: tables[n][tables[n]["available_time"] <= C].reset_index(drop=True) for n in CLINICAL}}


def late_row_members(members: pd.DataFrame, C) -> np.ndarray:
    """Members enrolled well before C (a late diagnosis 400 days back stays after joining) who have not left by C."""
    return members.loc[(members["enrolled_at"] < C - 500 * DAY) & ~(members["left_at"] <= C + DAY), "member_id"].to_numpy()


def late_rows(tables: dict, ids: np.ndarray, C) -> dict[str, pd.DataFrame]:
    """For every member in `ids`: rows that happened before C and were released one second after it."""
    late = C + SECOND

    def rows(m, **cols):
        return pd.DataFrame({"member_id": m, **cols})

    # labs: a new sample of every LOINC, and an amendment of every sample visible at C
    L = tables["lab_results"]
    labs = [rows(ids, loinc=code, test=code, value=v, unit=LAB_TESTS[code].unit, event_time=C - 30 * DAY,
                 available_time=late, lab_partner="LabPartner-A") for code, v in FUTURE_LABS.items()]
    seen = L[(L["available_time"] <= C) & L["member_id"].isin(ids)]
    seen = seen.sort_values("available_time").drop_duplicates(["member_id", "loinc", "event_time"], keep="last")
    labs.append(seen.assign(value=seen["loinc"].map(FUTURE_LABS), available_time=late))

    # vitals: a late-synced older kiosk visit (every measure), a height-only kiosk row, and home readings
    # (device and typed in) within 2 minutes of the member's last visible home reading
    kiosk = [rows(ids, measure=m, value=v, unit=VITAL_MEASURES[m].unit, device_type="kiosk", entry_mode=None,
                  event_time=C - 3 * DAY, available_time=late) for m, v in FUTURE_VITALS.items()]
    kiosk.append(rows(ids, measure="height_cm", value=140.0, unit="cm", device_type="kiosk", entry_mode=None,
                      event_time=C - 5 * DAY, available_time=late))
    V = tables["vitals"]
    home = V[(V["device_type"] == "home_bp") & (V["available_time"] <= C) & (V["measure"] == "sbp") & V["member_id"].isin(ids)]
    last_home = home.groupby("member_id")["event_time"].max()
    for seconds, mode in ((60, "device"), (90, "manual")):
        when = last_home + seconds * SECOND
        kiosk += [rows(last_home.index.to_numpy(), measure=m, value=v, unit="mm[Hg]", device_type="home_bp",
                       entry_mode=mode, event_time=when.to_numpy(), available_time=late)
                  for m, v in (("sbp", 175.0), ("dbp", 108.0))]

    # prescriptions: a teleconsult prescription of every class released late, and a pharmacy dispensing of every
    # class delivered just after C (a dispensing is visible when delivered, so it cannot be released late)
    rx = []
    for k, (atc, molecule) in enumerate(DRUGS):
        for source, event, available in (("teleconsult_rx", C - 20 * DAY, late), ("pharmacy_order", late, late)):
            rx.append(rows(ids, rx_source=source, rx_line_id=[f"LATE-{source}-{k}-{m}" for m in ids], brand="Brand",
                           product_type="drug", molecule=molecule, atc=atc, strength_mg=1.0, quantity=1.0,
                           units_per_pack=30.0, event_time=event, available_time=available))

    # diagnoses: every code and text a feature reads, recent and more than a year back
    dx = [rows(ids, icd10=code, dx_text=text, icd_inferred=False, event_time=C - d * DAY, available_time=late)
          for code, text in DIAGNOSES for d in (20, 400)]
    return {"lab_results": pd.concat(labs, ignore_index=True), "vitals": pd.concat(kiosk, ignore_index=True),
            "prescriptions": pd.concat(rx, ignore_index=True), "diagnoses": pd.concat(dx, ignore_index=True)}


def future_and_cut(tables: dict, C) -> tuple[dict, dict]:
    """The future version (rows released after C changed to the worst case, late rows added) and its cut
    version (rows released after C removed). Late rows go to members enrolled well before C who have not left
    by C, so both versions pass validate()."""
    m = tables["members"]
    ids = late_row_members(m, C)
    added = late_rows(tables, ids, C)
    future, cut = {"members": m}, {"members": members_cut_at(m, C)}
    for name in CLINICAL:
        t = tables[name]
        after = (t["available_time"] > C).to_numpy()
        f = t.copy()
        if name == "lab_results":
            f.loc[after, "value"] = f.loc[after, "loinc"].map(FUTURE_LABS)
        elif name == "vitals":
            f.loc[after, "value"] = f.loc[after, "measure"].map(FUTURE_VITALS)
            home = after & (f["device_type"] == "home_bp").to_numpy()
            f.loc[home, "entry_mode"] = f.loc[home, "entry_mode"].map({"device": "manual", "manual": "device"})
        elif name == "prescriptions":
            drug = after & f["atc"].notna().to_numpy()
            pick = np.arange(drug.sum()) % len(DRUGS)
            f.loc[drug, "atc"] = [DRUGS[i][0] for i in pick]
            f.loc[drug, "molecule"] = f.loc[drug, "molecule"] + "_future"
        elif name == "diagnoses":
            pick = np.arange(after.sum()) % len(DIAGNOSES)
            f.loc[after, "icd10"] = [DIAGNOSES[i][0] for i in pick]
            f.loc[after, "dx_text"] = [DIAGNOSES[i][1] for i in pick]
            f.loc[after, "icd_inferred"] = False
            f = f.drop_duplicates(["member_id", "dx_text", "event_time"])
        new = added[name][f.columns].astype(f.dtypes.to_dict())
        future[name] = pd.concat([f, new], ignore_index=True)
        cut[name] = pd.concat([t[~after], new[new["available_time"] <= C]], ignore_index=True)
    return future, cut


# ---------------------------------------------------------------- the as-of times

def as_of_times(tables: dict, C) -> pd.DataFrame:
    """Per member (a fixed sample of the members given late rows): C, one second before, 30 and 200 days before, and the release time of the
    member's latest row released at or before C and one second before it."""
    m = tables["members"]
    ids = np.sort(late_row_members(m, C))[:N_MEMBERS]
    out = [pd.DataFrame({"member_id": ids, "as_of": C - d}) for d in (pd.Timedelta(0), SECOND, 30 * DAY, 200 * DAY)]
    released = pd.concat([tables[n][["member_id", "available_time"]] for n in CLINICAL])
    released = released[(released["available_time"] <= C) & released["member_id"].isin(ids)]
    latest = released.groupby("member_id")["available_time"].max()
    out += [pd.DataFrame({"member_id": latest.index, "as_of": latest.to_numpy() - d}) for d in (pd.Timedelta(0), SECOND)]
    return pd.concat(out, ignore_index=True).drop_duplicates().reset_index(drop=True)


def features(tables: dict, times: pd.DataFrame, task: str, gap: int) -> pd.DataFrame:
    """The task's features at each as-of time; with a gap the index time is the as-of time plus the gap."""
    cohort = pd.DataFrame({"member_id": times["member_id"], "index_time": times["as_of"] + gap * DAY})
    return build_features(tables, cohort, task, gap_days=gap)


@pytest.fixture(scope="module", params=CUTS, ids=["2023", "2025"])
def versions(request, adapted):
    C, t = request.param, adapted["tables"]
    future, cut = future_and_cut(t, C)
    return {"C": C, "original": t, "original_cut": plain_cut(t, C), "future": future, "future_cut": cut,
            "times": as_of_times(t, C)}


# ---------------------------------------------------------------- the check

@pytest.mark.parametrize("gap", GAPS)
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("full", ["original", "future"])
def test_features_at_or_before_c_ignore_everything_released_after_c(versions, full, task, gap):
    times = versions["times"]
    assert (times["as_of"] <= versions["C"]).all()
    a = features(versions[full], times, task, gap)
    b = features(versions[f"{full}_cut"], times, task, gap)
    pd.testing.assert_frame_equal(a, b)


def test_every_version_is_valid_canonical_data(versions):
    for name in ("original_cut", "future", "future_cut"):
        assert validate(versions[name]) == [], name


def test_the_future_version_really_changes_features_after_c(versions):
    """Guard: the check is only worth something if the future data changes features. As of 30 days after C,
    every family of both tasks must differ somewhere between the original and the future version."""
    C, times = versions["C"], versions["times"]
    later = times.assign(as_of=times["as_of"].clip(upper=C) + 30 * DAY).drop_duplicates()
    for task in TASKS:
        a, b = features(versions["original"], later, task, 0), features(versions["future"], later, task, 0)
        changed = {c for c in a.columns if c not in ("member_id", "index_time")
                   and not a[c].equals(b[c]) and not c.endswith("_missing")}
        families = {c.split("_")[0] for c in changed}
        expected = {"lab", "kiosk", "rx", "dx"} | ({"home"} if task == "hypertension" else set())
        assert expected <= families, (task, expected - families)


def test_the_late_rows_reach_every_member_given_as_of_times(versions):
    """Guard: the late rows must land on the members the check compares, or they test nothing."""
    C, future = versions["C"], versions["future"]
    ids = versions["times"]["member_id"].drop_duplicates()
    for name in CLINICAL:       # home late rows go only to members with a visible home reading; kiosk rows reach all
        late = future[name].loc[future[name]["available_time"] == C + SECOND, "member_id"]
        assert ids.isin(late).all(), name


def test_row_order_does_not_change_features(adapted):
    """Determinism: the same tables in a shuffled row order give identical features."""
    t, C = adapted["tables"], CUTS[1]
    times = as_of_times(t, C)
    rng = np.random.default_rng(5)
    shuffled = {n: df.iloc[rng.permutation(len(df))].reset_index(drop=True) for n, df in t.items()}
    for task in TASKS:
        pd.testing.assert_frame_equal(features(t, times, task, 0), features(shuffled, times, task, 0))
