"""Step 2d: the care layer."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from akosmd_risk.drugs import classify, drug_dictionary
from akosmd_risk.synth.body import simulate_body
from akosmd_risk.synth.care import (DM_ADD, DM_FIRST, HTN_ADD, HTN_FIRST, PREVALENT_DX_DAYS, STEROID_CONSULTS,
                                    STEROIDS, _MemberCare, bp_add_options, simulate_care)
from akosmd_risk.synth.care_metrics import CARE_TARGETS, care_metrics
from akosmd_risk.synth.config import load_config, window
from akosmd_risk.synth.population import make_population
from akosmd_risk.synth.targets import within_tolerance


def run(n=1_500, seed=31):
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = n, seed
    members = make_population(cfg)
    body = simulate_body(cfg, members)
    return cfg, members, body, simulate_care(cfg, members, body)


@pytest.fixture(scope="module")
def sim():
    return run()


EVENT_TIMES = {          # table: (event time, time it became visible)
    "labs": ("collected_at", "reported_at"),
    "kiosk": ("measured_at", "synced_at"),
    "home_bp": ("reading_at", "uploaded_at"),
    "consults": ("consult_at", "note_closed_at"),
    "pharmacy": ("ordered_at", "delivered_at"),
}


# ---------------------------------------------------------------- reproducibility

def test_same_seed_same_care():
    *_, a = run(n=300, seed=4)
    *_, b = run(n=300, seed=4)
    for name in EVENT_TIMES:
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))


def test_one_members_care_does_not_depend_on_others():
    *_, small = run(n=300, seed=4)
    *_, large = run(n=301, seed=4)
    for name in EVENT_TIMES:
        s, l = getattr(small, name), getattr(large, name)
        pd.testing.assert_frame_equal(s, l[l["member_idx"] < 300].reset_index(drop=True))


# ---------------------------------------------------------------- timing rules

@pytest.mark.parametrize("table", list(EVENT_TIMES))
def test_events_inside_membership_and_visible_after_they_happen(sim, table):
    cfg, members, body, care = sim
    _, end = window(cfg)
    df = getattr(care, table)
    assert len(df) > 0
    event, visible = EVENT_TIMES[table]
    joined = df["member_idx"].map(members.set_index("member_idx")["joined_at"])
    stop = df["member_idx"].map(members.set_index("member_idx")["left_at"].fillna(end))
    assert (df[event] >= joined).all(), "nothing before joining"
    assert (df[event] <= stop).all(), "nothing after leaving or after the window"
    assert (df[visible] >= df[event]).all(), "visible only after it happened"
    assert str(df[event].dt.tz) == "UTC" and str(df[visible].dt.tz) == "UTC"


def test_home_readings_are_morning_or_evening_indian_time(sim):
    """Morning 06:00 to 10:00 or evening 17:00 to 22:00; keeping readings a minute
    apart can push one just past 10:00 or 22:00, hence hours 10 and 22."""
    *_, care = sim
    hours = care.home_bp["reading_at"].dt.tz_convert("Asia/Kolkata").dt.hour
    assert hours.isin([6, 7, 8, 9, 10, 17, 18, 19, 20, 21, 22]).all()
    assert hours.isin([10, 22]).mean() < 0.01


def test_home_readings_are_at_least_a_minute_apart(sim):
    *_, care = sim
    h = care.home_bp.sort_values(["member_idx", "reading_at"])
    gaps = h.groupby("member_idx")["reading_at"].diff().dropna()
    assert (gaps >= pd.Timedelta(seconds=60)).all()


# ---------------------------------------------------------------- diagnosis needs confirmation

def test_every_new_diabetes_diagnosis_follows_a_confirming_repeat_test(sim):
    cfg, members, body, care = sim
    g = cfg["body"]["glycaemia"]
    dx = care.consults[care.consults["reason"] == "dm_diagnosis"]
    assert len(dx) > 0
    labs = care.labs[care.labs["reason"] == "repeat_confirm"]
    for _, row in dx.iterrows():
        # The latest confirming test fully reported before the diagnosis, and at most 8 days before it.
        mine = labs[(labs["member_idx"] == row["member_idx"]) & (labs["reported_at"] <= row["consult_at"])]
        assert len(mine) > 0, row["member_idx"]
        mine = mine[mine["collected_at"] == mine["collected_at"].max()]
        assert mine["reported_at"].max() >= row["consult_at"] - pd.Timedelta(days=8), row["member_idx"]
        diabetic = ((mine["test"] == "hba1c") & (mine["value"] >= g["onset_level"])) | \
                   ((mine["test"] == "fpg") & (mine["value"] >= g["fpg_onset"]))
        assert diabetic.any(), row["member_idx"]


def test_every_new_hypertension_diagnosis_follows_a_followup(sim):
    *_, care = sim
    c = care.consults
    for _, row in c[c["reason"] == "htn_diagnosis"].iterrows():
        before = c[(c["member_idx"] == row["member_idx"]) & (c["reason"] == "htn_followup")
                   & (c["consult_at"] < row["consult_at"])]
        assert len(before) > 0, row["member_idx"]


def test_known_conditions_are_noted_soon_after_joining(sim):
    _, members, _, care = sim
    known = care.consults[care.consults["reason"].isin(["dm_known", "htn_known"])]
    joined = known["member_idx"].map(members.set_index("member_idx")["joined_at"])
    days = (known["consult_at"] - joined).dt.total_seconds() / 86400
    assert days.between(5, 90).all()


# ---------------------------------------------------------------- medicines

def test_diabetes_medicines_only_after_diagnosis_or_pcos(sim):
    *_, care = sim
    dm_brands = set(DM_FIRST) | set(DM_ADD)
    orders = care.pharmacy[care.pharmacy["brand"].isin(dm_brands)]
    tr = care.truth.set_index("member_idx")
    for idx, first in orders.groupby("member_idx")["ordered_at"].min().items():
        t = tr.loc[idx]
        assert t["pcos_metformin"] or (pd.notna(t["dm_treat_at"]) and first >= t["dm_treat_at"]), idx


def test_bp_medicines_only_for_hypertension(sim):
    *_, care = sim
    bp_brands = set(HTN_FIRST) | set(HTN_ADD)
    who = set(care.pharmacy.loc[care.pharmacy["brand"].isin(bp_brands), "member_idx"])
    treated = set(care.truth.loc[care.truth["htn_treat_at"].notna(), "member_idx"])
    assert who <= treated


def test_every_brand_is_in_the_drug_dictionary(sim):
    *_, care = sim
    assert set(care.pharmacy["brand"]) <= set(drug_dictionary()["brand"])


def test_treatment_lowers_true_bp(sim):
    """Among treated members, months while taking have lower true BP than lapsed months."""
    *_, care = sim
    tb = care.treated_bp
    assert tb["taking"].any() and (~tb["taking"]).any()
    assert tb.loc[tb["taking"], "true_sbp"].mean() < tb.loc[~tb["taking"], "true_sbp"].mean() - 3


def test_no_chronic_medicine_ordered_during_a_lapse(sim):
    """Lapsed members stop ordering: missing refills are the signal the hypertension
    model is meant to learn from (design 6.3)."""
    *_, care = sim
    chronic = set(DM_FIRST) | set(DM_ADD) | set(HTN_FIRST) | set(HTN_ADD)
    orders = care.pharmacy[care.pharmacy["brand"].isin(chronic)]
    lapses = care.lapses.copy()
    lapses["lapse_end"] = lapses["lapse_end"].fillna(pd.Timestamp("2100-01-01", tz="UTC"))
    joined = orders.merge(lapses, on="member_idx")
    # Lapses start and end at month boundaries; an order inside a lapse month range is a bug.
    inside = (joined["ordered_at"] >= joined["lapse_start"]) & (joined["ordered_at"] < joined["lapse_end"])
    assert len(lapses) > 50
    assert not inside.any(), joined.loc[inside, ["member_idx", "brand", "ordered_at", "lapse_start"]].head()


def test_lapses_are_well_formed(sim):
    *_, care = sim
    closed = care.lapses.dropna(subset=["lapse_end"])
    assert (closed["lapse_end"] > closed["lapse_start"]).all()
    assert set(care.lapses["member_idx"]) <= set(care.truth.loc[care.truth["adherence"].notna(), "member_idx"])


# ---------------------------------------------------------------- targets

@pytest.mark.parametrize("seed", [17, 5])
def test_care_targets(seed):
    """Targets met, or a named near-miss within its accepted slack (targets.py)."""
    cfg, members, body, care = run(n=5_000, seed=seed)
    m = care_metrics(cfg, members, body, care)
    for key, (lo, hi) in CARE_TARGETS.items():
        assert within_tolerance(key, m[key], lo, hi), (key, m[key])


# ---------------------------------------------------------------- review fixes (step 2d)

def ist_hours(times):
    t = times.dt.tz_convert("Asia/Kolkata")
    return t.dt.hour + t.dt.minute / 60


def test_lab_samples_are_taken_in_the_morning_indian_time(sim):
    """Fasting samples: check-ups and repeat tests are collected 07:00 to 11:00 Indian time."""
    *_, care = sim
    h = ist_hours(care.labs["collected_at"])
    assert len(h) > 0 and h.between(7, 11).all()
    assert care.labs["reason"].str.startswith("repeat").any()


def test_kiosk_readings_in_daytime_indian_time(sim):
    *_, care = sim
    """Kiosks are used 07:00 to 19:30 Indian time (check-up camps start early); only an
    event pushed just past a member's joining time may fall outside."""
    h = ist_hours(care.kiosk["measured_at"])
    assert h.between(7, 19.5).mean() > 0.995


def test_planned_teleconsults_in_working_hours_indian_time(sim):
    """Every teleconsult except acute ones falls 09:00 to 20:00 Indian time
    (a member's joining day may push one just after joining, hence the small share)."""
    *_, care = sim
    planned = care.consults[care.consults["reason"] != "acute"]
    h = ist_hours(planned["consult_at"])
    assert len(planned) > 0 and h.between(9, 20).mean() > 0.99


def test_acute_consult_rate_matches_config(sim):
    """Events are drawn per month in proportion to the time a member was enrolled,
    so partial months at joining and leaving count only partly."""
    cfg, members, _, care = sim
    _, end = window(cfg)
    years = ((members["left_at"].fillna(end) - members["joined_at"]).dt.total_seconds() / (365.25 * 86400)).sum()
    rate = (care.consults["reason"] == "acute").sum() / years
    assert abs(rate / cfg["care"]["acute_consults_per_year"] - 1) < 0.08, rate


def test_leaving_month_counts_only_the_enrolled_part():
    """In the month a member leaves, acute consults follow the yearly rate over the days
    still enrolled. Using the whole month's rate would roughly double them."""
    cfg, members, body, care = run(n=4_000, seed=8)
    months = pd.DatetimeIndex(body.months)
    m = members[members["left_at"].notna()].copy()
    m["month_start"] = months[months.searchsorted(m["left_at"], side="right") - 1]
    m["start"] = np.maximum(m["month_start"], m["joined_at"])
    years = ((m["left_at"] - m["start"]).dt.total_seconds() / (365.25 * 86400)).clip(lower=0).sum()
    acute = care.consults[care.consults["reason"] == "acute"].merge(m[["member_idx", "start"]], on="member_idx")
    count = (acute["consult_at"] >= acute["start"]).sum()
    ratio = count / (years * cfg["care"]["acute_consults_per_year"])
    assert 0.6 < ratio < 1.4, (count, ratio)


def test_members_treated_at_joining_start_with_full_medicine_effect():
    """Known diabetics on metformin at joining have had it for years: an HbA1c in
    their first 90 days, before any lapse, is already lower by the full drug effect.
    (Building up from zero over 3 months would give at most 70% of it by then.)"""
    cfg, members, body, care = run(n=4_000, seed=8)
    tr = care.truth.set_index("member_idx")
    known = tr.index[tr["dm_known_at_join"]]
    first_lapse = care.lapses.groupby("member_idx")["lapse_start"].min()
    labs = care.labs[(care.labs["test"] == "hba1c") & care.labs["member_idx"].isin(known)]
    months = body.months
    pos = {idx: i for i, idx in enumerate(members["member_idx"])}
    gaps = []
    for idx, rows in labs.groupby("member_idx"):
        first = rows.sort_values("collected_at").iloc[0]
        joined = members.loc[members["member_idx"] == idx, "joined_at"].iloc[0]
        lapse = first_lapse.get(idx, pd.Timestamp("2100-01-01", tz="UTC"))
        if first["collected_at"] >= lapse or first["collected_at"] > joined + pd.Timedelta(days=90):
            continue
        col = int(np.searchsorted(months, first["collected_at"], side="right") - 1)
        untreated = body.glyc_trend[pos[idx], col] + body.glyc_fluct[pos[idx], col]
        gaps.append(untreated - first["value"])
    assert len(gaps) >= 10, len(gaps)
    full = cfg["care"]["dm_drug_effects"][0]
    assert np.mean(gaps) > 0.85 * full, (np.mean(gaps), full)


def test_share_of_months_taking_follows_adherence(sim):
    """Taking and lapsed months follow a two-state chain whose long-run share taking
    equals each member's adherence, including members with very low adherence."""
    *_, care = sim
    tb = care.treated_bp.groupby("member_idx").agg(share=("taking", "mean"), months=("taking", "size"))
    tb = tb[tb["months"] >= 24].join(care.truth.set_index("member_idx")["adherence"])
    assert len(tb) > 50
    assert np.corrcoef(tb["share"], tb["adherence"])[0, 1] > 0.6
    low = tb[tb["adherence"] < 0.3]
    assert len(low) > 5 and low["share"].mean() < 0.4, low["share"].mean()


@pytest.mark.parametrize("brands, reason", [(DM_ADD, "dm_intensify"), (HTN_ADD, "htn_intensify")])
def test_second_drugs_are_added_at_a_consult(sim, brands, reason):
    """A second drug is only ever added at an intensification teleconsult, before it is ordered."""
    *_, care = sim
    c = care.consults[care.consults["reason"] == reason]
    adds = care.pharmacy[care.pharmacy["brand"].isin(brands)].groupby("member_idx")["ordered_at"].min()
    assert len(adds) > 0
    for idx, first in adds.items():
        assert (c.loc[c["member_idx"] == idx, "consult_at"] <= first).any(), idx


def _molecules_and_classes():
    d = drug_dictionary()
    return (d.groupby("brand")["molecule"].agg(set).to_dict(),
            {b: {classify(a) for a in atcs} for b, atcs in d.groupby("brand")["atc"]})


def test_bp_add_options_by_hand():
    """Worked by hand from configs/drug_dictionary.csv: telmisartan (ARB) rules out Telma-AM 40 (same
    molecule) and Cardace 5 (ACE inhibitor); losartan (ARB) rules out Telma-AM 40 (a second ARB) and Cardace 5;
    amlodipine rules out the three amlodipine brands; metoprolol, no RAAS blocker, rules out nothing."""
    telma = ("Amlokind 5", "Stamlo 5", "Aquazide 12.5", "Met XL 50")
    assert bp_add_options(("Telma 40",)) == telma
    assert bp_add_options(("Tazloc 40",)) == telma
    assert bp_add_options(("Amlong 5",)) == ("Aquazide 12.5", "Met XL 50", "Cardace 5")
    assert bp_add_options(("Losar 50",)) == telma
    assert bp_add_options(("Repace 50",)) == telma
    assert bp_add_options(("Met XL 50",)) == ("Amlokind 5", "Stamlo 5", "Telma-AM 40", "Aquazide 12.5", "Cardace 5")
    assert bp_add_options(("Cardace 5",)) == ("Amlokind 5", "Stamlo 5", "Aquazide 12.5", "Met XL 50")


@pytest.mark.parametrize("first", HTN_FIRST)
def test_every_first_bp_drug_leaves_an_add_on(first):
    assert len(bp_add_options((first,))) >= 2


def test_second_bp_drug_never_repeats_a_molecule_or_adds_a_second_raas_blocker(sim):
    """On the simulation itself: the BP brands each member is ever given share no molecule, and no
    member gets two RAAS blockers (two ARBs, or an ARB and an ACE inhibitor)."""
    *_, care = sim
    molecules, classes = _molecules_and_classes()
    bp = care.pharmacy[care.pharmacy["brand"].isin(set(HTN_FIRST) | set(HTN_ADD))]
    pairs = bp.groupby("member_idx")["brand"].agg(lambda b: sorted(set(b)))
    two = pairs[pairs.map(len) == 2]
    assert len(two) > 20
    assert pairs.map(len).max() == 2
    for idx, (a, b) in two.items():
        assert not molecules[a] & molecules[b], (idx, a, b)
        raas = {"arb", "ace_inhibitor"}
        assert not (classes[a] & raas and classes[b] & raas), (idx, a, b)


def test_pcos_member_diagnosed_later_is_treated_from_diagnosis(sim):
    """Her PCOS metformin becomes diabetes treatment at diagnosis, so dm_treat_at is set there."""
    *_, care = sim
    tr = care.truth
    later = tr[tr["pcos_metformin"] & tr["dm_dx_at"].notna()]
    assert len(later) > 0
    assert (later["dm_treat_at"] == later["dm_dx_at"]).all()
    assert tr.loc[tr["pcos_metformin"] & tr["dm_dx_at"].isna(), "dm_treat_at"].isna().all()


@pytest.mark.parametrize("disease, known", [("dm", "dm_known_at_join"), ("htn", "htn_aware_at_join")])
def test_diagnosis_known_at_joining_lies_between_onset_and_joining(sim, disease, known):
    """Truth file: a diagnosis known at joining is never before the true onset, and before joining."""
    _, members, body, care = sim
    tr = care.truth.set_index("member_idx")
    k = tr[tr[known]]
    onset = body.members.set_index("member_idx").loc[k.index, f"{disease}_onset_at"]
    joined = members.set_index("member_idx").loc[k.index, "joined_at"]
    dx = k[f"{disease}_dx_at"]
    assert len(k) > 20
    assert (dx >= onset).all() and (dx < joined).all()
    # most draws were already after the onset and keep their 1 to 5 years before joining
    years = (joined - dx).dt.total_seconds() / (365.25 * 86400)
    assert ((years >= 365 / 365.25) & (years <= 5 * 365 / 365.25)).mean() > 0.5


def test_truth_dx_mapping_by_hand():
    """Joined 1 Jan 2024, true onset 1 Jan 2022 (730 days before). A draw of 1,460 days before joining is
    three quarters of the way through 365 to 1,825 and lies before the onset, so the truth gets onset plus
    0.75 x 730 days: the draw keeps its share of the range, counted from the onset. A draw of 400 days lies after the onset and is kept as drawn."""
    utc = lambda s: pd.Timestamp(s, tz="UTC")            # noqa: E731
    joined, onset = utc("2024-01-01"), utc("2022-01-01")
    me = SimpleNamespace(dm_known=True, htn_aware=False, joined=joined, i=0,
                         body=SimpleNamespace(members=pd.DataFrame({"dm_onset_at": [onset], "htn_onset_at": [onset]})))
    lo, hi = PREVALENT_DX_DAYS
    day = pd.Timedelta(days=1)
    drawn = joined - 1_460 * day
    share = (1_460 - lo) / (hi - lo)
    assert share == 0.75
    assert _MemberCare._truth_dx(me, drawn, "dm") == onset + 730 * day * 0.75
    assert _MemberCare._truth_dx(me, joined - 400 * day, "dm") == joined - 400 * day
    assert _MemberCare._truth_dx(me, drawn, "htn") == drawn          # not known at joining: left alone
    assert _MemberCare._truth_dx(me, None, "dm") is None


def test_pcos_metformin_only_for_younger_women(sim):
    cfg, members, _, care = sim
    pc = care.consults[care.consults["reason"] == "pcos_metformin"]
    m = members.set_index("member_idx")
    age = (pc["consult_at"] - pc["member_idx"].map(m["birth_date"])).dt.total_seconds() / (365.25 * 86400)
    assert (pc["member_idx"].map(m["sex"]) == "F").all()
    assert (age <= cfg["care"]["pcos_max_age"] + 0.2).all()


@pytest.mark.parametrize("a", [0.03, 0.1, 0.2, 0.5, 0.9])
def test_lapse_chain_long_run_share_taking_equals_adherence(a):
    """Two-state chain: share of months taking = p_end / (p_start + p_end) = a,
    with both probabilities valid, also where the usual formula would exceed 1."""
    from types import SimpleNamespace
    from akosmd_risk.synth.care import _MemberCare
    c = load_config()["care"]
    fake = SimpleNamespace(adherence=a, c=c)
    p_start, p_end = _MemberCare._lapse_probabilities(fake)
    assert 0 <= p_start <= 1 and 0 < p_end <= 1
    assert p_end / (p_start + p_end) == pytest.approx(a)


# ---------------------------------------------------------------- steroid orders (F12, step 5e)

def test_steroid_orders_follow_the_right_acute_consults(sim):
    """Every steroid order is a short course 10 to 300 minutes after an acute allergic rhinitis or back pain
    consult of the same member, and about the configured share of those consults gets one."""
    cfg, _, _, care = sim
    rx = care.pharmacy
    steroid = rx[rx["order_line_id"].str.startswith("OS")]
    assert set(rx.loc[rx["brand"].isin(STEROIDS), "order_line_id"].str[:2]) == {"OS"}
    assert len(steroid) > 50 and set(steroid["brand"]) == set(STEROIDS)
    d = drug_dictionary()
    assert set(d.loc[d["brand"].isin(STEROIDS), "atc"].map(classify)) == {"systemic_glucocorticoid"}
    c = care.consults[(care.consults["reason"] == "acute") & care.consults["text"].isin(STEROID_CONSULTS)]
    pairs = steroid.merge(c, on="member_idx")
    gap = (pairs["ordered_at"] - pairs["consult_at"]).dt.total_seconds() / 60
    matched = pairs[(gap >= 10) & (gap <= 300)]
    assert matched["order_line_id"].nunique() == len(steroid)
    share = len(steroid) / len(c)
    assert abs(share / cfg["care"]["acute_steroid_order"] - 1) < 0.2, share
    assert steroid["order_line_id"].is_unique and (steroid["delivered_at"] > steroid["ordered_at"]).all()


def test_steroid_orders_re_roll_nothing():
    """The steroid orders draw from their own row hashes and are appended last: at rate 0 and the configured
    rate every other care table is identical, and the other orders are the same rows in the same order."""
    cfg, members, body, care = run(n=800, seed=5)
    cfg["care"]["acute_steroid_order"] = 0
    care0 = simulate_care(cfg, members, body)
    for name in ("labs", "kiosk", "home_bp", "consults", "truth", "lapses", "treated_bp", "treatment"):
        pd.testing.assert_frame_equal(getattr(care0, name), getattr(care, name), obj=name)
    added = care.pharmacy["order_line_id"].str.startswith("OS")
    assert added.any() and not care0.pharmacy["order_line_id"].str.startswith("OS").any()
    assert added.to_numpy()[len(care0.pharmacy):].all()
    pd.testing.assert_frame_equal(care0.pharmacy, care.pharmacy[~added])
    # and in the raw export: every other file is identical, and every old order row is still there unchanged
    from akosmd_risk.synth.export import RAW_FILES, export_raw
    ex0, ex = export_raw(cfg, members, body, care0), export_raw(cfg, members, body, care)
    for name in RAW_FILES:
        if name != "pharmacy_orders.csv":
            pd.testing.assert_frame_equal(ex0.files[name], ex.files[name], obj=name)
    old, new = ex0.files["pharmacy_orders.csv"], ex.files["pharmacy_orders.csv"]
    both = old.merge(new, how="left", indicator=True)
    assert len(new) > len(old) and (both["_merge"] == "both").all()
