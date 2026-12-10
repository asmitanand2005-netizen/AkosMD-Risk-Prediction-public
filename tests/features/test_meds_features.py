"""Step 5e: the medication features on hand-built members (design sections 4 and 5; F6, F9, F12), the
banned-drug test (guide 8.6) and drug selection by class, never by raw ATC prefix."""
import math

import pandas as pd
import pytest

from akosmd_risk.drugs import classify
from akosmd_risk.features.asof import pairs_from
from akosmd_risk.features.catalogue import CALCULATORS, build_features, load_catalogue, register_families

from label_builders import DAYS, at, dispensing, tables

T = at("2024-03-01 10:00")
NAN = float("nan")
CAT = {e["name"]: e for e in load_catalogue()["features"]}
register_families()
MEDS = sorted(n for n, e in CAT.items() if e["family"] == "meds")

TELMISARTAN, AMLODIPINE, HCTZ, METOPROLOL, RAMIPRIL = "C09CA07", "C08CA01", "C03AA03", "C07AB02", "C09AA05"
ATORVASTATIN, PREDNISOLONE, OLANZAPINE, LITHIUM = "C10AA05", "H02AB06", "N05AH03", "N05AN01"
IBUPROFEN, GLUCOSAMINE, METFORMIN, LOSARTAN = "M01AE01", "M01AX05", "A10BA02", "C09CA01"
CHLORTHALIDONE, TACROLIMUS = "C03BA04", "L04AD02"


def rx(days_before, atc, line, product_type="drug", member_id="M1"):
    """A dispensing delivered exactly `days_before` days before T. Each component of a line gets its own
    molecule name (its ATC code), as a combination brand's rows do."""
    row = dispensing("2024-01-01 00:00", atc, line, molecule=atc, member_id=member_id, product_type=product_type)
    row["event_time"] = row["available_time"] = T - days_before * DAYS
    return row


def feature(name, rows=(), index_times=(T,), gap_days=0):
    p = pairs_from(pd.DataFrame({"member_id": ["M1"] * len(index_times), "index_time": list(index_times)}), gap_days)
    t = tables(prescriptions=list(rows))
    t["members"] = t["members"].drop(columns=["left_at"])
    return CALCULATORS[name](t, p[["member_id", "as_of"]], CAT[name]).tolist()


def same(a, b):
    return all((math.isnan(x) and math.isnan(y)) if isinstance(x, float) and isinstance(y, float)
               and (math.isnan(x) or math.isnan(y)) else x == pytest.approx(y) for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------- both tasks and diabetes

def test_statin_flag_in_its_window():
    assert feature("rx_statin", [rx(100, ATORVASTATIN, "L1")]) == [1]
    assert feature("rx_statin", [rx(400, ATORVASTATIN, "L1")]) == [0]           # outside 365 days
    assert feature("rx_statin") == [0]


def test_only_dispensings_count_not_teleconsult_prescriptions():
    """A prescription written at a teleconsult says what a doctor advised, not what the member received."""
    written = dict(rx(10, ATORVASTATIN, "C1"), rx_source="teleconsult_rx")
    assert feature("rx_statin", [written]) == [0]


def test_bp_treated_uses_d7s_list_with_multi_use_classes():
    assert feature("rx_bp_treated", [rx(10, METOPROLOL, "L1")]) == [1]        # a beta-blocker counts (C07)
    assert feature("rx_bp_treated", [rx(10, ATORVASTATIN, "L1")]) == [0]
    assert feature("rx_bp_treated", [rx(200, TELMISARTAN, "L1")]) == [0]      # outside 180 days


def test_glucose_raising_counts_lines_of_the_f12_classes_and_not_lithium():
    rows = [rx(10, HCTZ, "L1"), rx(20, METOPROLOL, "L2"), rx(30, PREDNISOLONE, "L3"), rx(40, OLANZAPINE, "L4"),
            rx(50, LITHIUM, "L5"), rx(60, ATORVASTATIN, "L6"), rx(70, CHLORTHALIDONE, "L7"), rx(80, TACROLIMUS, "L8")]
    assert feature("rx_glucose_raising_n", rows) == [6]                         # lithium is a mood stabiliser
    combo = [rx(10, TELMISARTAN, "L1"), rx(10, HCTZ, "L1")]                     # one line, two components
    assert feature("rx_glucose_raising_n", combo) == [1]
    both = [rx(10, METOPROLOL, "L1"), rx(10, HCTZ, "L1")]                       # two matching components
    assert feature("rx_glucose_raising_n", both) == [1]


def test_classes_count_distinct_classes_without_a10_or_strips():
    rows = [rx(10, TELMISARTAN, "L1"), rx(20, TELMISARTAN, "L2"), rx(30, ATORVASTATIN, "L3"),
            rx(40, PREDNISOLONE, "L4"), rx(50, METFORMIN, "L5"), rx(60, None, "L6", product_type="diabetes_supply")]
    assert feature("rx_classes_n", rows) == [3]                                 # arb, statin, glucocorticoid


# ---------------------------------------------------------------- hypertension

def test_bp_classes_count_a_combination_brand_as_two_classes():
    rows = [rx(10, TELMISARTAN, "L1"), rx(10, AMLODIPINE, "L1"), rx(40, HCTZ, "L2"), rx(50, ATORVASTATIN, "L3")]
    assert feature("rx_bp_classes_180", rows) == [3]
    assert feature("rx_bp_classes_180", [rx(10, TELMISARTAN, "L1"), rx(40, LOSARTAN, "L2")]) == [1]   # two ARBs


def test_days_since_the_last_bp_dispensing():
    assert feature("rx_bp_days_since_last", [rx(400, TELMISARTAN, "L1"), rx(12, AMLODIPINE, "L2")]) == [pytest.approx(12)]
    assert same(feature("rx_bp_days_since_last", [rx(12, ATORVASTATIN, "L1")]), [NAN])
    assert feature("rx_bp_days_since_last", [rx(700, TELMISARTAN, "L1")]) == [pytest.approx(700)]   # no window
    assert same(feature("rx_bp_days_since_last", [rx(-1, TELMISARTAN, "L1")]), [NAN])     # delivered after T


def test_blocks_count_30_day_blocks_with_a_bp_dispensing():
    """Deliveries 5 and 20 days before T fall in block 0, 45 in block 1, 179 and exactly 180 in block 5 (the
    window's closed start), 200 outside: three blocks."""
    rows = [rx(d, TELMISARTAN, f"L{d}") for d in (5, 20, 45, 179, 180, 200)]
    assert feature("rx_bp_blocks_dispensed_180", rows) == [3]
    assert feature("rx_bp_blocks_dispensed_180") == [0]
    # exactly 30 days before T starts block 1
    assert feature("rx_bp_blocks_dispensed_180", [rx(29, TELMISARTAN, "L1"), rx(30, TELMISARTAN, "L2")]) == [2]


def test_new_start_and_its_boundaries():
    assert feature("rx_bp_new_start_180", [rx(10, TELMISARTAN, "L1")]) == [1]
    assert feature("rx_bp_new_start_180", [rx(10, TELMISARTAN, "L1"), rx(200, TELMISARTAN, "L2")]) == [0]
    assert feature("rx_bp_new_start_180", [rx(180, TELMISARTAN, "L1")]) == [1]   # exactly 180 days: recent
    assert feature("rx_bp_new_start_180", [rx(360, TELMISARTAN, "L1")]) == [0]   # exactly 360 days: earlier
    assert feature("rx_bp_new_start_180", [rx(361, TELMISARTAN, "L1")]) == [1]   # outside both


def test_class_added_needs_an_earlier_period():
    earlier = [rx(250, TELMISARTAN, "L1")]
    assert feature("rx_bp_class_added_180", earlier + [rx(30, TELMISARTAN, "L2"), rx(30, AMLODIPINE, "L2")]) == [1]
    assert feature("rx_bp_class_added_180", earlier + [rx(30, TELMISARTAN, "L2")]) == [0]
    assert feature("rx_bp_class_added_180", earlier) == [0]                      # nothing recent, nothing added
    assert same(feature("rx_bp_class_added_180", [rx(30, AMLODIPINE, "L2")]), [NAN])
    # a new class counts, a new molecule of a class already taken does not
    assert feature("rx_bp_class_added_180", earlier + [rx(30, RAMIPRIL, "L3")]) == [1]   # ace inhibitor
    assert feature("rx_bp_class_added_180", earlier + [rx(30, LOSARTAN, "L3")]) == [0]   # another ARB: a switch


def test_nsaids_by_class_not_glucosamine():
    assert feature("rx_nsaid_n", [rx(10, IBUPROFEN, "L1"), rx(20, IBUPROFEN, "L2"), rx(30, GLUCOSAMINE, "L3")]) == [2]


def test_glucose_lowering_for_hypertension():
    assert feature("rx_glucose_lowering", [rx(10, METFORMIN, "L1")]) == [1]
    assert feature("rx_glucose_lowering", [rx(10, None, "L1", product_type="diabetes_supply")]) == [0]


# ---------------------------------------------------------------- the banned-drug test and classes, not prefixes

def test_no_diabetes_feature_sees_a10_drugs_or_strips():
    """Guide 8.6: every diabetes feature is the same with or without A10 dispensings and strips (they are
    removed before any feature is computed), and no diabetes catalogue entry names a glucose-lowering class."""
    base = [rx(10, TELMISARTAN, "L1"), rx(20, ATORVASTATIN, "L2"), rx(30, HCTZ, "L3"), rx(200, METOPROLOL, "L4")]
    banned = [rx(5, METFORMIN, "L5"), rx(15, "A10BB12", "L6"), rx(25, None, "L7", product_type="diabetes_supply"),
              rx(15, "A10BH01", "L8")]
    p = pd.DataFrame({"member_id": ["M1"], "index_time": [T]})
    without, with_ = (build_features(tables(prescriptions=r), p, "diabetes") for r in (base, base + banned))
    pd.testing.assert_frame_equal(without, with_)
    a10_classes = {classify(c) for c in ("A10A", "A10BA02", "A10BB12", "A10BF01", "A10BG03", "A10BH01", "A10BJ02",
                                         "A10BK01", "A10BX02")}
    for name, e in CAT.items():
        if "diabetes" in e["tasks"] and e["family"] == "meds":
            concept = e.get("concept") or []
            concept = [concept] if isinstance(concept, str) else concept
            assert not set(concept) & (a10_classes | {"diabetes_supply"}), name


def test_diabetes_features_read_no_a10_or_strip_rows():
    """The removal itself, checked on the rows every diabetes feature starts from: a strip has no drug class,
    so no feature today could count one, but a later feature (say, any dispensing) could."""
    from akosmd_risk.features.meds import _rx
    rows = [rx(10, TELMISARTAN, "L1"), rx(20, METFORMIN, "L2"), rx(30, None, "L3", product_type="diabetes_supply")]
    p = pairs_from(pd.DataFrame({"member_id": ["M1"], "index_time": [T]}), 0)[["member_id", "as_of"]]
    t = tables(prescriptions=rows)
    assert _rx(t, p, {"tasks": ["diabetes"]}, 365)["rx_line_id"].tolist() == ["L1"]
    assert sorted(_rx(t, p, {"tasks": ["hypertension"]}, 365)["rx_line_id"]) == ["L1", "L2", "L3"]


def test_glucose_lowering_concept_is_every_a10_class():
    """The concept is typed in the catalogue; it must stay equal to the classes configs/atc_classes.csv gives the
    A10 prefixes, the same prefix the diabetes ban removes."""
    from akosmd_risk.drugs import atc_classes
    a10 = {c for prefix, c in atc_classes().items() if prefix.startswith("A10")}
    assert set(CAT["rx_glucose_lowering"]["concept"]) == a10


def test_drugs_are_selected_by_class_never_by_raw_prefix():
    """N05A also matches lithium and M01A glucosamine; selecting by class keeps them out. Every drug concept in
    the catalogue is a class name from configs/atc_classes.csv, not an ATC code."""
    assert feature("rx_glucose_raising_n", [rx(10, LITHIUM, "L1")]) == [0]
    assert feature("rx_nsaid_n", [rx(10, GLUCOSAMINE, "L1")]) == [0]
    from akosmd_risk.drugs import atc_classes
    known = set(atc_classes().values())
    for name in MEDS:
        concept = CAT[name].get("concept")
        if concept is None:
            continue
        concept = [concept] if isinstance(concept, str) else concept
        assert set(concept) <= known, (name, set(concept) - known)


def test_many_pairs_give_each_pair_its_own_values():
    """Two index times of one member side by side, and a second member in between, computed together equal each
    computed alone."""
    rows = [rx(10, TELMISARTAN, "L1"), rx(250, AMLODIPINE, "L2"), rx(400, ATORVASTATIN, "L3"),
            rx(20, HCTZ, "M2L1", member_id="M2")]
    from label_builders import member
    t = tables(members=[member("M1"), member("M2")], prescriptions=rows)
    t["members"] = t["members"].drop(columns=["left_at"])
    order = pd.DataFrame({"member_id": ["M1", "M2", "M1"], "index_time": [T - 100 * DAYS, T, T]})
    p = pairs_from(order)[["member_id", "as_of"]]
    for name in MEDS:
        together = CALCULATORS[name](t, p, CAT[name]).tolist()
        alone = [CALCULATORS[name](t, p.iloc[[i]].reset_index(drop=True), CAT[name]).tolist()[0] for i in range(3)]
        assert same(together, alone), name
