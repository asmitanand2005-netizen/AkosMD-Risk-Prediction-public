"""Step 5b: the as-of engine on hand-built rows (design sections 1 to 3 and 8)."""
import pandas as pd
import pytest

from akosmd_risk.features.asof import (count, days_since, home_sessions_at, kiosk_readings, lab_samples, largest, last,
                                       member_values, pairs_from, slope_per_year, spread, visible_rows,
                                       with_missing_indicators)
from akosmd_risk.features.catalogue import CALCULATORS, build_features, calculator, completeness, load_catalogue
from akosmd_risk.labels.bp import latest_synced

from label_builders import DAYS, DX, at, fpg, hba1c, home, kiosk, member, monthly, tables

T = at("2024-03-01 10:00")
SECOND = pd.Timedelta(seconds=1)


def pairs(index_times=(T,), member_id="M1", gap_days=0):
    return pairs_from(pd.DataFrame({"member_id": [member_id] * len(index_times), "index_time": list(index_times)}), gap_days)


def labs(*rows):
    return tables(labs=list(rows))["lab_results"]


# ---------------------------------------------------------------- the pairs (F1: the allow-list)

def test_only_member_and_index_time_are_taken_from_a_cohort():
    cohort = pd.DataFrame({"member_id": ["M1"], "index_time": [T], "label": [1], "age": [40], "onset_time": [T]})
    p = pairs_from(cohort)
    assert list(p.columns) == ["member_id", "index_time", "as_of"] and p["as_of"].iloc[0] == T


def test_duplicate_pairs_are_refused():
    with pytest.raises(ValueError, match="must appear once"):
        pairs_from(pd.DataFrame({"member_id": ["M1", "M1"], "index_time": [T, T]}))


# ---------------------------------------------------------------- visible at T, closed windows, the gap (rules 1, 2, 9)

def test_a_row_released_one_second_after_t_is_not_seen():
    """Guide 5.5's unit test for the as-of join."""
    rows = labs(hba1c(6.0, T - DAYS, released=T + SECOND), hba1c(5.5, T - 2 * DAYS, released=T))
    seen = visible_rows(pairs(), rows, 730)
    assert seen["value"].tolist() == [5.5]                                         # released exactly at T is visible


@pytest.mark.parametrize("offset, seen", [(pd.Timedelta(0), True), (SECOND, False)])
def test_the_window_is_closed_at_its_start(offset, seen):
    """F3: event_time in [T - W, T]."""
    rows = labs(hba1c(5.5, T - 730 * DAYS - offset, released=T - 700 * DAYS))
    assert (len(visible_rows(pairs(), rows, 730)) == 1) == seen


def test_the_gap_moves_the_as_of_time():
    rows = labs(hba1c(5.5, T - 20 * DAYS, released=T - 19 * DAYS), hba1c(6.0, T - 10 * DAYS, released=T - 9 * DAYS))
    p = pairs(gap_days=15)
    assert p["as_of"].iloc[0] == T - 15 * DAYS and visible_rows(p, rows, 730)["value"].tolist() == [5.5]


# ---------------------------------------------------------------- lab versions at T (rule 3; the Phase 3 design's own test)

def test_an_amended_sample_is_seen_at_its_version_visible_at_t_and_counted_once():
    c = T - 30 * DAYS
    rows = labs(hba1c(5.8, c, released=T + 5 * DAYS), hba1c(6.9, c, released=c + DAYS))       # later version first
    before = lab_samples(pairs(), rows, "4548-4", 730)
    after = lab_samples(pairs([T + 10 * DAYS]), rows, "4548-4", 730)
    assert before["value"].tolist() == [6.9] and after["value"].tolist() == [5.8]
    both = lab_samples(pairs([T, T + 10 * DAYS]), rows, "4548-4", 730)
    assert count(pairs([T, T + 10 * DAYS]), both).tolist() == [1, 1]


# ---------------------------------------------------------------- home sessions (rule 4, F7)

def test_a_session_never_spans_t_and_manual_readings_are_left_out():
    v = (home(T - pd.Timedelta(seconds=30), 130, 80, uploaded_minutes=0)
         + home(T + pd.Timedelta(seconds=30), 160, 100, uploaded_minutes=0)                 # after T
         + home(T - DAYS, 150, 95, uploaded_minutes=0, mode="manual"))
    s = home_sessions_at(pairs(), tables(vitals=v)["vitals"], 30)
    assert s["sbp"].tolist() == [130] and s["n_readings"].tolist() == [1]
    with_manual = home_sessions_at(pairs(), tables(vitals=v)["vitals"], 30, include_manual=True)
    assert sorted(with_manual["sbp"].tolist()) == [130, 150]


def test_a_reading_uploaded_after_t_is_not_in_a_session():
    v = home(T - pd.Timedelta(minutes=10), 130, 80, uploaded_minutes=60)                # uploaded 50 minutes after T
    assert home_sessions_at(pairs(), tables(vitals=v)["vitals"], 30).empty


# ---------------------------------------------------------------- aggregations (F4, F5)

def series_rows(values_days):
    return labs(*[hba1c(v, T - d * DAYS, released=T - d * DAYS + DAYS) for v, d in values_days])


def test_last_largest_and_count():
    p = pairs()
    rows = lab_samples(p, series_rows([(5.5, 400), (5.9, 30), (5.7, 200)]), "4548-4", 730)
    assert last(p, rows).tolist() == [5.9] and largest(p, rows).tolist() == [5.9] and count(p, rows).tolist() == [3]
    empty = rows.iloc[0:0]
    assert count(p, empty).tolist() == [0] and last(p, empty).isna().all()


def test_slope_per_year_needs_points_and_span():
    p = pairs()
    one_year = lab_samples(p, series_rows([(5.5, 400), (6.0, 400 - 365.25)]), "4548-4", 730)
    assert slope_per_year(p, one_year, min_points=2, min_span_days=180).round(6).tolist() == [0.5]
    close = lab_samples(p, series_rows([(5.5, 40), (6.0, 30)]), "4548-4", 730)
    assert slope_per_year(p, close, min_points=2, min_span_days=180).isna().all()        # 10 days apart: too short
    assert slope_per_year(p, close, min_points=3, min_span_days=0).isna().all()          # too few points


def test_spread_needs_points_and_span():
    p = pairs()
    glucose = labs(*[fpg(v, T - d * DAYS, released=T - d * DAYS + DAYS) for v, d in ((90, 400), (100, 200), (110, 30))])
    rows = lab_samples(p, glucose, "1558-6", 730)
    assert spread(p, rows, min_points=3, min_span_days=180).tolist() == [10.0]
    assert spread(p, rows, min_points=4, min_span_days=0).isna().all()


def test_days_since():
    p = pairs()
    rows = lab_samples(p, series_rows([(5.5, 40), (5.9, 30)]), "4548-4", 730)
    assert days_since(p, rows).tolist() == [30.0] and days_since(p, rows.iloc[0:0]).isna().all()


def test_missing_indicators_except_for_never_missing_features():
    f = pd.DataFrame({"a": [1.0, None], "n": [0, 2]})
    out = with_missing_indicators(f, never_missing=("n",))
    assert list(out.columns) == ["a", "a_missing", "n"] and out["a_missing"].tolist() == [0, 1]


def test_left_at_is_never_a_feature_input():
    t = tables(members=[member(left="2025-01-01 00:00")])
    with pytest.raises(ValueError, match="left_at is future information"):
        member_values(pairs(), t["members"], "left_at")
    assert member_values(pairs(), t["members"], "sex").tolist() == ["M"]


def test_row_order_does_not_change_anything():
    p = pairs([T, T + 40 * DAYS])
    rows = series_rows([(5.5, 400), (5.9, 30), (5.7, 200), (6.1, 5)])
    a = lab_samples(p, rows, "4548-4", 730)
    b = lab_samples(p, rows.sample(frac=1, random_state=3), "4548-4", 730)
    for agg in (last, largest, count):
        pd.testing.assert_series_equal(agg(p, a), agg(p, b))
    pd.testing.assert_series_equal(slope_per_year(p, a, 2, 180), slope_per_year(p, b, 2, 180))


# ---------------------------------------------------------------- the catalogue and the entry point

def test_the_committed_catalogue_loads():
    cat = load_catalogue()
    assert cat["catalogue_version"] == 1 and len(cat["hash"]) == 12


ENTRY = ("{name: x, tasks: [diabetes], family: f, source: s, aggregation: a, unit: u, clinical_rationale: r, "
         "leakage_notes: l, reviewed_by: user")


@pytest.mark.parametrize("text, message", [
    ("catalogue_version: 1\nfeatures:\n- " + ENTRY + ", colour: red}\n", r"unknown \['colour'\]"),
    ("catalogue_version: 1\nfeatures:\n- " + ENTRY + "}\n- " + ENTRY + "}\n", "names must be unique"),
    ("catalogue_version: 1\nfeatures:\n- " + ENTRY + ", window_days: -1}\n", "window_days must be a non-negative"),
    ("catalogue_version: 1\nfeatures:\n- " + ENTRY.replace("[diabetes]", "[asthma]") + "}\n", "unknown task"),
    ("features:\n- " + ENTRY + "}\n", "needs a catalogue_version")])
def test_a_bad_catalogue_is_refused(tmp_path, text, message):
    """Each bad catalogue is refused by its own check (outside review 4: a bare raises would also pass if
    another check fired first)."""
    bad = tmp_path / "f.yaml"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_catalogue(bad)


def test_build_features_reads_only_the_identifiers(tmp_path):
    """A label or any other cohort column cannot reach a feature: the calculators only ever see the pairs."""
    cat = tmp_path / "f.yaml"
    cat.write_text("catalogue_version: 1\nfeatures:\n- {name: test_hba1c_last, tasks: [diabetes], family: f, source: lab_results, "
                   "aggregation: last, window_days: 730, unit: '%', clinical_rationale: r, leakage_notes: l, reviewed_by: user}\n",
                   encoding="utf-8")
    cat.write_text(cat.read_text(encoding="utf-8") + "- {name: test_hba1c_n, tasks: [diabetes], family: f, source: lab_results, "
                   "aggregation: count, window_days: 730, never_missing: true, unit: tests, clinical_rationale: r, "
                   "leakage_notes: l, reviewed_by: user}\n", encoding="utf-8")
    seen = []

    @calculator("test_hba1c_last")
    def _(tables_, p, entry):
        seen.append((list(p.columns), list(tables_["members"].columns), p["as_of"].tolist()))
        return last(p, lab_samples(p, tables_["lab_results"], "4548-4", entry["window_days"]))

    @calculator("test_hba1c_n")
    def _(tables_, p, entry):
        return count(p, lab_samples(p, tables_["lab_results"], "4548-4", entry["window_days"]))

    try:
        t = tables(labs=[hba1c(5.6, T - 30 * DAYS), hba1c(6.0, T - 5 * DAYS)])
        cohort = pd.DataFrame({"member_id": ["M1"], "index_time": [T], "label": [1]})
        out = build_features(t, cohort, "diabetes", gap_days=15, catalogue=load_catalogue(cat))
        columns, member_columns, as_of = seen[0]
        assert columns == ["member_id", "as_of"] and "left_at" not in member_columns and as_of == [T - 15 * DAYS]
        assert list(out.columns) == ["member_id", "index_time", "test_hba1c_last", "test_hba1c_last_missing", "test_hba1c_n"]
        assert out["test_hba1c_last"].tolist() == [5.6] and out["test_hba1c_n"].tolist() == [1]   # the gap hides 6.0
        assert out.attrs["catalogue_hash"]
        report = completeness(out)
        assert report["feature"].tolist() == ["test_hba1c_last", "test_hba1c_n"] and report["share_missing"].tolist() == [0, 0]
    finally:
        CALCULATORS.pop("test_hba1c_last")
        CALCULATORS.pop("test_hba1c_n")


def test_a_catalogue_feature_without_a_calculator_is_refused(tmp_path):
    cat = tmp_path / "f.yaml"
    cat.write_text("catalogue_version: 1\nfeatures:\n- {name: nobody_computes_me, tasks: [diabetes], family: f, source: s, "
                   "aggregation: a, unit: u, clinical_rationale: r, leakage_notes: l, reviewed_by: user}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="features without a calculator"):
        build_features(tables(), pd.DataFrame({"member_id": ["M1"], "index_time": [T]}), "diabetes", catalogue=load_catalogue(cat))


# ---------------------------------------------------------------- the hypertension index reading's tie rule (F11)

def test_kiosk_readings_synced_together_give_one_index_date():
    from akosmd_risk.labels.hypertension import hypertension_labels
    v = kiosk(T - pd.Timedelta(minutes=30), 150, 95, synced_minutes=32) + kiosk(T - pd.Timedelta(minutes=10), 128, 82, synced_minutes=12)
    X = hypertension_labels(tables(vitals=v, diagnoses=DX, prescriptions=monthly())).index_dates
    assert len(X) == 1 and X.iloc[0]["sbp"] == 128                                    # the later reading
    assert kiosk_readings(tables(vitals=v)["vitals"])["available_time"].nunique() == 1


def test_index_dates_are_unique_on_the_adapted_export(adapted):
    from akosmd_risk.labels.diabetes import diabetes_labels
    from akosmd_risk.labels.hypertension import hypertension_labels
    for X in (diabetes_labels(adapted["tables"]).index_dates, hypertension_labels(adapted["tables"]).index_dates):
        assert not X.duplicated(["member_id", "index_time"]).any()


def test_last_is_the_latest_collected_not_the_latest_reported():
    """An older sample reported late is not the "last" result (trap: last chosen by available_time)."""
    p = pairs()
    rows = labs(hba1c(5.9, T - 30 * DAYS, released=T - 29 * DAYS), hba1c(5.4, T - 60 * DAYS, released=T - DAYS))
    assert last(p, lab_samples(p, rows, "4548-4", 730)).tolist() == [5.9]


# ---------------------------------------------------------------- review of step 5b

def test_index_time_must_be_a_time():
    with pytest.raises(ValueError, match="must be a time"):
        pairs_from(pd.DataFrame({"member_id": ["M1"], "index_time": [pd.NaT]}))


def test_several_members_and_pairs_from_a_filtered_cohort_line_up():
    """Two members with two index times each, from a cohort with a non-default index, rows shuffled, a gap."""
    t1, t2 = T, T + 60 * DAYS
    cohort = pd.DataFrame({"member_id": ["M1", "M2", "M1", "M2", "M9"], "index_time": [t1, t1, t2, t2, t1]},
                          index=[10, 11, 12, 13, 14]).iloc[[3, 0, 1, 2]]
    p = pairs_from(cohort, gap_days=15)
    t = tables(members=[member("M1", sex="F"), member("M2")],
               labs=[hba1c(5.5, T - 40 * DAYS, member_id="M1"), hba1c(6.1, T + 30 * DAYS, member_id="M1"),
                     hba1c(5.9, T - 20 * DAYS, member_id="M2")],
               vitals=home(T - 20 * DAYS, 130, 80, member_id="M1") + home(T + 30 * DAYS, 140, 88, member_id="M1"))
    rows = lab_samples(p, t["lab_results"].sample(frac=1, random_state=1), "4548-4", None)
    assert list(p["member_id"]) == ["M2", "M1", "M2", "M1"]
    assert last(p, rows).tolist() == [5.9, 5.5, 5.9, 6.1]
    assert count(p, rows).tolist() == [1, 1, 1, 2]
    assert days_since(p, rows).tolist() == [(t2 - 15 * DAYS - (T - 20 * DAYS)) / DAYS, 25.0, 5.0,
                                             (t2 - 15 * DAYS - (T + 30 * DAYS)) / DAYS]
    assert member_values(p, t["members"], "sex").tolist() == ["M", "F", "M", "F"]
    s = home_sessions_at(p, t["vitals"], None)
    assert s.groupby("q").size().to_dict() == {1: 1, 3: 2}                      # never merged across pairs


def test_the_index_reading_is_the_latest_synced_not_the_latest_taken():
    """F11: a reading synced late, though taken earlier, is the index reading at its own sync time; last()
    (by event time) would pick the other one."""
    v = kiosk(T - 3 * DAYS, 150, 95, synced_minutes=3 * 24 * 60) + kiosk(T - DAYS, 125, 80, synced_minutes=2)
    readings = kiosk_readings(tables(vitals=v)["vitals"])
    p = pairs([T])
    seen = visible_rows(p, readings, 365)
    assert latest_synced(seen, "q")["sbp"].tolist() == [150] and last(p, seen, "sbp").tolist() == [125]


def test_a_calculator_without_a_catalogue_entry_is_refused():
    @calculator("stray_feature")
    def _(tables_, p, entry):
        return p["as_of"]

    cohort = pd.DataFrame({"member_id": ["M1"], "index_time": [T]})
    try:     # no catalogue (configs/features.yaml), the same passed in as make_features does, an empty one
        for passed in (None, load_catalogue(), {"catalogue_version": 1, "features": [], "hash": "x"}):
            with pytest.raises(ValueError, match="without a catalogue entry"):
                build_features(tables(), cohort, "diabetes", catalogue=passed)
    finally:
        CALCULATORS.pop("stray_feature")


def test_a_misaligned_or_never_missing_violation_is_refused(tmp_path):
    cat = tmp_path / "f.yaml"
    cat.write_text("catalogue_version: 1\nfeatures:\n- {name: bad_index, tasks: [diabetes], family: f, source: s, aggregation: a, "
                   "unit: u, clinical_rationale: r, leakage_notes: l, reviewed_by: user}\n- {name: bad_missing, tasks: [diabetes], "
                   "family: f, source: s, aggregation: a, never_missing: true, unit: u, clinical_rationale: r, leakage_notes: l, "
                   "reviewed_by: user}\n", encoding="utf-8")

    @calculator("bad_index")
    def _(tables_, p, entry):
        return pd.Series([1.0], index=[99])

    @calculator("bad_missing")
    def _(tables_, p, entry):
        return pd.Series([float("nan")], index=p.index)

    try:
        cohort = pd.DataFrame({"member_id": ["M1"], "index_time": [T]})
        with pytest.raises(ValueError, match="one value per pair"):
            build_features(tables(), cohort, "diabetes", catalogue=load_catalogue(cat))
        CALCULATORS["bad_index"] = lambda tables_, p, entry: pd.Series([1.0], index=p.index)
        with pytest.raises(ValueError, match="never_missing"):
            build_features(tables(), cohort, "diabetes", catalogue=load_catalogue(cat))
    finally:
        CALCULATORS.pop("bad_index")
        CALCULATORS.pop("bad_missing")
