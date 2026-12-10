"""Step 4d: the one-per-period lottery, the flow tables and the reports of design sections 5 and 6."""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.labels.cohort import (cut_off_comparison, describe_at_index, event_rate, events_per_member,
                                       final_cohort, flow_steps, flow_table, follow_up_variants, lottery,
                                       metformin_only, one_per_period, period_of)
from akosmd_risk.labels.diabetes import DROP_CUT_OFF, DROP_EXTRACT, EXCLUSIONS, diabetes_labels
from akosmd_risk.labels.hypertension import hypertension_labels

from label_builders import at, checkup, consult, dispensing, member, tables
from test_hypertension import kiosk

UTC = "UTC"


def ts(text):
    return pd.Timestamp(text, tz=UTC)


def label_table(rows):
    """A small label table: (member, index time in UTC, status, label)."""
    X = pd.DataFrame(rows, columns=["member_id", "index_time", "status", "label"])
    X["index_time"] = pd.to_datetime(X["index_time"], utc=True)
    X["reason"] = np.where(X["status"] == "labelled", "", "item 1: known diabetes (code or text)")
    X["label"] = X["label"].astype("Int64")
    return X


# ---------------------------------------------------------------- periods and the lottery

def test_periods_are_indian_calendar_years_and_half_years():
    t = pd.Series([ts("2024-12-31 18:29:59"), ts("2024-12-31 18:30:00"), ts("2025-06-30 18:29:59"), ts("2025-06-30 18:30:00")])
    assert period_of(t, "diabetes").tolist() == ["2024", "2025", "2025", "2025"]
    assert period_of(t, "hypertension").tolist() == ["2024 H2", "2025 H1", "2025 H1", "2025 H2"]


def test_the_lottery_is_fixed_and_does_not_depend_on_other_candidates():
    a = lottery(pd.Series(["M1", "M2"]), pd.Series([ts("2024-02-02 09:00"), ts("2024-03-01 09:00")]))
    b = lottery(pd.Series(["M1"]), pd.Series([ts("2024-02-02 09:00")]))
    assert a[0] == b[0] and a[0] != a[1]
    # Pinned values: a pandas upgrade that changed the hash would silently change both cohorts.
    assert a.tolist() == [1518414572349256347, 5715657910897774203]


def test_one_index_date_per_member_and_period_among_labelled_only():
    X = label_table([("M1", "2024-02-02", "labelled", 0), ("M1", "2024-08-02", "labelled", 0),
                     ("M1", "2024-10-02", "excluded", None), ("M1", "2025-02-02", "labelled", 1),
                     ("M2", "2024-02-02", "labelled", 0)])
    C = final_cohort(X, "diabetes")
    chosen = C[C["sampled"]]
    assert chosen.groupby(["member_id", "period"]).size().eq(1).all() and len(chosen) == 3
    assert chosen["status"].eq("labelled").all()
    # the choice among M1's 2024 dates is the smaller lottery number
    two = X.iloc[:2]
    keys = lottery(two["member_id"], two["index_time"])
    m1_2024 = chosen.loc[(chosen["member_id"] == "M1") & (chosen["period"] == "2024"), "index_time"].tolist()
    assert m1_2024 == [two["index_time"].iloc[int(np.argmin(keys))]]


# ---------------------------------------------------------------- the flow table

def test_the_flow_table_counts_every_step_in_the_design_order():
    X = label_table([("M1", "2024-02-02", "labelled", 0), ("M1", "2024-08-02", "labelled", 1),
                     ("M2", "2024-02-02", "excluded", None)])
    C = final_cohort(X, "diabetes")
    F = flow_table(C, "diabetes", members_with_records=5).set_index("step")
    assert F.loc["candidate index dates", "index_dates_left"] == 3
    assert F.loc[f"excluded: {EXCLUSIONS['excl_known_diabetes']}", "removed"] == 1
    assert F.loc["not chosen by the one-per-period lottery", "removed"] == 1
    finals = F.loc[["final cohort, label 1", "final cohort, label 0"], "index_dates_left"].sum()
    assert finals == 1 and F.loc["members with at least one record", "members_left"] == 5
    order = [s for s in F.index if s.startswith(("excluded", "dropped", "not "))]
    design = [f"{st.replace('_', ' ')}: {r}" for st, r in flow_steps("diabetes")]
    assert order[:-1] == design                                       # the last is the lottery step


def test_an_unknown_reason_fails_the_flow_table():
    X = label_table([("M1", "2024-02-02", "excluded", None)])
    X.loc[0, "reason"] = "a reason no step knows"
    with pytest.raises(AssertionError):
        flow_table(final_cohort(X, "diabetes"), "diabetes", 1)


# ---------------------------------------------------------------- events and the member count

def test_event_rate_never_goes_below_zero_and_no_events_is_not_estimable():
    assert event_rate(pd.Series([0, 1, 0, 0]))["events_low"] == 0
    e = event_rate(pd.Series([0, 0, 0]))
    assert e["members_needed"] is None and e["events_low"] == 0 and e["members_needed_for_members"] is None


def test_members_needed_for_500_members_with_an_event():
    assert event_rate(pd.Series([0, 2, 0, 2]))["members_needed_for_members"] == 1000     # 500 x 4 / 2


def test_event_rate_and_members_needed():
    e = event_rate(pd.Series([0, 1, 0, 2]))
    assert (e["events"], e["members_with_event"], e["members_needed"]) == (3, 2, 667)     # 500 / 0.75, rounded up
    half = 1.959964 * pd.Series([0, 1, 0, 2]).std(ddof=1) / 2
    assert e["events_low"] == pytest.approx(4 * max(0.75 - half, 0)) and e["events_high"] == pytest.approx(4 * (0.75 + half))


def test_events_count_only_the_final_cohort():
    X = label_table([("M1", "2024-02-02", "labelled", 1), ("M1", "2024-08-02", "labelled", 1)])
    C = final_cohort(X, "diabetes")
    assert events_per_member(C, pd.Series(["M1", "M2"])).tolist() == [1, 0]


# ---------------------------------------------------------------- follow-up options (D20)

def test_follow_up_options_b_and_c():
    X = label_table([("M1", "2026-02-02", "dropped", None), ("M2", "2024-02-02", "labelled", 1),
                     ("M3", "2026-02-02", "dropped", None)])
    X.loc[[0, 2], "reason"] = DROP_EXTRACT
    X["onset_time"] = [ts("2026-05-01"), ts("2024-06-01"), pd.NaT]           # M3 has no outcome
    left = pd.Series([pd.NaT, ts("2024-09-01"), pd.NaT], index=X.index)
    V = follow_up_variants(X, "diabetes", left)
    a, b, c = (V[k] for k in V)
    assert a["sampled"].sum() == 1 and b["sampled"].sum() == 2 and b.loc[0, "label"] == 1
    assert b.loc[2, "status"] == "dropped"                            # option b keeps only positives
    assert c["sampled"].sum() == 0                                    # M2 left before the window ended


def test_cut_off_comparison_counts_by_year():
    X = label_table([("M1", "2025-08-02", "labelled", 0), ("M2", "2025-08-02", "dropped", None), ("M3", "2023-02-02", "labelled", 0)])
    X.loc[1, "reason"] = DROP_CUT_OFF
    cmp_ = cut_off_comparison(X, pd.Series(pd.NaT, index=X.index, dtype="datetime64[ns, UTC]"))
    assert cmp_.loc["2025"].tolist() == [1, 2] and cmp_.loc["2023"].tolist() == [0, 0]


# ---------------------------------------------------------------- reports from hand-built members

def test_describe_at_index_uses_rows_available_at_t():
    v = kiosk("2024-01-10 10:00", 120, 80)
    v += [{**v[0], "measure": "weight_kg", "value": 81.0, "unit": "kg"}, {**v[0], "measure": "height_cm", "value": 180.0, "unit": "cm"}]
    late = kiosk("2024-03-10 10:00", 120, 80)
    v += [{**late[0], "measure": "weight_kg", "value": 100.0, "unit": "kg"}]
    t = tables(labs=checkup("2024-02-01", 5.9, 92.0), vitals=v)
    X = diabetes_labels(t).index_dates
    d = describe_at_index(X, t, "diabetes").iloc[0]
    assert d["bmi"] == pytest.approx(81 / 1.8 ** 2) and d["prediabetic"] and not d["female"]


def test_describe_at_index_leaves_female_unknown_when_sex_is_not_recorded():
    """A null sex (decided 16 Oct 2026) is not counted as male: the report's female share is of those recorded."""
    t = tables(members=[member(sex=None)], labs=checkup("2024-02-01", 5.9, 92.0))
    d = describe_at_index(diabetes_labels(t).index_dates, t, "diabetes")
    assert len(d) and d["female"].isna().all()


def test_metformin_only_and_the_pcos_consult_first():
    w = member(sex="F")
    met = [dispensing("2023-06-01 18:00", "A10BA02", "O1", molecule="metformin")]
    pcos = [consult("2023-05-20 10:00", "E28.2", "PCOS / prediabetes - metformin advised")]
    t = tables(members=[w], labs=checkup("2024-02-01"), diagnoses=pcos, prescriptions=met)
    X = diabetes_labels(t).index_dates
    m = metformin_only(X, t).iloc[0]
    assert m["metformin_only"] and m["consult_first"]
    t = tables(members=[w], labs=checkup("2024-02-01"), diagnoses=pcos,
               prescriptions=met + [dispensing("2023-07-01 18:00", "A10BB12", "O2")])
    assert not metformin_only(diabetes_labels(t).index_dates, t).iloc[0]["metformin_only"]


# ---------------------------------------------------------------- integration on the adapted export

@pytest.mark.parametrize("task", ["diabetes", "hypertension"])
def test_final_cohorts_on_the_adapted_export(adapted, task):
    labels = diabetes_labels if task == "diabetes" else hypertension_labels
    C = final_cohort(labels(adapted["tables"]).index_dates, task)
    chosen = C[C["sampled"]]
    assert chosen["status"].eq("labelled").all() and chosen["label"].notna().all()
    assert chosen.groupby(["member_id", "period"]).size().eq(1).all()
    labelled = C[C["status"] == "labelled"]
    assert labelled.groupby(["member_id", "period"]).ngroups == len(chosen)
    F = flow_table(C, task, members_with_records=adapted["tables"]["members"]["member_id"].nunique()).set_index("step")
    assert F.loc["not chosen by the one-per-period lottery", "index_dates_left"] == len(chosen)
    assert F["removed"].sum() == len(C) - len(chosen)



# ---------------------------------------------------------------- review of step 4d

def test_follow_up_options_for_hypertension_use_the_completion_time():
    X = label_table([("M1", "2026-06-01", "dropped", None), ("M2", "2026-06-01", "dropped", None)])
    X["reason"] = "window ends after the extract"
    X["completed_time"] = [ts("2026-08-01"), pd.NaT]
    V = follow_up_variants(X, "hypertension", pd.Series(pd.NaT, index=X.index, dtype="datetime64[ns, UTC]"))
    b = list(V.values())[1]
    assert b.loc[0, "label"] == 1 and b.loc[1, "status"] == "dropped"


def test_cut_off_comparison_counts_a_leaver_under_the_uniform_rule():
    X = label_table([("M1", "2023-02-02", "labelled", 0)])
    left = pd.Series([ts("2024-03-20")], index=X.index)              # after T + 395 days, before T + 485 days
    assert cut_off_comparison(X, left).loc["2023"].tolist() == [0, 1]


@pytest.mark.parametrize("hba1c, fpg, prediabetic", [(5.7, 92.0, True), (5.6, 92.0, False), (6.5, 92.0, False),
                                                      (5.4, 100.0, True), (5.4, 99.0, False), (5.4, 126.0, False)])
def test_prediabetic_range_bounds(hba1c, fpg, prediabetic):
    t = tables(labs=checkup("2024-02-01", hba1c, fpg))
    d = describe_at_index(diabetes_labels(t).index_dates, t, "diabetes").iloc[0]
    assert bool(d["prediabetic"]) == prediabetic and d["glucose_tested"]


def test_a_later_lab_version_is_not_seen_at_t():
    from label_builders import hba1c
    labs = checkup("2024-02-01", 5.4, 92.0) + [hba1c(6.0, "2024-01-25 09:00", released="2024-02-20 10:00")]
    t = tables(labs=labs)
    X = diabetes_labels(t).index_dates
    assert not describe_at_index(X, t, "diabetes").iloc[0]["prediabetic"]


@pytest.mark.parametrize("extra, consult_first", [
    ([], True),
    ([consult("2023-08-01 10:00", "E11.9", "T2DM")], False),        # a diabetes code visible at T
    ([consult("2024-03-01 10:00", "E28.2", "PCOS")], True),          # a later consult changes nothing
])
def test_consult_first_needs_no_diabetes_evidence_at_t(extra, consult_first):
    w = member(sex="F")
    met = [dispensing("2023-06-01 18:00", "A10BA02", "O1", molecule="metformin")]
    pcos = [consult("2023-05-20 10:00", "E28.2", "PCOS / prediabetes - metformin advised")]
    t = tables(members=[w], labs=checkup("2024-02-01"), diagnoses=pcos + extra, prescriptions=met)
    X = diabetes_labels(t).index_dates
    row = metformin_only(X, t).iloc[0]
    assert row["consult_first"] == consult_first


def test_a_consult_after_t_is_not_a_consult_first():
    w = member(sex="F")
    met = [dispensing("2023-06-01 18:00", "A10BA02", "O1", molecule="metformin")]
    t = tables(members=[w], labs=checkup("2024-02-01"), prescriptions=met,
               diagnoses=[consult("2024-03-01 10:00", "E28.2", "PCOS")])
    row = metformin_only(diabetes_labels(t).index_dates, t).iloc[0]
    assert row["metformin_only"] and not row["consult_first"]


def test_strips_stop_a_date_counting_as_metformin_only():
    met = [dispensing("2023-06-01 18:00", "A10BA02", "O1", molecule="metformin"),
           dispensing("2023-07-01 18:00", None, "O2", molecule=None, product_type="diabetes_supply")]
    t = tables(labs=checkup("2024-02-01"), prescriptions=met)
    assert not metformin_only(diabetes_labels(t).index_dates, t).iloc[0]["metformin_only"]


def test_the_lottery_refuses_duplicate_index_labels():
    X = label_table([("M1", "2024-02-02", "labelled", 0), ("M1", "2024-08-02", "labelled", 0)])
    with pytest.raises(AssertionError):
        final_cohort(X.set_axis([0, 0]), "diabetes")


def test_make_cohorts_runs_end_to_end(adapted, tmp_path):
    """Smoke test of the script on the adapted export, with the truth: every period of every option is printed."""
    import sys
    from pathlib import Path as P
    sys.path.insert(0, str(P(__file__).resolve().parents[2] / "scripts"))
    import make_cohorts
    canon = tmp_path / "canonical"
    canon.mkdir()
    for name, df in adapted["tables"].items():
        df.to_parquet(canon / f"{name}.parquet", index=False)
    report = tmp_path / "report.md"
    make_cohorts.main(["--canonical", str(canon), "--out", str(tmp_path / "cohorts"), "--raw", str(adapted["raw_dir"]),
                       "--report", str(report)])
    text = report.read_text(encoding="utf-8")
    assert "## Diabetes: flow table" in text and "## Hypertension: flow table" in text and "Incident PPV" in text
    assert (tmp_path / "cohorts" / "diabetes_cohort.parquet").exists()
