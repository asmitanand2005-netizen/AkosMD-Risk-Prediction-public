"""Step 7d: the test-side check, on hand-built tables and rows and the small adapted export (never the real test
set): the input checks, recomputing features with the latest labs removed, the stress-test helpers, the group
table and the error samples."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from akosmd_risk.evaluation import stress
from akosmd_risk.evaluation.freeze import file_sha256
from akosmd_risk.features.catalogue import build_features, load_catalogue

T0 = pd.Timestamp("2025-01-01", tz="UTC")
DAY = pd.Timedelta(days=1)
ROOT = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location("test_side_check", ROOT / "scripts" / "test_side_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- the inputs

def opened_root(tmp_path, **record_changes):
    """A project whose test set was opened: plan, frozen record, test predictions and the unlock record."""
    for d in ("configs", "docs", "models"):
        (tmp_path / d).mkdir()
    (tmp_path / "docs" / "validation_plan_7.md").write_text("the plan", encoding="utf-8")
    settings = {"models_yaml": "configs/models.yaml", "evaluation_yaml": "configs/evaluation.yaml",
                "requirements_lock": "requirements-lock.txt"}
    for path in [*settings.values(), "configs/splits.yaml"]:
        (tmp_path / path).write_text(f"{path}: 1", encoding="utf-8")
    frozen = {"sha256": {k: file_sha256(tmp_path / v) for k, v in settings.items()}}
    (tmp_path / "configs" / "frozen_7b.yaml").write_text(yaml.safe_dump(frozen), encoding="utf-8")
    for task in ("diabetes", "hypertension"):
        pd.DataFrame({"label": [0, 1]}).to_parquet(tmp_path / "models" / f"{task}_test_predictions.parquet")
    record = {"plan_sha256": file_sha256(tmp_path / "docs" / "validation_plan_7.md"),
              "frozen_record_sha256": file_sha256(tmp_path / "configs" / "frozen_7b.yaml"),
              "splits_yaml_sha256": file_sha256(tmp_path / "configs" / "splits.yaml"),
              "passed": {"diabetes": True, "hypertension": True},
              "test_predictions_sha256": {t: file_sha256(tmp_path / "models" / f"{t}_test_predictions.parquet")
                                          for t in ("diabetes", "hypertension")}} | record_changes
    (tmp_path / "configs" / "unlock_7c.yaml").write_text(yaml.safe_dump(record), encoding="utf-8")
    return tmp_path


def problems(root):
    return stress.input_problems(root, root / "configs" / "unlock_7c.yaml", root / "models")


def test_an_opened_unchanged_test_set_may_be_checked(tmp_path):
    assert problems(opened_root(tmp_path)) == []


def test_a_test_set_never_opened_cannot_be_checked(tmp_path):
    root = opened_root(tmp_path)
    (root / "configs" / "unlock_7c.yaml").unlink()
    assert problems(root) == ["the test set has not been opened (step 7c)"]


def test_a_failed_unlock_run_cannot_be_checked(tmp_path):
    assert problems(opened_root(tmp_path, failed="Traceback ...")) == ["the step 7c run did not finish"]


@pytest.mark.parametrize("change, problem", [
    ("docs/validation_plan_7.md", "validation plan"),
    ("configs/frozen_7b.yaml", "frozen record"),
    ("models/hypertension_test_predictions.parquet", "hypertension test predictions"),
    ("configs/evaluation.yaml", "configs/evaluation.yaml changed"),
    ("configs/models.yaml", "configs/models.yaml changed"),
    ("requirements-lock.txt", "requirements-lock.txt changed"),
    ("configs/splits.yaml", "configs/splits.yaml"),
])
def test_anything_changed_since_the_unlock_stops_the_check(tmp_path, change, problem):
    root = opened_root(tmp_path)
    path = root / change
    if path.suffix == ".parquet":
        pd.DataFrame({"label": [1, 1]}).to_parquet(path)
    else:
        path.write_text(path.read_text(encoding="utf-8") + "\n# edited", encoding="utf-8")
    assert [p for p in problems(root) if problem in p]


def test_missing_test_predictions_stop_the_check(tmp_path):
    root = opened_root(tmp_path)
    (root / "models" / "diabetes_test_predictions.parquet").unlink()
    assert problems(root) == ["the diabetes test predictions are not those step 7c wrote"]


# ---------------------------------------------------------------- the latest labs removed

def labs(rows):
    return pd.DataFrame(rows, columns=["member_id", "loinc", "event_time", "available_time", "value"])


def test_the_latest_visible_sample_of_each_test_is_removed_with_all_its_versions():
    t = labs([("A", "4548-4", T0 - 400 * DAY, T0 - 398 * DAY, 5.6),    # older HbA1c: kept
              ("A", "4548-4", T0 - 30 * DAY, T0 - 28 * DAY, 5.9),      # latest HbA1c: removed
              ("A", "4548-4", T0 - 30 * DAY, T0 + 5 * DAY, 6.0),       # its correction, released after T: removed
              ("A", "4548-4", T0 - 2 * DAY, T0 + 1 * DAY, 6.1),        # collected before T, not visible: kept
              ("A", "1558-6", T0 - 400 * DAY, T0 - 398 * DAY, 101.0),  # the only FPG: removed
              ("B", "4548-4", T0 - 30 * DAY, T0 - 28 * DAY, 5.5)])     # another member, no pair: kept
    pairs = pd.DataFrame({"member_id": ["A"], "index_time": [T0]})
    out = stress.without_latest_labs(t, pairs)
    assert sorted(out["value"]) == [5.5, 5.6, 6.1]


def test_the_latest_labs_are_judged_at_each_pairs_own_time():
    t = labs([("A", "4548-4", T0 - 400 * DAY, T0 - 398 * DAY, 5.6),
              ("A", "4548-4", T0 - 30 * DAY, T0 - 28 * DAY, 5.9),
              ("B", "4548-4", T0 - 400 * DAY, T0 - 398 * DAY, 5.0),
              ("B", "4548-4", T0 - 30 * DAY, T0 - 28 * DAY, 5.2)])
    pairs = pd.DataFrame({"member_id": ["A", "B"], "index_time": [T0, T0 - 100 * DAY]})
    assert sorted(stress.without_latest_labs(t, pairs)["value"]) == [5.2, 5.6]   # B's latest at its T is older


def test_two_pairs_of_one_member_must_go_in_separate_rounds():
    pairs = pd.DataFrame({"member_id": ["A", "A"], "index_time": [T0, T0 + 365 * DAY]})
    with pytest.raises(ValueError, match="one pair per member"):
        stress.without_latest_labs(labs([]), pairs)


def test_rounds_hold_each_member_once_in_time_order():
    pairs = pd.DataFrame({"member_id": ["A", "B", "A", "C", "A"],
                          "index_time": [T0 + 400 * DAY, T0, T0, T0, T0 + 800 * DAY]})
    r = stress.rounds(pairs)
    assert [list(x) for x in r] == [[1, 2, 3], [0], [4]]


def test_recompute_gives_each_round_its_own_tables_and_keeps_the_pairs_order(monkeypatch):
    seen = []

    def fake_build(tables, cohort, task, catalogue=None):
        seen.append(list(cohort["member_id"]))
        return cohort.assign(f=cohort["index_time"].dt.year + tables["shift"])

    def change(tables, sub):
        assert not sub["member_id"].duplicated().any()
        return {**tables, "shift": len(seen) * 1000}

    monkeypatch.setattr(stress, "build_features", fake_build)
    pairs = pd.DataFrame({"member_id": ["A", "B", "A"],
                          "index_time": [T0 + 400 * DAY, T0, T0]})
    out = stress.recompute({"shift": 0}, pairs, "diabetes", change)
    assert seen == [["B", "A"], ["A"]]
    assert list(out["member_id"]) == ["A", "B", "A"] and list(out["index_time"]) == list(pairs["index_time"])
    assert list(out["f"]) == [2026 + 1000, 2025, 2025]


def adapted_pairs(tables, n=60):
    """Members with at least two HbA1c samples, each at a time after their second sample and at a later year."""
    h = tables["lab_results"][tables["lab_results"]["loinc"] == "4548-4"].sort_values("event_time")
    second = h.groupby("member_id").nth(1)[["member_id", "available_time"]].head(n).reset_index(drop=True)
    first = second.assign(index_time=second["available_time"] + 10 * DAY)
    later = second.assign(index_time=second["available_time"] + 400 * DAY)
    return pd.concat([first, later], ignore_index=True)[["member_id", "index_time"]]


def test_recomputed_features_equal_the_engines_when_nothing_changes(adapted):
    tables = adapted["tables"]
    pairs = adapted_pairs(tables)
    a = stress.recompute(tables, pairs, "diabetes")
    b = build_features(tables, pairs, "diabetes")
    pd.testing.assert_frame_equal(a, b, check_like=False)


def test_removing_the_latest_labs_shows_the_previous_hba1c(adapted):
    tables = adapted["tables"]
    pairs = adapted_pairs(tables).iloc[:30].reset_index(drop=True)
    out = stress.recompute(tables, pairs, "diabetes", stress.latest_labs_removed)
    h = tables["lab_results"][tables["lab_results"]["loinc"] == "4548-4"]
    for i, (m, t) in pairs.iterrows():
        seen = h[(h["member_id"] == m) & (h["available_time"] <= t) & (h["event_time"] <= t)]
        seen = seen.sort_values(["event_time", "available_time"]).drop_duplicates("event_time", keep="last")
        prev = seen.iloc[-2] if len(seen) >= 2 else None
        want = prev["value"] if prev is not None and prev["event_time"] >= t - 730 * DAY else np.nan
        got = out.loc[i, "lab_hba1c_last"]
        assert (np.isnan(want) and np.isnan(got)) or got == want


def test_no_labs_leaves_every_lab_feature_empty(adapted):
    tables = adapted["tables"]
    pairs = adapted_pairs(tables, 20)
    out = stress.recompute(tables, pairs, "diabetes", stress.no_labs)
    assert out["lab_hba1c_last"].isna().all() and out["lab_fpg_last"].isna().all()
    assert (out["lab_glucose_tests_n"] == 0).all() and (out["lab_hba1c_last_missing"] == 1).all()
    assert out["demo_age"].notna().all()


# ---------------------------------------------------------------- the other stress tests

def test_bp_noise_touches_only_the_named_columns_and_keeps_missing_values():
    rows = pd.DataFrame({"kiosk_sbp_last": [120.0] * 20000 + [np.nan], "kiosk_visits_n": [3] * 20001})
    out = stress.with_bp_noise(rows, ["kiosk_sbp_last"], 3.0, np.random.default_rng(1))
    assert out["kiosk_visits_n"].equals(rows["kiosk_visits_n"])
    assert np.isnan(out["kiosk_sbp_last"].iloc[-1])
    assert out["kiosk_sbp_last"].iloc[:-1].std() == pytest.approx(3.0, rel=0.03)
    assert out["kiosk_sbp_last"].iloc[:-1].mean() == pytest.approx(120.0, abs=0.1)
    assert rows["kiosk_sbp_last"].iloc[0] == 120.0                     # the input is not changed


def test_incidence_doubled_keeps_every_event():
    y = np.array([1] * 10 + [0] * 90)
    k = stress.incidence_sample(y, 2.0, np.random.default_rng(0))
    assert y[k].sum() == 10 and y[k].mean() == pytest.approx(0.2) and len(set(k)) == len(k)


def test_incidence_halved_keeps_every_non_event():
    y = np.array([1] * 20 + [0] * 80)
    k = stress.incidence_sample(y, 0.5, np.random.default_rng(0))
    assert (y[k] == 0).sum() == 80 and y[k].mean() == pytest.approx(0.1, abs=0.01)


def test_an_impossible_event_rate_is_refused():
    with pytest.raises(ValueError, match="not possible"):
        stress.incidence_sample(np.array([1] * 60 + [0] * 40), 2.0, np.random.default_rng(0))


def test_feature_limits_use_the_schema_only_for_measured_levels():
    dev = pd.DataFrame({c: [1.0, 7.0] for c in ("lab_hba1c_last", "kiosk_sbp_mean_90", "lab_egfr_last",
                                                 "lab_hba1c_slope_year", "lab_prediabetic_last", "kiosk_bmi_last",
                                                 "lab_fpg_sd", "kiosk_sbp_sd_365")})
    lim = stress.feature_limits(list(dev.columns), load_catalogue(), dev,
                                stress.stress_settings()["level_suffixes"]).set_index("feature")
    assert tuple(lim.loc["lab_hba1c_last", ["low", "high"]]) == (2.0, 25.0)
    assert tuple(lim.loc["kiosk_sbp_mean_90", ["low", "high"]]) == (60.0, 280.0)
    for c in ("lab_egfr_last", "lab_hba1c_slope_year", "lab_prediabetic_last", "kiosk_bmi_last",
              "lab_fpg_sd", "kiosk_sbp_sd_365"):        # a spread in the measure's own unit is still not a level
        assert tuple(lim.loc[c, ["low", "high"]]) == (1.0, 7.0) and lim.loc[c, "source"] == "development range"


def test_extreme_frames_set_one_feature_then_all_and_clear_the_indicator():
    rows = pd.DataFrame({"a": [np.nan, 2.0], "a_missing": [1, 0], "b": [5.0, 6.0]})
    limits = pd.DataFrame({"feature": ["a", "b"], "low": [0.0, -1.0], "high": [9.0, 99.0], "source": ["x", "y"]})
    frames = stress.extreme_frames(rows, limits)
    assert len(frames) == 2 * 2 + 2
    assert list(frames["a high"]["a"]) == [9.0, 9.0] and list(frames["a high"]["a_missing"]) == [0, 0]
    assert list(frames["a high"]["b"]) == [5.0, 6.0]
    assert list(frames["every feature low"]["a"]) == [0.0, 0.0] and list(frames["every feature low"]["b"]) == [-1.0, -1.0]
    assert list(rows["a_missing"]) == [1, 0]                           # the input is not changed


# ---------------------------------------------------------------- the investigation

def test_group_table_on_a_hand_worked_example():
    groups = np.array(["x", "x", "x", "x", "y", "y", "y"])
    y = np.array([1, 0, 1, 0, 1, 0, 0])
    p = np.array([0.8, 0.6, 0.4, 0.2, 0.9, 0.5, 0.1])
    g = stress.group_table(groups, y, p, 0.5).set_index("group")
    x = g.loc["x"]
    assert (x["n"], x["events"], x["event_rate"]) == (4, 2, 0.5)
    assert x["mean_risk"] == pytest.approx(0.5) and x["o_e"] == pytest.approx(1.0)
    assert x["risk_events"] == pytest.approx(0.6) and x["risk_non_events"] == pytest.approx(0.4)
    assert x["auroc"] == pytest.approx(0.75)
    assert (x["flagged"], x["sensitivity"], x["ppv"]) == (0.5, 0.5, 0.5)
    yy = g.loc["y"]
    assert (yy["flagged"], yy["sensitivity"], yy["ppv"]) == (pytest.approx(2 / 3), 1.0, 0.5)   # 0.5 is flagged


def test_error_samples_are_errors_at_the_threshold_sorted_by_risk():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    p = np.array([0.1, 0.3, 0.6, 0.5, 0.7, 0.2, 0.4, 0.05])
    fn, fp = stress.error_samples(y, p, 0.5, 10, np.random.default_rng(0))
    assert list(fn) == [7, 0, 1]                                      # events below 0.5, by risk
    assert list(fp) == [3, 4]                                         # non-events at or above 0.5


def test_error_samples_draw_at_most_n_and_repeat_with_the_seed():
    rng = np.random.default_rng(5)
    y, p = rng.integers(0, 2, 500), rng.random(500)
    a = stress.error_samples(y, p, 0.5, 30, np.random.default_rng(3))
    b = stress.error_samples(y, p, 0.5, 30, np.random.default_rng(3))
    assert len(a[0]) == len(a[1]) == 30 and all((x == z).all() for x, z in zip(a, b))
    assert (y[a[0]] == 1).all() and (p[a[0]] < 0.5).all() and (y[a[1]] == 0).all() and (p[a[1]] >= 0.5).all()


# ---------------------------------------------------------------- the script's helpers

def test_largest_difference_counts_a_value_missing_on_one_side_as_infinite():
    mod = load_script()
    a = pd.DataFrame({"x": [1.0, np.nan], "y": [2.0, 3.0]})
    assert mod.largest_difference(a, a.copy(), ["x", "y"]) == 0
    assert mod.largest_difference(a, a.assign(y=[2.0, 3.5]), ["x", "y"]) == 0.5
    assert mod.largest_difference(a, a.assign(x=[1.0, 4.0]), ["x"]) == float("inf")


def test_with_features_replaces_the_feature_columns_in_order():
    mod = load_script()
    rows = pd.DataFrame({"member_id": ["A", "B"], "index_time": [T0, T0], "label": [1, 0], "f": [1.0, 2.0]})
    feats = pd.DataFrame({"member_id": ["A", "B"], "index_time": [T0, T0], "f": [9.0, 8.0]})
    out = mod.with_features(rows, feats)
    assert list(out["f"]) == [9.0, 8.0] and list(out["label"]) == [1, 0] and list(rows["f"]) == [1.0, 2.0]


def test_only_the_lab_catalogues_features_depend_on_the_lab_table(adapted):
    """The script recomputes only `lab_catalogue`'s features and keeps the rest from the feature file: that is
    right only if no other feature changes when every lab result is removed."""
    tables = adapted["tables"]
    pairs = adapted_pairs(tables, 30)
    full = build_features(tables, pairs, "diabetes")
    none = stress.recompute(tables, pairs, "diabetes", stress.no_labs)
    labs = stress.recompute(tables, pairs, "diabetes", stress.no_labs, stress.lab_catalogue(load_catalogue()))
    lab_cols = [c for c in labs.columns if c not in stress.IDS]
    other = [c for c in full.columns if c not in lab_cols]
    assert "lab_hba1c_last" in lab_cols and "lab_egfr_last" in lab_cols and "kiosk_sbp_last" in other
    pd.testing.assert_frame_equal(none[other], full[other])
    pd.testing.assert_frame_equal(none[lab_cols], labs[lab_cols])
