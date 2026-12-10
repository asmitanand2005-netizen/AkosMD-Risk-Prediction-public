"""Step 6b: the development rows, the folds and the rule baselines (docs/design/phase6_models.md sections 2.5 and 3),
on hand-built rows; and the guard that keeps Phase 6 code away from the test set."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from akosmd_risk.models.baselines import high_normal, partial_idrs, prediabetic, scores
from akosmd_risk.models.data import development_rows, model_settings
from akosmd_risk.models.folds import assign_folds, forward_chain

ROOT = Path(__file__).resolve().parents[2]
S = model_settings()
T0 = pd.Timestamp("2023-03-01 04:30", tz="UTC")


# ---------------------------------------------------------------- the development rows

def write_files(tmp_path):
    ids = pd.DataFrame({"member_id": ["A", "B", "C"], "index_time": [T0, T0, T0 + pd.Timedelta(days=600)]})
    ids.assign(set=["development", "development", "test"]).to_parquet(tmp_path / "diabetes_split.parquet", index=False)
    ids.assign(label=[0, 1, 1], onset_time=[pd.NaT, T0, T0]).to_parquet(tmp_path / "diabetes_cohort.parquet", index=False)
    ids.assign(lab_hba1c_last=[5.4, 6.1, 6.2]).to_parquet(tmp_path / "diabetes_features.parquet", index=False)
    return ids


def test_development_rows_are_development_only_with_label_and_features(tmp_path):
    write_files(tmp_path)
    dev = development_rows("diabetes", tmp_path, tmp_path, tmp_path)
    assert dev["member_id"].tolist() == ["A", "B"] and dev["label"].tolist() == [0, 1]
    assert dev["lab_hba1c_last"].tolist() == [5.4, 6.1]
    assert "onset_time" not in dev and "set" not in dev          # only the allow-listed cohort columns


def test_a_development_row_without_a_label_fails(tmp_path):
    ids = write_files(tmp_path)
    ids.iloc[1:].assign(label=[1, 1]).to_parquet(tmp_path / "diabetes_cohort.parquet", index=False)
    with pytest.raises(ValueError, match="no label"):
        development_rows("diabetes", tmp_path, tmp_path, tmp_path)


def test_a_label_table_column_in_the_feature_file_fails(tmp_path):
    ids = write_files(tmp_path)
    ids.assign(lab_hba1c_last=[5.4, 6.1, 6.2], onset_time=pd.NaT).to_parquet(tmp_path / "diabetes_features.parquet", index=False)
    with pytest.raises(ValueError, match="label-table columns"):
        development_rows("diabetes", tmp_path, tmp_path, tmp_path)


def test_only_the_allowed_files_read_split_cohort_or_feature_files():
    """Phase 6 code gets rows through `development_rows` (the split loader), so it cannot reach the test set by
    reading these files itself (the step 6a review). The writers and the loaders are the only files that name them
    (the planted-bug scripts, scripts/plant_*.py, name them only to rewrite code in a temporary copy)."""
    allowed = {"src/akosmd_risk/splits.py", "src/akosmd_risk/models/data.py", "scripts/make_cohorts.py",
               "scripts/make_features.py", "scripts/make_population.py", "scripts/make_splits.py",
               "scripts/split_options_evidence.py",
               "scripts/freeze_models.py",    # hashes the cohort and feature files as bytes (step 7b); reads no rows
               "src/akosmd_risk/evaluation/unlock.py"}   # step 7c: the one reader of the test rows, after the signed plan
    names = ("_split.parquet", "_cohort.parquet", "_features.parquet")
    found = {str(p.relative_to(ROOT)).replace("\\", "/") for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py")
             if any(n in p.read_text(encoding="utf-8") for n in names) and not (p.parent == ROOT / "scripts" and p.name.startswith("plant_"))}
    assert found <= allowed, sorted(found - allowed)


# ---------------------------------------------------------------- the folds

def rows(n_members=400, per_member=3, seed=0):
    rng = np.random.default_rng(seed)
    m = np.repeat([f"M{i}" for i in range(n_members)], per_member)
    t = np.tile([T0 + pd.Timedelta(days=365 * k) for k in range(per_member)], n_members)
    return pd.DataFrame({"member_id": m, "index_time": t, "label": (rng.random(len(m)) < 0.05).astype(int)})


def test_folds_keep_each_member_in_one_fold_and_balance_events():
    dev = rows()
    fold = assign_folds(dev, 5, 42)
    assert (dev.assign(f=fold).groupby("member_id")["f"].nunique() == 1).all()
    assert set(fold) == {0, 1, 2, 3, 4}
    events = dev.groupby(fold)["label"].sum()
    assert events.max() - events.min() <= 3


def test_folds_do_not_depend_on_row_order():
    dev = rows()
    shuffled = dev.sample(frac=1, random_state=1)
    a, b = assign_folds(dev, 5, 42), assign_folds(shuffled, 5, 42)
    assert (a == b.loc[a.index]).all()


def test_forward_chaining_keeps_members_on_one_side_and_validates_the_latest_period():
    dev = rows()
    fold = assign_folds(dev, 5, 42)
    latest = dev["index_time"] >= T0 + pd.Timedelta(days=730)
    chain = forward_chain(dev, latest, fold)
    v, t = dev[chain == "validate"], dev[chain == "train"]
    assert set(v["member_id"]).isdisjoint(t["member_id"])
    assert latest[chain == "validate"].all() and not latest[chain == "train"].any()
    assert set(fold[chain == "validate"]) == {0, 1}


# ---------------------------------------------------------------- the rules

def test_prediabetic_rule_counts_a_missing_result_as_not_flagged():
    assert prediabetic(pd.DataFrame({"lab_prediabetic_last": [1, 0, np.nan]}), S).tolist() == [1, 0, 0]


def test_partial_idrs_points():
    """IDRS age bands (below 35: 0; 35 to 49: 20; 50 and over: 30) plus 10 for a recorded family history."""
    dev = pd.DataFrame({"demo_age": [34, 35, 49, 50, 60], "demo_fam_hx_diabetes": [1, 0, np.nan, 1, 0]})
    assert partial_idrs(dev, S).tolist() == [10, 20, 20, 40, 30]


def test_high_normal_cuts_and_a_missing_reading():
    dev = pd.DataFrame({"kiosk_sbp_index": [129, 130, 120, np.nan], "kiosk_dbp_index": [84, 70, 85, np.nan]})
    assert high_normal(dev, S).tolist() == [0, 1, 1, 0]


def test_scores_on_a_hand_worked_example():
    """Pairs (event, non-event): (0.35 > 0.1), (0.35 < 0.4), (0.8 > 0.1), (0.8 > 0.4): 3 of 4, AUROC 0.75."""
    got = scores(pd.Series([0, 0, 1, 1]), pd.Series([0.1, 0.4, 0.35, 0.8]))
    assert got["auroc"] == pytest.approx(0.75) and "sensitivity" not in got
    rule = scores(pd.Series([0, 0, 1, 1, 0]), pd.Series([1, 0, 1, 0, 0]))
    assert (rule["sensitivity"], rule["specificity"], rule["ppv"], rule["flagged"]) == (0.5, pytest.approx(2 / 3), 0.5, 0.4)
    assert not math.isnan(rule["auprc"])
