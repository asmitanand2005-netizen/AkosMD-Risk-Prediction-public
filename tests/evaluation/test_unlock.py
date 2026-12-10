"""Step 7c: the single look at the test set, on hand-built files and rows (never the real test set): the
preconditions, the unlock record, the test-row loader, scoring a frozen model, the pass criteria and the subgroups."""

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

from akosmd_risk.evaluation import unlock
from akosmd_risk.evaluation.freeze import file_sha256, platt_apply, table_rules
from akosmd_risk.evaluation.report import evaluation_settings
from akosmd_risk.splits import rows_hash

S = evaluation_settings()
T0 = pd.Timestamp("2025-01-01", tz="UTC")


# ---------------------------------------------------------------- the preconditions

def signed_root(tmp_path):
    """A small project with a signed plan, a frozen record and the settings files they name."""
    for d in ("configs", "docs"):
        (tmp_path / d).mkdir()
    (tmp_path / "docs" / "validation_plan_7.md").write_text("the plan", encoding="utf-8")
    (tmp_path / "configs" / "models.yaml").write_text("models: 1", encoding="utf-8")
    (tmp_path / "configs" / "evaluation.yaml").write_text("evaluation: 1", encoding="utf-8")
    (tmp_path / "requirements-lock.txt").write_text("pandas==3", encoding="utf-8")
    frozen = {"sha256": {"models_yaml": file_sha256(tmp_path / "configs" / "models.yaml"),
                         "evaluation_yaml": file_sha256(tmp_path / "configs" / "evaluation.yaml"),
                         "requirements_lock": file_sha256(tmp_path / "requirements-lock.txt")}, "tasks": {}}
    (tmp_path / "configs" / "frozen_7b.yaml").write_text(yaml.safe_dump(frozen), encoding="utf-8")
    signoff = {"signed_by": "U", "sha256": {"validation_plan": file_sha256(tmp_path / "docs" / "validation_plan_7.md"),
                                            "frozen_record": file_sha256(tmp_path / "configs" / "frozen_7b.yaml")}}
    (tmp_path / "configs" / "validation_signoff.yaml").write_text(yaml.safe_dump(signoff), encoding="utf-8")
    return tmp_path


def test_a_signed_unchanged_project_may_be_opened(tmp_path):
    root = signed_root(tmp_path)
    assert unlock.preconditions(root, root / "configs" / "unlock_7c.yaml") == []


@pytest.mark.parametrize("change, problem", [
    ("docs/validation_plan_7.md", "validation plan changed"),
    ("configs/frozen_7b.yaml", "frozen record changed"),
    ("configs/evaluation.yaml", "configs/evaluation.yaml changed"),
    ("configs/models.yaml", "configs/models.yaml changed"),
    ("requirements-lock.txt", "requirements-lock.txt changed"),
])
def test_any_change_after_signing_keeps_the_test_set_closed(tmp_path, change, problem):
    root = signed_root(tmp_path)
    path = root / change
    path.write_text(path.read_text(encoding="utf-8") + "\n# edited", encoding="utf-8")
    assert any(problem in p for p in unlock.preconditions(root, root / "configs" / "unlock_7c.yaml"))


def test_an_unsigned_or_already_opened_test_set_stays_closed(tmp_path):
    root = signed_root(tmp_path)
    record = root / "configs" / "unlock_7c.yaml"
    unlock.record_unlock({"x": 1}, record)
    assert "opened before" in " ".join(unlock.preconditions(root, record))
    with pytest.raises(SystemExit, match="opened before"):
        unlock.record_unlock({"x": 1}, record)
    (root / "configs" / "validation_signoff.yaml").unlink()
    assert unlock.preconditions(root, record) == ["the validation plan is not signed"]


def data_dir(tmp_path):
    """A split (one development, two test rows), a cohort, a feature file and a members file, all consistent."""
    ids = pd.DataFrame({"member_id": ["A", "B", "C"], "index_time": [T0, T0, T0]})
    split = ids.assign(set=["development", "test", "test"])
    split.to_parquet(tmp_path / "diabetes_split.parquet", index=False)
    ids.assign(label=[0, 1, 0], onset_time=pd.NaT).to_parquet(tmp_path / "diabetes_cohort.parquet", index=False)
    ids.assign(demo_age=[30, 40, 50], demo_male=[1.0, 0.0, np.nan], lab_glucose_tests_n=[0, 2, 1]).to_parquet(
        tmp_path / "diabetes_features.parquet", index=False)
    ids[["member_id"]].assign(corporate_client="CL01", city="Pune").to_parquet(tmp_path / "members.parquet", index=False)
    frozen = {"tasks": {"diabetes": {"sha256": {"cohort_file": file_sha256(tmp_path / "diabetes_cohort.parquet"),
                                                "feature_file": file_sha256(tmp_path / "diabetes_features.parquet")}}}}
    return frozen, {"locks": {"diabetes": {"sha256": rows_hash(split), "date": "x"}}}


def problems(tmp_path, frozen, s):
    return unlock.data_problems(frozen, tmp_path, tmp_path, tmp_path, tmp_path, s=s)


def test_consistent_data_may_be_opened(tmp_path):
    frozen, s = data_dir(tmp_path)
    assert problems(tmp_path, frozen, s) == []


def test_every_data_problem_is_found_before_the_unlock(tmp_path):
    frozen, s = data_dir(tmp_path)
    assert problems(tmp_path, frozen, {"locks": {}}) == ["no lock recorded for diabetes; run scripts/make_splits.py --lock first"]
    pd.read_parquet(tmp_path / "diabetes_features.parquet").drop(columns="lab_glucose_tests_n").iloc[:2].to_parquet(
        tmp_path / "diabetes_features.parquet", index=False)              # a column and a test row missing
    found = problems(tmp_path, frozen, s)
    assert "the diabetes feature file is not the one frozen" in found
    assert "the diabetes feature file lacks ['lab_glucose_tests_n']" in found
    assert "1 diabetes test rows have no feature row" in found
    (tmp_path / "members.parquet").unlink()
    assert any(p.startswith("no members file") for p in problems(tmp_path, frozen, s))


# ---------------------------------------------------------------- the code being run

def test_git_problems_name_the_commit_and_refuse_uncommitted_changes(tmp_path):
    import subprocess
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)   # noqa: E731
    run("init", "-q")
    (tmp_path / "f.txt").write_text("a", encoding="utf-8")
    run("add", "f.txt")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    head, found = unlock.git_problems(tmp_path)
    assert len(head) == 40 and found == []
    (tmp_path / "f.txt").write_text("b", encoding="utf-8")
    assert unlock.git_problems(tmp_path)[1] == ["tracked files have changes not committed"]
    assert unlock.git_problems(tmp_path / "nowhere")[1][0].startswith("git is not available")


# ---------------------------------------------------------------- the test rows and scoring

def test_test_rows_need_the_unlock_record_first_and_are_the_test_set_only(tmp_path):
    frozen, s = data_dir(tmp_path)
    record = tmp_path / "unlock.yaml"
    with pytest.raises(SystemExit, match="recorded before"):
        unlock.test_rows("diabetes", tmp_path, tmp_path, tmp_path, s=s, record=record)
    unlock.record_unlock({}, record)
    rows = unlock.test_rows("diabetes", tmp_path, tmp_path, tmp_path, s=s, record=record)
    assert rows["member_id"].tolist() == ["B", "C"] and rows["label"].tolist() == [1, 0]
    assert "onset_time" not in rows and "set" not in rows
    with pytest.raises(ValueError, match="do not match the lock"):
        unlock.test_rows("diabetes", tmp_path, tmp_path, tmp_path, s={"locks": {"diabetes": {"sha256": "0", "date": "x"}}},
                         record=record)
    feats = pd.read_parquet(tmp_path / "diabetes_features.parquet")
    feats.loc[feats["member_id"] == "C", ["demo_age", "demo_male", "lab_glucose_tests_n"]] = np.nan
    feats.to_parquet(tmp_path / "diabetes_features.parquet", index=False)
    with pytest.raises(ValueError, match="no feature row"):
        unlock.test_rows("diabetes", tmp_path, tmp_path, tmp_path, s=s, record=record)


def test_test_outcomes_need_the_unlock_record_and_hold_only_test_rows_and_the_named_columns(tmp_path):
    frozen, s = data_dir(tmp_path)
    record = tmp_path / "unlock.yaml"
    with pytest.raises(SystemExit, match="recorded before"):
        unlock.test_outcomes("diabetes", tmp_path, tmp_path, ["onset_time"], s=s, record=record)
    unlock.record_unlock({}, record)
    out = unlock.test_outcomes("diabetes", tmp_path, tmp_path, ["onset_time"], s=s, record=record)
    assert out["member_id"].tolist() == ["B", "C"] and list(out.columns) == ["member_id", "index_time", "onset_time"]
    with pytest.raises(ValueError, match="do not match the lock"):
        unlock.test_outcomes("diabetes", tmp_path, tmp_path, ["onset_time"],
                             s={"locks": {"diabetes": {"sha256": "0", "date": "x"}}}, record=record)


def test_a_frozen_model_is_loaded_not_refitted_and_recalibrated(tmp_path):
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"x": rng.normal(size=300), "z": rng.normal(size=300)})
    y = (rng.random(300) < 1 / (1 + np.exp(-rows["x"]))).astype(int)
    lr = LogisticRegression().fit(rows[["x"]], y)
    (tmp_path / "data").mkdir()
    joblib.dump({"model": lr, "columns": ["x"]}, tmp_path / "data" / "m.joblib")
    model = {"model": "logistic regression", "files": {"model": "data/m.joblib"}, "platt": {"slope": 2.0, "intercept": -0.5}}
    raw = unlock.raw_risk(model, rows, tmp_path)
    assert np.allclose(raw, lr.predict_proba(rows[["x"]])[:, 1])
    assert np.allclose(unlock.risk(model, rows, tmp_path), platt_apply(raw, model["platt"]))
    booster = lgb.train({"objective": "binary", "verbose": -1, "num_threads": 1}, lgb.Dataset(rows[["z", "x"]], y), 5)
    booster.save_model(str(tmp_path / "data" / "g.txt"))
    (tmp_path / "data" / "g.columns.yaml").write_text(yaml.safe_dump(["z", "x"]), encoding="utf-8")
    gmodel = {"model": "lightgbm", "files": {"model": "data/g.txt"}, "platt": {"slope": 1.0, "intercept": 0.0}}
    assert np.allclose(unlock.raw_risk(gmodel, rows, tmp_path), booster.predict(rows[["z", "x"]]))


# ---------------------------------------------------------------- the pass criteria

def summary(auroc=0.90, diff_lo=0.05, slope=(1.0, 0.9, 1.1), o_e=1.0):
    rows = [("m", "auroc", auroc, auroc - 0.02, auroc + 0.02), ("m minus r", "auroc_difference", 0.1, diff_lo, 0.2),
            ("m", "cal_slope", *slope), ("m", "o_e", o_e, o_e - 0.1, o_e + 0.1)]
    return pd.DataFrame(rows, columns=["score", "measure", "value", "lo", "hi"])


def verdict(**kw):
    return unlock.judge(summary(**kw), "m", "r", 0.92, S).set_index("criterion")["passed"]


def test_judge_passes_a_good_model():
    assert verdict().all()


def test_judge_each_criterion():
    assert not verdict(auroc=0.92 - S["pass_criteria"]["auroc_drop"] - 0.001)["Discrimination holds"]
    assert verdict(auroc=0.92 - S["pass_criteria"]["auroc_drop"])["Discrimination holds"]           # the edge passes
    assert not verdict(diff_lo=0.0)["Beats the rule"]                                                # must lie above 0
    assert verdict(slope=(1.25, 1.14, 1.36))["Calibration slope"]                                    # overlaps the band
    assert not verdict(slope=(1.30, 1.16, 1.44))["Calibration slope"]                                # entirely above
    assert not verdict(slope=(0.70, 0.60, 0.84))["Calibration slope"]                                # entirely below
    assert not verdict(o_e=1.3)["Observed over expected"] and verdict(o_e=0.8)["Observed over expected"]


# ---------------------------------------------------------------- the subgroups

def subgroup_rows(seed=0):
    """Group "big": 3,000 rows, about 600 events, a good model. Group "mid": 300 rows, about 60 events, a useless
    model. Group "tiny": 40 rows, about 8 events."""
    rng = np.random.default_rng(seed)
    parts = []
    for name, n, signal in (("big", 3000, 2.0), ("mid", 300, 0.0), ("tiny", 40, 2.0)):
        x = rng.normal(size=n)
        y = (rng.random(n) < 1 / (1 + np.exp(-(-1.5 + signal * x)))).astype(int)
        parts.append(pd.DataFrame({"g": name, "y": y, "p": 1 / (1 + np.exp(-(-1.5 + 2.0 * x)))}))
    d = pd.concat(parts, ignore_index=True)
    return d.assign(member_id=np.arange(len(d)))


def test_subgroups_counts_only_described_and_judged():
    d = subgroup_rows()
    s = {**S, "bootstrap": {"n_boot": 50, "seed": 1}}
    out = unlock.subgroups({"G": d["g"]}, d["y"], d["p"], 0.3, d["member_id"], s).set_index("group")
    assert out.loc["tiny", "status"] == "counts only" and pd.isna(out.loc["tiny"].get("auroc"))
    assert out.loc["mid", "status"] == "described"                       # between 20 and 100 events
    assert out.loc["big", "status"] in ("passed", "failed") and out.loc["big", "events"] >= 100
    assert out.loc["big", "auroc_lo"] <= out.loc["big", "auroc"] <= out.loc["big", "auroc_hi"]
    assert out["alert_share"].sum() == pytest.approx(1.0) and out["event_share"].sum() == pytest.approx(1.0)
    flagged = d["p"] >= 0.3
    assert out.loc["big", "sensitivity"] == pytest.approx(flagged[(d["g"] == "big") & (d["y"] == 1)].mean())


def test_a_judged_subgroup_fails_when_far_from_the_overall_auroc():
    d = subgroup_rows()
    d = pd.concat([d, subgroup_rows(1).query("g == 'mid'").assign(g="bad")], ignore_index=True)
    bad = pd.concat([d.query("g == 'bad'")] * 4, ignore_index=True)     # about 240 events, still a useless model
    d = pd.concat([d.query("g != 'bad'"), bad], ignore_index=True).assign(member_id=lambda x: np.arange(len(x)))
    s = {**S, "bootstrap": {"n_boot": 30, "seed": 1}}
    out = unlock.subgroups({"G": d["g"]}, d["y"], d["p"], 0.3, d["member_id"], s).set_index("group")
    assert out.loc["bad", "events"] >= 100 and out.loc["bad", "status"] == "failed"


def test_the_sensitivity_gap_is_judged_among_judged_groups_only():
    d = subgroup_rows()
    s = {**S, "bootstrap": {"n_boot": 20, "seed": 1}}
    out = unlock.subgroups({"G": d["g"]}, d["y"], d["p"], 0.3, d["member_id"], s)
    assert out.attrs["gaps"].empty                                       # only "big" is judged
    two = pd.concat([d, d.query("g == 'big'").assign(g="big2")], ignore_index=True).assign(
        member_id=lambda x: np.arange(len(x)))
    gaps = unlock.subgroups({"G": two["g"]}, two["y"], two["p"], 0.3, two["member_id"], s).attrs["gaps"]
    assert gaps["groups_judged"].tolist() == [2] and gaps["sensitivity_gap"].iloc[0] == pytest.approx(0.0)
    assert bool(gaps["passed"].iloc[0])


def test_age_bands_follow_the_settings():
    got = unlock.age_band(pd.Series([18, 29, 30, 59, 60, 75]), S["subgroups"]["age_bands"]).tolist()
    assert got == ["18 to 29", "18 to 29", "30 to 39", "50 to 59", "60 and over", "60 and over"]


def test_subgroup_groups_by_hand():
    rows = pd.DataFrame({"member_id": ["A", "B", "C"], "demo_age": [25, 45, 61], "demo_male": [1.0, np.nan, 0.0],
                         "lab_glucose_tests_n": [1, 2, 0], "home_has_data_90": [1, 0, 1]})
    members = pd.DataFrame({"member_id": ["C", "A", "B"], "corporate_client": ["CL3", "CL1", "CL2"],
                            "city": ["Pune", "Delhi NCR", "Mumbai"]})
    g = unlock.subgroup_groups(rows, members, "diabetes", S)
    assert g["Sex"].tolist() == ["male", "not recorded", "female"]
    assert g["Age"].tolist() == ["18 to 29", "40 to 49", "60 and over"]
    assert g["Client"].tolist() == ["CL1", "CL2", "CL3"] and g["City"].tolist() == ["Delhi NCR", "Mumbai", "Pune"]
    assert g["Glucose tests before T"].tolist() == ["0 or 1", "2 or more", "0 or 1"]
    assert unlock.subgroup_groups(rows, members, "hypertension", S)["Home BP in the last 90 days"].tolist() == [
        "yes", "no", "yes"]


def test_with_judging_off_no_subgroup_is_judged_whatever_its_events():
    d = subgroup_rows()
    s = {**S, "bootstrap": {"n_boot": 20, "seed": 1}}
    out = unlock.subgroups({"G": d["g"]}, d["y"], d["p"], 0.3, d["member_id"], s, judge=False).set_index("group")
    assert out.loc["big", "events"] >= 100 and out.loc["big", "status"] == "described"
    assert out.attrs["gaps"].empty


def scoring_project(tmp_path, n=3000, seed=0):
    """Rows for the diabetes task, a saved logistic regression and LightGBM on one feature, and a frozen record in
    which the two models have different thresholds."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    rows = pd.DataFrame({"member_id": [f"M{i}" for i in range(n)], "index_time": T0, "x": x,
                         "label": (rng.random(n) < 1 / (1 + np.exp(-(-2 + 2 * x)))).astype(int),
                         "lab_prediabetic_last": (x > 0.5).astype(float), "demo_age": 30 + (np.arange(n) % 30),
                         "demo_male": (np.arange(n) % 2).astype(float), "lab_glucose_tests_n": np.arange(n) % 3})
    (tmp_path / "data").mkdir()
    joblib.dump({"model": LogisticRegression().fit(rows[["x"]], rows["label"]), "columns": ["x"]},
                tmp_path / "data" / "lr.joblib")
    lgb.train({"objective": "binary", "verbose": -1, "num_threads": 1}, lgb.Dataset(rows[["x"]], rows["label"]),
              10).save_model(str(tmp_path / "data" / "gb.txt"))
    (tmp_path / "data" / "gb.columns.yaml").write_text(yaml.safe_dump(["x"]), encoding="utf-8")
    table = lambda v: {name: v for name in table_rules(S)}   # noqa: E731
    f = {"comparator": "prediabetic range",
         "main": {"model": "logistic regression", "files": {"model": "data/lr.joblib"},
                  "platt": {"slope": 1.0, "intercept": 0.0}, "operating_threshold": 0.3, "table_thresholds": table(0.25),
                  "fold_mean_auroc": 0.8},
         "secondary": {"model": "lightgbm", "files": {"model": "data/gb.txt"}, "platt": {"slope": 1.0, "intercept": 0.0},
                       "operating_threshold": 0.4, "table_thresholds": table(0.35)}}
    members = pd.DataFrame({"member_id": rows["member_id"], "corporate_client": "CL01", "city": "Pune"})
    return f, rows, members


def test_score_task_gives_each_model_its_own_frozen_thresholds(tmp_path):
    f, rows, members = scoring_project(tmp_path)
    s = {**S, "bootstrap": {"n_boot": 20, "seed": 1}}
    r = unlock.score_task(f, rows, members, "diabetes", {}, s, root=tmp_path)
    assert r["main"]["t_op"] == 0.3 and r["secondary"]["t_op"] == 0.4
    assert (r["main"]["threshold_table"]["threshold"] == 0.25).all()
    assert (r["secondary"]["threshold_table"]["threshold"] == 0.35).all()
    assert np.allclose(r["predictions"]["main"], unlock.risk(f["main"], rows, tmp_path))
    assert r["predictions"]["rule"].tolist() == rows["lab_prediabetic_last"].tolist()
    assert set(r["verdict"]["criterion"]) == {"Discrimination holds", "Beats the rule", "Calibration slope",
                                              "Observed over expected"}
    big = r["subgroups"][r["subgroups"]["events"] >= S["subgroups"]["judged_from"]]
    assert len(big) and (big["status"] == "described").all()          # diabetes: described, never judged
