"""Step 6a: the member-and-time split (docs/design/phase6_models.md section 2) on hand-built cohorts, its check,
the lock and the loader, and the split of the adapted export's cohorts."""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.labels.lists import settings
from akosmd_risk.splits import assign, check, drawn_to_test, load_split, rows_hash, split_settings, period_start

S = split_settings()
IST = "Asia/Kolkata"


def at(text):
    return pd.Timestamp(text, tz=IST).tz_convert("UTC")


def members_on(side: bool, n: int, prefix="M") -> list[str]:
    """`n` member IDs the fixed draw puts on the test side (side=True) or the development side."""
    ids = pd.Series([f"{prefix}{i}" for i in range(2000)])
    return ids[drawn_to_test(ids, S["test_share"], S["member_hash_key"]) == side].tolist()[:n]


def cohort(rows):
    return pd.DataFrame(rows, columns=["member_id", "index_time"]).assign(label=0)


def no_clients(ids):
    return pd.Series("CL01", index=pd.Index(ids))


BEFORE, AFTER = at("2023-03-01 10:00"), at("2025-03-01 10:00")      # either side of the diabetes test period


# ---------------------------------------------------------------- the member draw

def test_the_draw_depends_on_the_member_id_alone():
    ids = pd.Series([f"M{i}" for i in range(50_000)])
    drawn = drawn_to_test(ids, S["test_share"], S["member_hash_key"])
    assert abs(drawn.mean() - S["test_share"]) < 0.01
    assert (drawn_to_test(ids.iloc[::-1], S["test_share"], S["member_hash_key"]) == drawn[::-1]).all()   # order
    assert (drawn_to_test(ids.iloc[:10], S["test_share"], S["member_hash_key"]) == drawn[:10]).all()     # others


def test_each_member_lands_on_one_side_and_the_rest_is_unused():
    dev, test = members_on(False, 1)[0], members_on(True, 1)[0]
    c = cohort([(dev, BEFORE), (dev, AFTER), (test, BEFORE), (test, AFTER)])
    got = assign(c, "diabetes", no_clients([dev, test]), S)["set"].tolist()
    assert got == ["development", "unused", "unused", "test"]


def test_the_test_period_starts_exactly_at_its_cut():
    test = members_on(True, 1)[0]
    cut = period_start("diabetes", S)
    c = cohort([(test, cut - pd.Timedelta(seconds=1)), (test, cut)])
    assert assign(c, "diabetes", no_clients([test]), S)["set"].tolist() == ["unused", "test"]


def test_a_held_out_client_is_external_in_every_period():
    dev, test = members_on(False, 1)[0], members_on(True, 1)[0]
    c = cohort([(dev, BEFORE), (test, AFTER)])
    clients = pd.Series({dev: "CL04", test: "CL04"})
    got = assign(c, "diabetes", clients, {**S, "external_clients": ["CL04"]})
    assert got["set"].tolist() == ["external", "external"] and check(got, "diabetes", S) == []


def test_the_split_never_reads_the_label():
    ids = members_on(False, 3) + members_on(True, 3)
    c = cohort([(m, t) for m in ids for t in (BEFORE, AFTER)])
    a = assign(c, "diabetes", no_clients(ids), S)
    b = assign(c.assign(label=np.arange(len(c)) % 2), "diabetes", no_clients(ids), S)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, assign(c.drop(columns="label"), "diabetes", no_clients(ids), S))


def test_the_test_periods_are_the_last_12_labelled_months():
    """G2: the last index date has its whole window before the extract; the test period is the 12 months
    before it, to the day."""
    from akosmd_risk.labels.hypertension import WINDOW_DAYS
    s = settings()
    for task, window in (("diabetes", s["diabetes"]["window_days"]), ("hypertension", WINDOW_DAYS)):
        last = s["extract"] - pd.Timedelta(days=window)
        months = (last - period_start(task, S)) / pd.Timedelta(days=365.25 / 12)
        assert 11.9 < months < 12.1, (task, months)


# ---------------------------------------------------------------- the check

def test_the_check_finds_every_kind_of_broken_split():
    dev, test = members_on(False, 1)[0], members_on(True, 1)[0]
    good = pd.DataFrame({"member_id": [dev, test], "index_time": [BEFORE, AFTER], "set": ["development", "test"]})
    assert check(good, "diabetes", S) == []
    both = good.assign(member_id=dev)
    assert any("more than one set" in p for p in check(both, "diabetes", S))
    late_dev = good.assign(index_time=[AFTER + pd.Timedelta(days=1), AFTER])
    assert any("not earlier" in p for p in check(late_dev, "diabetes", S))
    early_test = good.assign(index_time=[BEFORE, BEFORE + pd.Timedelta(days=1)])
    assert any("before the test period" in p for p in check(early_test, "diabetes", S))
    dev_in_period = good.assign(index_time=[AFTER, AFTER + pd.Timedelta(hours=1)])
    assert any("development index date in the test period" in p for p in check(dev_in_period, "diabetes", S))
    twice = pd.concat([good, good.iloc[[0]]], ignore_index=True)
    assert any("twice" in p for p in check(twice, "diabetes", S))
    assert any("unknown set" in p for p in check(good.assign(set=["development", "validation"]), "diabetes", S))


# ---------------------------------------------------------------- the lock and the loader

def split_file(tmp_path, task="diabetes"):
    dev, test = members_on(False, 2), members_on(True, 2)
    c = cohort([(m, BEFORE) for m in dev + test] + [(m, AFTER) for m in dev + test])
    split = assign(c, task, no_clients(dev + test), S)
    split.to_parquet(tmp_path / f"{task}_split.parquet", index=False)
    return split


def test_the_hash_ignores_row_order_and_development_rows_but_not_a_test_row(tmp_path):
    split = split_file(tmp_path)
    h = rows_hash(split)
    assert rows_hash(split.iloc[::-1]) == h
    assert rows_hash(split[split["set"] != "development"]) == h
    moved = split.copy()
    moved.loc[moved["set"] == "test", "index_time"] += pd.Timedelta(seconds=1)
    assert rows_hash(moved) != h


def test_the_loader_returns_development_rows_until_unlocked(tmp_path):
    split = split_file(tmp_path)
    dev = load_split(tmp_path, "diabetes", s=S)
    assert set(dev["set"]) == {"development"} and len(dev) == (split["set"] == "development").sum()
    with pytest.raises(ValueError, match="no lock"):
        load_split(tmp_path, "diabetes", unlock=True, s={**S, "locks": {}})
    with pytest.raises(ValueError, match="do not match"):
        load_split(tmp_path, "diabetes", unlock=True, s={**S, "locks": {"diabetes": {"sha256": "0" * 64, "date": "x"}}})
    unlocked = load_split(tmp_path, "diabetes", unlock=True, s={**S, "locks": {"diabetes": {"sha256": rows_hash(split), "date": "x"}}})
    assert len(unlocked) == len(split)


def test_no_phase_6_code_unlocks_the_test_set():
    """Only Phase 7 may unlock (design 2.6), and only in one place: no file in src/ or scripts/ passes unlock=True
    except splits.py and step 7c's `evaluation/unlock.py` (`unlock` is keyword-only, so it cannot be passed by
    position)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    allowed = {root / "src" / "akosmd_risk" / "splits.py", root / "src" / "akosmd_risk" / "evaluation" / "unlock.py"}
    users = [p for d in ("src", "scripts") for p in (root / d).rglob("*.py")
             if "unlock=True" in p.read_text(encoding="utf-8") and p not in allowed]
    assert users == []


@pytest.mark.parametrize("name, allowed", [
    ("record_unlock(", ["scripts/evaluate_test.py"]),
    ("test_rows(", ["scripts/evaluate_test.py", "scripts/test_side_check.py", "scripts/explain_models.py"]),
    ("test_outcomes(", ["scripts/test_side_check.py"])])
def test_only_the_step_7c_and_7d_scripts_read_test_rows_or_record_the_unlock(name, allowed):
    """`unlock.test_rows`, `unlock.test_outcomes` and `unlock.record_unlock` open the test set without the literal
    unlock=True: only scripts/evaluate_test.py may record the unlock, only it, the step 7d script and the step 8b script
    (both read the opened test rows again, changing nothing; design K3) may read test rows, and only the step 7d script reads the test
    rows' outcome columns, for its review samples (unlock.py defines all three)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    allowed = {root / a for a in allowed} | {root / "src" / "akosmd_risk" / "evaluation" / "unlock.py"}
    users = [p for d in ("src", "scripts") for p in (root / d).rglob("*.py")
             if name in p.read_text(encoding="utf-8") and p not in allowed]
    assert users == []


def test_write_locks_keeps_the_settings_and_comments(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("make_splits", Path(__file__).resolve().parents[2] / "scripts" / "make_splits.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = tmp_path / "splits.yaml"
    cfg.write_text("# a comment\ntest_share: 0.4\nlocks: {}\n", encoding="utf-8")
    mod.write_locks({"diabetes": {"sha256": "ab", "date": "2026-10-22", "rows": 3}}, cfg)
    text = cfg.read_text(encoding="utf-8")
    assert text.startswith("# a comment\ntest_share: 0.4\n") and "sha256: ab" in text


# ---------------------------------------------------------------- the adapted export

@pytest.mark.parametrize("task", ["diabetes", "hypertension"])
def test_the_split_of_the_adapted_export_passes_its_check(adapted, task):
    from akosmd_risk.labels.cohort import final_cohort
    from akosmd_risk.labels.diabetes import diabetes_labels
    from akosmd_risk.labels.hypertension import hypertension_labels
    labels = diabetes_labels if task == "diabetes" else hypertension_labels
    C = final_cohort(labels(adapted["tables"]).index_dates, task)
    c = C.loc[C["sampled"], ["member_id", "index_time", "label"]].reset_index(drop=True)
    client = adapted["tables"]["members"].set_index("member_id")["corporate_client"]
    split = assign(c, task, client, S)
    assert check(split, task, S) == []
    assert {"development", "test"} <= set(split["set"])
    dev = set(split.loc[split["set"] == "development", "member_id"])
    assert dev.isdisjoint(split.loc[split["set"] == "test", "member_id"])
