"""Step 4b integration: the diabetes labels on a synthetic export run through the adapter."""
import ast
from pathlib import Path

import pandas as pd
import pytest

from akosmd_risk.labels.diabetes import EXCLUSIONS, diabetes_labels

SRC = Path(__file__).resolve().parents[2] / "src" / "akosmd_risk"


@pytest.fixture(scope="module")
def labelled(adapted):
    return diabetes_labels(adapted["tables"])


def test_every_candidate_has_one_status_and_labels_only_where_labelled(labelled):
    X = labelled.index_dates
    assert set(X["status"]) <= {"not_included", "excluded", "dropped", "labelled"}
    assert X.loc[X["status"] == "labelled", "label"].notna().all()
    assert X.loc[X["status"] != "labelled", "label"].isna().all()
    assert (X.loc[X["status"] != "labelled", "reason"] != "").all()
    assert (X["label"] == 1).sum() > 0 and (X["label"] == 0).sum() > 0


def test_no_prevalent_case_is_labelled(labelled):
    """Guide 12.4 test_prevalent_cases_excluded (section 8 test 1): every labelled index date has its
    member's onset (an onset dated at joining included) after T."""
    X = labelled.index_dates
    kept = X[X["status"] == "labelled"]
    onset = kept["member_id"].map(labelled.phenotype.set_index("member_id")["onset_time"])
    assert not (onset <= kept["index_time"]).any()
    pos = kept[kept["label"] == 1]
    assert ((onset[pos.index] > pos["index_time"]) & (onset[pos.index] <= pos["index_time"] + pd.Timedelta(days=395))).all()


def test_exclusions_are_recorded_only_for_included_index_dates(labelled):
    X = labelled.index_dates
    assert not X.loc[X["status"] == "not_included", list(EXCLUSIONS)].any().any()
    excluded = X[X["status"] == "excluded"]
    assert excluded[list(EXCLUSIONS)].any(axis=1).all()
    assert not X.loc[X["status"].isin(["dropped", "labelled"]), list(EXCLUSIONS)].any().any()


def test_the_index_time_is_after_collection_and_inside_the_extract(labelled):
    X = labelled.index_dates
    assert (X["index_time"] >= X["collected_at"]).all()
    assert (X["index_time"] <= pd.Timestamp("2026-09-30 18:29:59", tz="UTC")).all()


def test_flags_only_on_positives(labelled):
    X = labelled.index_dates
    assert not X.loc[X["flagged"], "label"].ne(1).any()


def test_the_label_code_never_opens_raw_files_or_the_truth():
    """Section 8 test 4 (the part step 4b can check): the label package imports nothing that reads the
    truth, and no string in its code names the raw folder, the truth or the adapter's row log."""
    for f in (SRC / "labels").glob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        docstrings = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
        imports = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        imports += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                   and id(n) not in docstrings]
        assert not [m for m in imports if "checks" in m or "synth" in m], f.name
        assert not [t for t in strings if "_truth" in t or "raw" in t.split("/") or "row_log" in t], f.name
