"""Step 8b: the report script reads step 7d's review samples correctly and imports cleanly."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("explain_models", ROOT / "scripts" / "explain_models.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_review_cases_are_read_per_task_and_kind():
    text = ("# x\n\n## Diabetes: false negatives (2)\n\n| Case | Index date |\n|---|---|\n"
            "| AK0A1 | 2025-02-03 | 0.1 |\n| AKB2C | 2024-10-14 | 0.2 |\n\n## Diabetes: false positives (1)\n\n"
            "| AKD3E | 2025-01-01 | 0.3 |\n\n## Hypertension: false negatives (1)\n\n| AKF4F | 2025-05-05 | 0.4 |\n")
    d = script.review_cases(text, "diabetes")
    assert d["member_id"].tolist() == ["AK0A1", "AKB2C", "AKD3E"]
    assert d["kind"].tolist() == ["false negative", "false negative", "false positive"]
    assert script.review_cases(text, "hypertension")["member_id"].tolist() == ["AKF4F"]


def test_the_real_review_report_has_both_tasks():
    text = (ROOT / "docs" / "study" / "error_samples_7d.md").read_text(encoding="utf-8")
    n = {t: len(script.review_cases(text, t)) for t in ("diabetes", "hypertension")}
    assert n["diabetes"] > 0 and n["hypertension"] > 0 and sum(n.values()) == 113


def test_review_cases_are_matched_on_the_utc_date_and_every_case_must_match():
    """Step 7d wrote each index time as its UTC date: 20:30 UTC on 3 Feb is 4 Feb in India, and must still match
    the case dated 3 Feb. A case with no test row raises instead of being dropped."""
    import pandas as pd
    import pytest
    test = pd.DataFrame({"member_id": ["AK1", "AK2", "AK3"],
                         "index_time": pd.to_datetime(["2025-02-03 20:30", "2025-05-05 04:00", "2025-06-01 12:00"],
                                                      utc=True)})
    cases = pd.DataFrame({"member_id": ["AK2", "AK1"], "index_date": ["2025-05-05", "2025-02-03"],
                          "kind": ["false positive", "false negative"]})
    pick = script.match_cases(test, cases)
    assert pick["member_id"].tolist() == ["AK2", "AK1"] and pick["index"].tolist() == [1, 0]
    with pytest.raises(ValueError, match="no test row"):
        script.match_cases(test, cases.assign(index_date=["2025-05-05", "2025-02-04"]))


def test_the_test_rows_are_explained_against_the_development_background():
    import numpy as np
    import pandas as pd
    from akosmd_risk.explain import contributions as C
    from akosmd_risk.models.data import model_settings
    from akosmd_risk.models.logistic import make_model
    rng = np.random.default_rng(0)
    dev = pd.DataFrame({"demo_age": rng.integers(20, 60, 400).astype(float)})
    dev["label"] = (rng.random(400) < 1 / (1 + np.exp(-(dev["demo_age"] - 40) / 5))).astype(int)
    test = dev.assign(demo_age=dev["demo_age"] + 10)
    saved = {"model": make_model(1.0, model_settings()).fit(dev[["demo_age"]], dev["label"]), "columns": ["demo_age"]}
    e = script.explain_test(saved, dev, test)
    assert e.base == C.logistic(saved, dev).base
    assert e.contributions["demo_age"].mean() > 0            # older than the background, so above the base
    assert e.gap() < 1e-10


def test_every_model_feature_needs_a_text_part_or_a_listing():
    s = {"reason_texts": {"Age": [["demo_age", "age", "{:.0f}"]]}, "left_out_of_reason_texts": {"t": ["kiosk_x"]}}
    assert script.text_coverage(["demo_age", "kiosk_x", "home_y"], s, "t") == ["home_y"]
