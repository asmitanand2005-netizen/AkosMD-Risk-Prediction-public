"""Step 4c integration: the hypertension labels on a synthetic export run through the adapter, and
the truth months of design 7.3 on hand-built rows."""
import pandas as pd
import pytest

from akosmd_risk.checks.hypertension_truth import noise_needed, true_bp_status
from akosmd_risk.labels.hypertension import AT_RISK, hypertension_labels

DAY = pd.Timedelta(days=1)


@pytest.fixture(scope="module")
def labelled(adapted):
    return hypertension_labels(adapted["tables"]).index_dates


def test_every_candidate_has_one_status_and_labels_only_where_labelled(labelled):
    X = labelled
    assert set(X["status"]) <= {"not_included", "not_at_risk", "dropped", "labelled"}
    assert X.loc[X["status"] == "labelled", "label"].notna().all()
    assert X.loc[X["status"] != "labelled", "label"].isna().all()
    assert (X["label"] == 1).sum() > 0 and (X["label"] == 0).sum() > 0


def test_no_label_comes_from_before_the_index_or_after_the_window(labelled):
    """Section 8 test 1 for hypertension: every completion behind a label 1 is in (T, T + 182 days]."""
    pos = labelled[labelled["label"] == 1]
    assert ((pos["completed_time"] > pos["index_time"]) & (pos["completed_time"] <= pos["index_time"] + 182 * DAY)).all()


def test_the_at_risk_index_reading_is_below_140_90(labelled):
    kept = labelled[labelled["status"].isin(["labelled", "dropped"])]
    assert not kept["high"].any()
    assert (labelled.loc[labelled["high"] & (labelled["reason"] == AT_RISK["index_high"]), "status"] == "not_at_risk").all()


def test_the_index_time_is_the_sync_time(labelled):
    assert (labelled["index_time"] == labelled["available_time"]).all()
    assert (labelled["index_time"] >= labelled["reading_time"]).all()


def test_truth_months_index_window_and_inner():
    """T on 10 March 2024 (Indian time): the index month is March; the window months are April to
    September (the month containing T + 182 days); the inner months stop before September."""
    T = pd.Timestamp("2024-03-10 10:00", tz="Asia/Kolkata").tz_convert("UTC")
    months = pd.date_range("2024-03-01", "2024-09-01", freq="MS").tz_localize("Asia/Kolkata").tz_convert("UTC")
    def monthly(sbp_by_month):
        return pd.DataFrame({"member_id": "M1", "month": months, "true_sbp": sbp_by_month, "true_dbp": 80.0})
    X = pd.DataFrame({"member_id": ["M1"], "index_time": [T]})
    s = true_bp_status(X, monthly([130, 130, 130, 130, 130, 130, 145])).iloc[0]          # only September high
    assert s["controlled_at_index"] and s["any_uncontrolled_window"] and not s["any_uncontrolled_inner"]
    assert s["true_loss"] and not s["true_loss_inner"] and s["window_max_sbp"] == 145
    s = true_bp_status(X, monthly([145, 130, 130, 130, 130, 130, 130])).iloc[0]          # only March (index) high
    assert s["uncontrolled_at_index"] and not s["any_uncontrolled_window"] and not s["true_loss"]


def test_noise_needed_in_standard_deviations():
    """True 130/80 in the month of completion: a kiosk reading needs (140 - 132) / 7 SD systolic or
    (90 - 81.2) / 5 diastolic, so 1.14; a home mean needs (135 - 127) / (7 / root 8) or
    (85 - 78.2) / (5 / root 8), so 3.23 (systolic)."""
    t = pd.Timestamp("2024-06-10 10:00", tz="Asia/Kolkata").tz_convert("UTC")
    month = pd.Timestamp("2024-06-01", tz="Asia/Kolkata").tz_convert("UTC")
    monthly = pd.DataFrame({"member_id": ["M1"], "month": [month], "true_sbp": [130.0], "true_dbp": [80.0]})
    care = {"kiosk_white_coat": 2.0, "kiosk_sd": [7.0, 5.0], "home_offset": [3.0, 7.0], "home_sd": [7.0, 5.0]}
    pos = pd.DataFrame({"member_id": ["M1", "M1"], "route": ["kiosk", "home"], "completed_time": [t, t]})
    z = noise_needed(pos, monthly, care)
    assert z.round(2).tolist() == [1.14, 3.23]
