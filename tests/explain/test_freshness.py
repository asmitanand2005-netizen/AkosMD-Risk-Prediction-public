"""Step 8b: "data as of" (design section 7, K7): the latest available time at or before the index time, among the
sources the model reads; a row that became visible later never counts (the two-timestamp rule)."""
import pandas as pd

from akosmd_risk.explain.freshness import available_times, data_as_of, sources_of


def t(x):
    return pd.Timestamp(x, tz="UTC")


def test_the_latest_row_visible_at_the_index_time():
    cases = pd.DataFrame({"member_id": ["A", "B", "C"], "index_time": [t("2025-03-01"), t("2025-03-01"), t("2025-03-01")]})
    times = pd.DataFrame({"member_id": ["A", "A", "A", "B"],
                          "available_time": [t("2025-01-10"), t("2025-02-20"), t("2025-03-02"), t("2025-03-01")]})
    got = data_as_of(cases, times)
    assert got.iloc[0] == t("2025-02-20")          # the 2 Mar row was not yet visible
    assert got.iloc[1] == t("2025-03-01")          # visible exactly at T counts
    assert pd.isna(got.iloc[2])                    # no row at all


def test_sources_follow_the_model_features():
    assert sources_of(["lab_hba1c_last", "kiosk_bmi_last", "demo_age"]) == [("lab_results", None), ("vitals", "kiosk")]
    assert ("vitals", "home_bp") in sources_of(["home_sbp_mean_30"])


def test_available_times_reads_only_the_members_and_the_device(tmp_path):
    (tmp_path / "canonical").mkdir()
    pd.DataFrame({"member_id": ["A", "A", "B"], "available_time": [t("2025-01-01"), t("2025-02-01"), t("2025-03-01")],
                  "device_type": ["kiosk", "home_bp", "kiosk"]}).to_parquet(tmp_path / "canonical" / "vitals.parquet")
    got = available_times([tmp_path], ["A"], [("vitals", "kiosk")])
    assert got["available_time"].tolist() == [t("2025-01-01")]
