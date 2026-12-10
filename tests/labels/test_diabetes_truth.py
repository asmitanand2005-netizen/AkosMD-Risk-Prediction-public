"""The truth checks of design 7.2 and 7.4, on hand-built truth rows and on the synthetic export."""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.checks.diabetes_truth import load_truth, share, treatment_at, truth_groups, wilson
from akosmd_risk.labels.diabetes import diabetes_labels

T = pd.Timestamp("2024-02-02 09:00", tz="UTC")
NAT = pd.NaT


def truth(rows, lapses=()):
    members = pd.DataFrame(rows, columns=["member_id", "dm_onset_at", "dm_dx_at", "dm_treat_at", "htn_treat_at",
                                          "pcos_metformin", "dm_known_at_join"])
    for c in ("dm_onset_at", "dm_dx_at", "dm_treat_at", "htn_treat_at"):
        members[c] = pd.to_datetime(members[c], utc=True)
    lp = pd.DataFrame(list(lapses), columns=["member_id", "lapse_start", "lapse_end"])
    for c in ("lapse_start", "lapse_end"):
        lp[c] = pd.to_datetime(lp[c], utc=True)
    return {"members": members, "lapses": lp}


def test_treatment_flags_design_7_4():
    """A statin-only member and a PCOS-metformin member count as neither; a PCOS member diagnosed
    later counts as diabetes-treated from her diagnosis; a lapse means not taking."""
    t = truth([("statin", NAT, NAT, NAT, NAT, False, False),
               ("pcos", NAT, NAT, NAT, NAT, True, False),
               ("pcos_dx", "2023-01-01", "2023-06-01", NAT, NAT, True, False),
               ("bp", NAT, NAT, NAT, "2022-01-01", False, False),
               ("bp_lapsed", NAT, NAT, NAT, "2022-01-01", False, False)],
              lapses=[("bp_lapsed", "2024-01-01", "2024-03-01")])
    ids = pd.Series(["statin", "pcos", "pcos_dx", "bp", "bp_lapsed"])
    f = treatment_at(t, ids, pd.Series([T] * 5))
    assert f["dm_treated"].tolist() == [False, False, True, False, False]
    assert f["bp_treated"].tolist() == [False, False, False, True, True]
    assert f["taking"].tolist() == [False, False, True, True, False]
    early = treatment_at(t, pd.Series(["pcos_dx"]), pd.Series([pd.Timestamp("2023-03-01", tz="UTC")]))
    assert not early["dm_treated"].iloc[0]


def test_truth_groups():
    t = truth([("a", "2024-06-01", NAT, NAT, NAT, False, False), ("b", "2024-01-01", NAT, NAT, NAT, False, False),
               ("c_near", "2025-04-01", NAT, NAT, NAT, False, False), ("c_later", "2025-09-01", NAT, NAT, NAT, False, False),
               ("d", NAT, NAT, NAT, NAT, False, False)])
    X = pd.DataFrame({"member_id": ["a", "b", "c_near", "c_later", "d"], "index_time": [T] * 5})
    assert truth_groups(X, t, 395).tolist() == ["A", "B", "C near", "C later", "D"]   # T + 395 days = 2025-03-02


def test_wilson_interval():
    lo, hi = wilson(63, 143)
    assert (round(lo, 3), round(hi, 3)) == (0.362, 0.522)
    assert wilson(0, 25)[0] == 0.0 and np.isnan(wilson(0, 0)[0])
    assert share(0, 0) == "no cases"


def test_on_the_synthetic_export_onsets_are_mostly_true(adapted):
    """Not a pass mark (D17): a sanity check that the labels and the truth are joined correctly. If the
    join were wrong (wrong member key, wrong window), label 1 would match the truth no better than
    label 0 does."""
    X = diabetes_labels(adapted["tables"]).index_dates
    K = X[X["status"] == "labelled"].copy()
    K["group"] = truth_groups(K, load_truth(adapted["raw_dir"]), 395)
    in_truth = K.groupby("label")["group"].apply(lambda g: g.isin(["A", "B", "C near"]).mean())
    assert in_truth[1] > 0.3 and in_truth[0] < 0.02
