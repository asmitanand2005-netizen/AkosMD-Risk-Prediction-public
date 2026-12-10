"""The sample-size script's derived incidence targets must be internally consistent."""
import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "estimate_sample_size.py"
spec = importlib.util.spec_from_file_location("estimate_sample_size", SCRIPT)
est = importlib.util.module_from_spec(spec)
spec.loader.exec_module(est)


def test_targets_are_consistent():
    t = est.incidence_targets()
    for i in (0, 1):
        normal, pre, overall = t["normal"][i], t["prediabetes"][i], t["overall"][i]
        assert normal < overall < pre, "the overall rate must sit between the two groups"
        # overall is exactly the prediabetes-weighted mix of the two group rates
        p = est.prediabetes_share()
        assert np.isclose(overall, (1 - p) * normal + p * pre)
    assert t["ratio"][0] <= t["ratio"][1]


def test_more_incidence_gives_more_events():
    low = est.diabetes_events(5_000, 10, np.random.default_rng(1))["events"]
    high = est.diabetes_events(5_000, 40, np.random.default_rng(1))["events"]
    assert high > low > 0


def test_zero_incidence_gives_no_events():
    # With zero incidence nobody can become a case.
    assert est.diabetes_events(2_000, 1e-9, np.random.default_rng(2))["events"] == 0
