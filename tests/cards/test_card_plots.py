"""Step 8c: the binned table beside each dependence plot, and the plots themselves (src/akosmd_risk/cards/plots.py)."""
import numpy as np
import pandas as pd

from akosmd_risk.cards.plots import MISSING, binned, dependence_plot, summary_plot


def test_a_flag_gets_one_bin_per_value_and_missing_its_own():
    v = pd.Series([0, 1, 1, np.nan, 0, 1])
    c = pd.Series([-1.0, 2.0, 4.0, 0.5, -3.0, 0.0])
    b = binned(v, c)
    assert b["bin"].tolist() == ["1", "2", MISSING]
    assert b["rows"].tolist() == [2, 3, 1]
    assert b["mean_contribution"].tolist() == [-2.0, 2.0, 0.5]
    assert b.loc[0, "low"] == 0 and b.loc[1, "high"] == 1


def test_a_continuous_value_gets_bins_of_about_equal_size_in_order():
    v = pd.Series(np.arange(1000, dtype=float) ** 2)          # skewed: bins by range would be very unequal
    b = binned(v, v / 100, n_bins=10)
    assert len(b) == 10 and (b["rows"] == 100).all()
    assert b["mean_value"].is_monotonic_increasing and MISSING not in b["bin"].tolist()
    assert b.loc[0, "low"] == 0 and b.loc[9, "high"] == 999 ** 2
    assert np.allclose(b["mean_contribution"], b["mean_value"] / 100)       # the bin's own rows, not another's


def test_the_rows_add_up():
    rng = np.random.default_rng(0)
    v = pd.Series(rng.normal(size=500)).mask(rng.random(500) < 0.1)
    b = binned(v, pd.Series(rng.normal(size=500)))
    assert b["rows"].sum() == 500 and b.iloc[-1]["bin"] == MISSING


def test_plots_are_written(tmp_path):
    v = pd.Series(np.linspace(0, 1, 50))
    summary_plot(pd.Series({"a": 0.3, "b": 0.1}), tmp_path / "s.png", "t")
    dependence_plot(v, v * 2, binned(v, v * 2), tmp_path / "d" / "d.png", "a")
    assert (tmp_path / "s.png").stat().st_size > 1000 and (tmp_path / "d" / "d.png").stat().st_size > 1000
    assert b"Software" not in (tmp_path / "s.png").read_bytes()          # no version stamp
