"""Step 8b: exact contributions, groups, top factors and the reference risk (docs/design/phase8_explanations.md
sections 3 to 5 and 7), on a small hand-built model fitted the way step 6c fits the real one."""
import numpy as np
import pandas as pd
import pytest

from akosmd_risk.explain import contributions as C
from akosmd_risk.explain.groups import (age_band, group_of, grouped, reference_for, reference_risks, settings,
                                        top_factors)
from akosmd_risk.models.data import model_settings
from akosmd_risk.models.logistic import make_model

S = model_settings()
X = settings()


def rows(n=1500, seed=0):
    """A continuous lab value with 30% missing (a spline feature), its indicator, a flag, a count and age."""
    rng = np.random.default_rng(seed)
    hba1c = pd.Series(rng.normal(5.6, 0.4, n)).mask(rng.random(n) < 0.3)
    age = rng.integers(21, 65, n).astype(float)
    flag = (rng.random(n) < 0.2).astype(int)
    lp = -4 + 3 * (hba1c.fillna(5.6) - 5.6) + 0.03 * (age - 40) + 0.8 * flag
    return pd.DataFrame({"lab_hba1c_last": hba1c, "lab_hba1c_last_missing": hba1c.isna().astype(int),
                         "lab_prediabetic_last": flag, "kiosk_visits_n": rng.integers(0, 5, n).astype(float),
                         "demo_age": age, "demo_male": rng.choice([0.0, 1.0, np.nan], n, p=[0.5, 0.45, 0.05]),
                         "label": (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(int)})


COLS = ["lab_hba1c_last", "lab_hba1c_last_missing", "lab_prediabetic_last", "kiosk_visits_n", "demo_age"]


@pytest.fixture(scope="module")
def fitted():
    d = rows()
    model = make_model(1.0, S).fit(d[COLS], d["label"])
    return {"model": model, "columns": COLS}, d


# ---------------------------------------------------------------- exactness

def test_base_plus_contributions_is_the_log_odds(fitted):
    saved, d = fitted
    e = C.logistic(saved, d)
    assert e.gap() < 1e-10
    assert np.allclose(e.log_odds, saved["model"].decision_function(d[COLS]))
    assert list(e.contributions.columns) == ["lab_hba1c_last", "lab_prediabetic_last", "kiosk_visits_n", "demo_age"]


def test_contributions_match_the_slow_definition(fitted):
    """The brute-force check catches an expanded column credited to the wrong feature, which additivity cannot."""
    saved, d = fitted
    e = C.logistic(saved, d)
    assert C.brute_force_gap(saved, d, e, n_rows=8, n_back=60) < 1e-10


def test_a_column_credited_to_the_wrong_feature_is_caught(fitted, monkeypatch):
    saved, d = fitted
    real = C.column_owners

    def swapped(prep):
        owners = real(prep)
        i = owners.index("kiosk_visits_n")
        owners[0], owners[i] = owners[i], owners[0]          # one spline piece credited to the count
        return owners

    monkeypatch.setattr(C, "column_owners", swapped)
    e = C.logistic(saved, d)
    assert e.gap() < 1e-10                                  # additivity still holds
    assert C.brute_force_gap(saved, d, e, n_rows=8, n_back=60) > 1e-3   # but the slow definition disagrees


def test_the_indicator_joins_its_feature_and_the_base_is_the_background_mean(fitted):
    saved, d = fitted
    e = C.logistic(saved, d)
    assert "lab_hba1c_last_missing" not in e.contributions.columns
    assert np.allclose(e.contributions.mean(), 0, atol=1e-12)          # centred on the background
    assert e.base == pytest.approx(e.log_odds.mean())
    other = C.logistic(saved, d.iloc[:10], background=d)
    assert other.base == pytest.approx(e.base)
    assert np.allclose(other.contributions.to_numpy(), e.contributions.iloc[:10].to_numpy())


def test_recalibrated_scale_keeps_the_identity(fitted):
    saved, d = fitted
    e = C.logistic(saved, d).scaled({"slope": 1.18, "intercept": 0.67})
    assert e.gap() < 1e-10
    assert e.base == pytest.approx(1.18 * C.logistic(saved, d).base + 0.67)


def test_owners_refuse_an_uneven_spline_split(fitted):
    saved, _ = fitted

    class Odd:
        spline_cols_ = ["a", "b"]
        linear_cols_ = ["c"]

        class spline_:
            n_features_out_ = 5

    with pytest.raises(ValueError, match="divide evenly"):
        C.column_owners(Odd)


def test_lightgbm_contributions_add_up():
    lgb = pytest.importorskip("lightgbm")
    d = rows(800, seed=1)
    booster = lgb.train({"objective": "binary", "num_leaves": 4, "verbose": -1, "min_data_in_leaf": 20},
                        lgb.Dataset(d[COLS], d["label"]), num_boost_round=20)
    e = C.lightgbm(booster, d[COLS])
    assert e.gap() < 1e-9 and "lab_hba1c_last_missing" not in e.contributions.columns


# ---------------------------------------------------------------- groups and top factors

def test_every_feature_of_both_tasks_has_its_design_group():
    g = X["groups"]
    assert group_of("lab_hba1c_slope_year", g) == "Blood sugar"
    assert group_of("lab_prediabetic_last", g) == "Blood sugar"            # K4: the flag comes from the same results
    assert group_of("home_sessions_n_30", g) == "Home BP monitoring"       # K4: measuring is not a BP level
    assert group_of("home_sbp_mean_30", g) == "Home BP levels"
    assert group_of("rx_bp_days_since_last", g) == "BP medicines"
    assert group_of("rx_statin", g) == "Other medicines"
    with pytest.raises(ValueError, match="no group"):
        group_of("unknown_feature", g)


def test_groups_sum_exactly_and_keep_the_identity(fitted):
    saved, d = fitted
    e = C.logistic(saved, d)
    g = grouped(e.contributions, X["groups"])
    assert list(g.columns) == ["Blood sugar", "Kiosk visits", "Age"]
    assert np.allclose(g.sum(axis=1), e.contributions.sum(axis=1))
    assert np.allclose(g["Blood sugar"], e.contributions["lab_hba1c_last"] + e.contributions["lab_prediabetic_last"])


def test_top_factors_rank_by_size_and_keep_direction():
    g = pd.DataFrame({"Blood sugar": [0.9, -0.1], "Age": [-1.2, 0.0], "Kiosk visits": [0.05, 0.3]})
    t = top_factors(g, 2)
    first = t[t["row"] == 0]
    assert first["group"].tolist() == ["Age", "Blood sugar"] and first["direction"].tolist() == ["lowers", "raises"]
    second = t[t["row"] == 1]
    assert second["group"].tolist() == ["Kiosk visits", "Blood sugar"]          # an exact 0 is never a factor
    assert top_factors(g, 5).groupby("row").size().tolist() == [3, 2]


# ---------------------------------------------------------------- the reference risk (K8)

def test_reference_risk_is_the_median_of_the_age_band_and_sex():
    bands = [[18, 30], [30, 40], [40, 200]]
    age = pd.Series([25, 26, 27, 35, 45, 45], dtype=float)
    male = pd.Series([1.0, 1.0, 1.0, 0.0, np.nan, np.nan])
    risk = np.array([0.01, 0.02, 0.90, 0.05, 0.10, 0.20])
    t = reference_risks(risk, age, male, bands)
    cell = t.set_index(["age_band", "sex"])
    assert cell.loc[("18 to 29", "male"), "median_risk"] == 0.02           # the median, not the mean (0.31)
    assert cell.loc[("40 and over", "not recorded"), "rows"] == 2
    looked = reference_for(t, pd.Series([28.0, 35.0, 33.0]), pd.Series([1.0, 0.0, 1.0]), bands)
    assert looked.iloc[0] == 0.02 and looked.iloc[1] == 0.05
    assert looked.iloc[2] == 0.05                 # no male of 30 to 39: the band, both sexes (one female row)


def test_small_reference_cells_fall_back_to_the_band_then_to_everyone():
    """The user's decision of 3 Nov 2026: at least 30 rows per cell, else the age band with both sexes, else all."""
    bands = [[18, 30], [30, 200]]
    age = pd.Series([20.0] * 40 + [50.0] * 5)
    male = pd.Series([1.0] * 35 + [np.nan] * 5 + [0.0] * 5)
    risk = np.r_[np.full(35, 0.01), np.full(5, 0.50), np.full(5, 0.30)]
    t = reference_risks(risk, age, male, bands, min_rows=30).set_index(["age_band", "sex"])
    assert t.loc[("18 to 29", "male"), "source"] == "age band and sex"
    assert t.loc[("18 to 29", "male"), "median_risk"] == 0.01
    assert t.loc[("18 to 29", "not recorded"), "source"] == "age band, both sexes"
    assert t.loc[("18 to 29", "not recorded"), "median_risk"] == 0.01         # the band's 40 rows
    assert t.loc[("30 and over", "female"), "source"] == "all rows"           # the band has only 5 rows
    assert t.loc[("30 and over", "female"), "median_risk"] == pytest.approx(np.median(risk))


def test_age_bands_match_the_signed_plan():
    bands = [[18, 30], [30, 40], [40, 50], [50, 60], [60, 200]]
    assert age_band(pd.Series([18.0, 29.0, 30.0, 59.0, 60.0, 90.0]), bands).tolist() == [
        "18 to 29", "18 to 29", "30 to 39", "50 to 59", "60 and over", "60 and over"]
