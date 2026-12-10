"""Step 2b: the member population.

Statistical checks use 50,000 members and a fixed seed. Tolerances are 4.4
to 6.4 standard errors (computed in the step 2b review), so they are stable
but still catch real mistakes: a wrong share or rate lands far outside them.
"""
import copy

import numpy as np
import pandas as pd
import pytest

from akosmd_risk.synth.config import ConfigError, check_config, load_config, window
from akosmd_risk.synth.population import COLUMNS, SECONDS_PER_YEAR, bmi_at, make_population, truncated
from akosmd_risk.synth.rng import LAYERS, stream

N_BIG = 50_000


def config(n=2_000, seed=7):
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = n, seed
    return cfg


def members(n=2_000, seed=7):
    cfg = config(n, seed)
    return cfg, make_population(cfg)


@pytest.fixture(scope="module")
def big():
    return members(N_BIG, seed=11)


# ---------------------------------------------------------------- structure

def test_columns_and_types():
    _, df = members()
    assert list(df.columns) == COLUMNS
    assert df["member_id"].is_unique
    assert (df["member_idx"].to_numpy() == np.arange(len(df))).all()
    for col in ("birth_date", "joined_at", "left_at"):
        assert str(df[col].dt.tz) == "UTC", col
    assert (df["birth_date"] == df["birth_date"].dt.floor("D")).all(), "birth dates are whole days"
    assert df["fam_hx_diabetes"].dtype == bool and df["fam_hx_hypertension"].dtype == bool
    assert set(df["sex"]) == {"M", "F"}
    assert df.drop(columns=["left_at"]).notna().all().all(), "only left_at may be empty"


# ---------------------------------------------------------------- reproducibility and streams

def test_same_seed_same_members_and_different_seed_differs():
    _, a = members(seed=3)
    _, b = members(seed=3)
    _, c = members(seed=4)
    pd.testing.assert_frame_equal(a, b)
    assert not a["age_at_join"].equals(c["age_at_join"])


def test_adding_members_does_not_change_existing_ones():
    _, small = members(n=1_000, seed=9)
    _, large = members(n=1_001, seed=9)
    pd.testing.assert_frame_equal(small, large.iloc[:1_000])


def test_streams_differ_by_layer_and_purpose():
    firsts = {(layer, p): stream(42, layer, p).random() for layer in LAYERS for p in ("a", "b")}
    assert len(set(firsts.values())) == len(firsts), "every (layer, purpose) must give a different stream"
    assert stream(42, "body", "a").random() == firsts[("body", "a")], "same name, same stream"


def test_unknown_layer_is_rejected():
    with pytest.raises(ValueError, match="unknown layer"):
        stream(42, "bodyy", "a")


# Golden values pin the exact random output for seed 42. If they change, every
# generated file changes: a numpy upgrade, a renamed stream or a reordered LAYERS
# tuple would all do it. That must be a deliberate, logged decision, never an accident.
GOLDEN_FIRST_DRAWS = {
    "population": 0.5397401490864127,
    "body": 0.05161611057665483,
    "care": 0.586634519110068,
    "export": 0.45454331533551395,
}
GOLDEN_POPULATION_CHECKSUM = 5839681840594935698


def test_golden_stream_values():
    got = {layer: stream(42, layer, "golden").random() for layer in LAYERS}
    assert got == GOLDEN_FIRST_DRAWS


def test_golden_population_checksum():
    _, df = members(n=1_000, seed=42)
    checksum = int(pd.util.hash_pandas_object(df, index=True).sum() % (2 ** 63))
    assert checksum == GOLDEN_POPULATION_CHECKSUM


# ---------------------------------------------------------------- dates

def test_dates_are_consistent(big):
    cfg, df = big
    start, end = window(cfg)
    assert (df["joined_at"] >= start).all() and (df["joined_at"] <= end).all()
    assert (df["birth_date"] < df["joined_at"]).all()
    left = df["left_at"].dropna()
    assert (left >= df.loc[left.index, "joined_at"]).all()
    assert (left <= end).all()


def test_age_agrees_with_the_dates(big):
    _, df = big
    from_dates = (df["joined_at"] - df["birth_date"]).dt.total_seconds() / SECONDS_PER_YEAR
    assert np.allclose(from_dates, df["age_at_join"], atol=1e-9)


def test_window_is_indian_time():
    cfg = config()
    start, end = window(cfg)
    assert start == pd.Timestamp("2021-12-31 18:30", tz="UTC")       # 00:00 IST on 1 Jan 2022
    assert end == pd.Timestamp("2026-09-30 18:29:59", tz="UTC")      # 23:59:59 IST on 30 Sep 2026


def test_joining_pattern(big):
    cfg, df = big
    start, _ = window(cfg)
    days = (df["joined_at"] - start).dt.total_seconds() / 86400
    assert abs((days < 60).mean() - 0.70) < 0.01
    assert days.max() < 730


def test_leaving_rate(big):
    cfg, df = big
    _, end = window(cfg)
    stop = df["left_at"].fillna(end)
    person_years = ((stop - df["joined_at"]).dt.total_seconds() / SECONDS_PER_YEAR).sum()
    rate = df["left_at"].notna().sum() / person_years
    assert abs(rate - 0.15) < 0.006


# ---------------------------------------------------------------- shares and values

def test_age(big):
    _, df = big
    age = df["age_at_join"]
    assert age.min() >= 21 and age.max() <= 60.01        # dates are floored, so a hair over 60 is possible
    assert abs(age.mean() - 31.0) < 0.15
    assert abs((age <= 30).mean() - 0.519) < 0.01       # design: 51.9% aged 30 or under
    assert (age > 59.9).mean() < 0.0005, "truncation, not capping: no pile-up at 60"


def test_sex_and_family_history(big):
    _, df = big
    assert abs((df["sex"] == "F").mean() - 0.35) < 0.01
    assert abs(df["fam_hx_diabetes"].mean() - 0.30) < 0.01
    assert abs(df["fam_hx_hypertension"].mean() - 0.35) < 0.01


def test_height_by_sex(big):
    _, df = big
    for sex, mean, sd in (("M", 165.0, 7.0), ("F", 152.5, 6.0)):
        h = df.loc[df["sex"] == sex, "height_cm"]
        assert abs(h.mean() - mean) < 0.2
        assert abs(h.std() - sd) < 0.15


def test_bmi(big):
    _, df = big
    bmi = df["bmi_at_join"]
    assert bmi.between(13, 50).all()
    assert abs(bmi.mean() - 24.0) < 0.1
    assert abs(bmi.std() - 4.0) < 0.1
    assert abs((bmi >= 25).mean() - 0.401) < 0.01      # INDIAB urban 39.6%
    assert (bmi <= 13.01).mean() < 0.0005, "truncation, not clipping: no pile-up at the floor"
    assert abs(df["bmi_slope"].mean() - 0.25) < 0.01
    assert abs(df["bmi_slope"].std() - 0.35) < 0.01


def test_clients_and_cities(big):
    cfg, df = big
    for c in cfg["corporate_clients"]:
        share = (df["corporate_client"] == c["code"]).mean()
        assert abs(share - c["weight"]) < 0.01, c["code"]
        assert (df.loc[df["corporate_client"] == c["code"], "sector"] == c["sector"]).all()
    for city, weight in cfg["cities"].items():
        assert abs((df["city"] == city).mean() - weight) < 0.01, city


def test_truncated_redraws_out_of_range_values():
    rng = np.random.default_rng(0)
    x = truncated(lambda k: rng.normal(0, 1, k), 10_000, -2, 2)
    assert x.min() >= -2 and x.max() <= 2
    assert (np.abs(x) > 1.99).mean() < 0.005, "values are redrawn, not clipped onto the edges"


def test_truncated_fails_loudly_on_an_impossible_range():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="no value inside"):
        truncated(lambda k: rng.normal(0, 1, k), 100, 50, 60)


# ---------------------------------------------------------------- BMI path for the body layer

def test_bmi_at_joining_age_is_the_drawn_value(big):
    cfg, df = big
    assert np.allclose(bmi_at(df, df["age_at_join"].to_numpy(), cfg), df["bmi_at_join"])


def test_bmi_back_to_age_20_is_plausible(big):
    cfg, df = big
    at20 = bmi_at(df, np.full(len(df), 20.0), cfg)
    assert at20.min() >= 13 and at20.max() <= 50
    assert (at20 <= df["bmi_at_join"].to_numpy() + 1e-9).all(), "BMI before joining is never above BMI at joining"
    assert 21 < at20.mean() < 23.5


def test_bmi_forward_uses_the_personal_slope(big):
    cfg, df = big
    later = df["age_at_join"].to_numpy() + 4
    expected = np.clip(df["bmi_at_join"] + 4 * df["bmi_slope"], 13, 50)
    assert np.allclose(bmi_at(df, later, cfg), expected)


# ---------------------------------------------------------------- config checks

def _set(path, value):
    def change(c):
        node = c
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return change


BAD_CONFIGS = [
    (lambda c: c.pop("seed"), "missing key: seed"),
    (_set(["sead"], 1), "unknown keys"),
    (_set(["population", "bmi_mean_"], 24), "unknown keys"),
    (_set(["seed"], -1), "seed"),
    (_set(["n_members"], True), "n_members"),
    (_set(["n_members"], 0), "n_members"),
    (_set(["end"], "2021-01-01"), "start must be before end"),
    (_set(["end"], "not a date"), "not valid dates"),
    (_set(["population", "share_women"], 1.2), "share_women"),
    (_set(["population", "share_women"], "0.35"), "must be a number"),
    (_set(["population", "age_min"], 5), "at least 18 when the window starts"),
    (_set(["population", "age_gamma_shape"], 0), "age_gamma_shape"),
    (_set(["population", "bmi_sd"], 0), "bmi_sd"),
    (_set(["population", "join_early_days"], -5), "join_early_days"),
    (_set(["population", "join_late_days"], 5000), "join_late_days"),
    (_set(["population", "height_cm", "M"], [165, -7]), "height_cm.M"),
    (lambda c: c["population"].pop("bmi_sd"), "missing"),
    (lambda c: c["corporate_clients"][0].__setitem__("weight", 0.9), "weights must sum to 1"),
    (lambda c: (c["corporate_clients"][0].__setitem__("weight", -0.1),
                c["corporate_clients"][1].__setitem__("weight", 0.55)), "cannot be negative"),
    (lambda c: c["corporate_clients"][0].pop("sector"), "code, sector and weight"),
    (_set(["cities", "Pune"], 0.5), "city shares must sum to 1"),
    (_set(["measurement", "care", "bp_noise_correlation"], 1.5), "bp_noise_correlation"),
    (_set(["measurement", "care", "bp_noise_correlation"], -1.01), "bp_noise_correlation"),
    (_set(["measurement", "care", "hba1c_cv"], -0.01), "hba1c_cv"),
    (_set(["measurement", "care", "other_lab_cv"], float("nan")), "other_lab_cv"),
    (_set(["measurement", "care", "lab_offset_glucose"], -0.02), "lab_offset_glucose"),
    (_set(["measurement", "care", "weight_sd"], "0.8"), "weight_sd"),
    (_set(["measurement", "care", "kiosk_sd"], [7.0, -5.0]), "kiosk_sd"),
    (_set(["measurement", "care", "home_sd"], [7.0]), "home_sd"),
    (_set(["measurement", "care", "home_offset"], [3.0, float("inf")]), "home_offset"),
    (_set(["measurement", "care", "kiosk_white_coat"], None), "kiosk_white_coat"),
]


@pytest.mark.parametrize("change, message", BAD_CONFIGS, ids=[m for _, m in BAD_CONFIGS])
def test_bad_config_is_rejected(change, message):
    cfg = copy.deepcopy(load_config())
    change(cfg)
    with pytest.raises(ConfigError, match=message):
        check_config(cfg)


@pytest.mark.parametrize("key, value", [("kiosk_white_coat", -2.0), ("home_offset", [-3.0, 7.0]),
                                        ("bp_noise_correlation", -1), ("bp_noise_correlation", 1),
                                        ("kiosk_sd", [0, 0])])
def test_edge_measurement_settings_are_accepted(key, value):
    """Shifts may go either way; a correlation of exactly -1 or 1 and zero noise are allowed."""
    cfg = copy.deepcopy(load_config())
    cfg["measurement"]["care"][key] = value
    check_config(cfg)
