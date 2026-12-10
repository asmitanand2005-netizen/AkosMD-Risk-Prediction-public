"""Load and check configs/synthetic.yaml.

A mistake in the config (a share above 1, weights that do not sum to 1, a
misspelt key, a negative spread) must fail loudly with a clear message before
any data is generated, not quietly produce strange members or a raw numpy
error.
"""
from __future__ import annotations

import math
import numbers
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "synthetic.yaml"
LOCAL_TZ = "Asia/Kolkata"      # AkosMD operates in India; the window is defined in local time

TOP_KEYS = {"seed", "n_members", "start", "end", "corporate_clients", "cities", "population", "body", "measurement",
            "care", "export"}
CARE_PROBABILITIES = ("checkup_attendance", "acute_otc_order", "acute_steroid_order", "known_dm_at_join",
                      "abnormal_followup", "start_metformin", "prediabetes_repeat", "symptom_consult_per_month", "intensify_dm",
                      "pcos_metformin", "strips_share", "htn_aware_at_join", "htn_treated_if_aware",
                      "htn_dx_after_flags", "start_bp_drug", "intensify_bp", "rpm_enrol", "own_cuff",
                      "lapse_engagement", "lapse_end_per_month", "statin_share", "note_close_quick",
                      "bp_reoffer")
CARE_DAY_RANGES = ("checkup_first_days", "followup_days", "repeat_test_days", "prediabetes_repeat_days",
                   "htn_dx_days", "htn_confirm_days", "report_delay_hours", "delivery_hours")
CARE_KEYS = set(CARE_PROBABILITIES) | set(CARE_DAY_RANGES) | {
    "lab_partners", "checkup_jitter_days", "panel", "extra_kiosk_per_year", "htn_followup_kiosk_months",
    "acute_consults_per_year", "symptom_glycaemia", "intensify_dm_hba1c", "intensify_bp_sbp",
    "home_readings_per_week", "adherence_beta", "epharmacy_share_beta", "bp_drug_effect",
    "bp_effect_per_10_above_150", "dm_drug_effects", "bp_ramp_months", "dm_ramp_months", "statin_age",
    "min_treated_sbp", "pcos_max_age", "pcos_metformin_effect", "htn_flag_days"}
MEASUREMENT_CARE_KEYS = {"hba1c_cv", "fpg_cv", "other_lab_cv", "lab_offset_hba1c", "lab_offset_glucose",
                         "kiosk_sd", "bp_noise_correlation", "kiosk_white_coat", "home_sd", "home_offset",
                         "weight_sd", "height_sd"}
GLYCAEMIA_KEYS = {"start_mean", "start_sd", "start_min", "start_max", "drift_per_year", "decline_rate", "personal_sd",
                  "decline_speed_mean", "decline_speed_sd", "decline_stop_rate", "fam_hx_effect",
                  "bmi_effect_per_5", "male_effect", "age_effect_per_decade", "fluct_sd", "fluct_years",
                  "short_sd", "short_years", "cap",
                  "prediabetes_level", "onset_level", "fpg_onset", "fpg_anchor_glycaemia", "fpg_anchor",
                  "fpg_slope", "fpg_offset_sd", "fpg_floor"}
BP_KEYS = {"start_mean", "personal_level_sd", "male_effect", "fam_hx_effect", "bmi_effect", "yearly_rise_mean",
           "yearly_rise_sd", "fluct_sd", "fluct_years", "dbp_ratio", "dbp_offset_mean", "dbp_offset_sd",
           "onset_sbp", "onset_dbp", "min_pulse_pressure", "dbp_floor"}
EXPORT_SHARES = ("fam_hx_blank", "city_variant", "test_account_share", "lab_name_variant", "lab_flag_suffix",
                 "fpg_in_mmol", "hba1c_ifcc", "specimen_rejected", "lab_duplicate", "lab_amended", "kiosk_usual",
                 "cuff_error", "height_blank", "weight_blank", "home_manual_owner", "manual_swap", "home_duplicate",
                 "clock_reset_device", "icd_missing", "icd_no_dot", "order_cancelled", "gender_not_recorded")
EXPORT_RANGES = ("amend_delay_days", "kiosks_per_site", "clock_reset_days", "cancel_days_before")
EXPORT_KEYS = set(EXPORT_SHARES) | set(EXPORT_RANGES) | {"fpg_mislabelled"}
SHARES = ("share_women", "fam_hx_diabetes", "fam_hx_hypertension", "join_early_share")
POSITIVE = ("age_gamma_shape", "age_gamma_scale", "bmi_sd", "bmi_slope_sd", "join_early_days", "join_late_days")
NUMBERS = SHARES + POSITIVE + ("age_min", "age_max", "bmi_mean", "bmi_min", "bmi_max",
                               "bmi_slope_mean", "bmi_backward_gain_per_year", "leave_rate_per_year")
POPULATION_KEYS = set(NUMBERS) | {"height_cm"}
BODY_START_AGE = 18            # the body layer simulates everyone from this age (synth/body.py)


class ConfigError(ValueError):
    pass


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    check_config(cfg)
    return cfg


def window(cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Start (00:00 on the start date) and end (23:59:59 on the end date) in
    Indian time, returned as UTC timestamps like everything else."""
    start = pd.Timestamp(cfg["start"]).tz_localize(LOCAL_TZ)
    end = pd.Timestamp(cfg["end"]).tz_localize(LOCAL_TZ) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def _is_number(x) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _is_int(x) -> bool:
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


def _check_body(body, need) -> None:
    need(isinstance(body, dict) and set(body) == {"glycaemia", "blood_pressure"},
         "body needs exactly glycaemia and blood_pressure")
    for name, keys in (("glycaemia", GLYCAEMIA_KEYS), ("blood_pressure", BP_KEYS)):
        section = body[name]
        need(isinstance(section, dict), f"body.{name} must be a mapping")
        missing, unknown = keys - set(section), set(section) - keys
        need(not missing, f"body.{name} is missing {sorted(missing)}")
        need(not unknown, f"body.{name} has unknown keys (typo?): {sorted(unknown)}")
        for key in keys:
            need(_is_number(section[key]), f"body.{name}.{key} must be a number")
    g, bp = body["glycaemia"], body["blood_pressure"]
    for key in ("start_sd", "decline_rate", "personal_sd", "decline_speed_mean", "decline_speed_sd",
                "fluct_sd", "fluct_years", "short_years"):
        need(g[key] > 0, f"body.glycaemia.{key} must be greater than 0")
    need(g["drift_per_year"] >= 0, "body.glycaemia.drift_per_year cannot be negative")
    need(g["short_sd"] >= 0, "body.glycaemia.short_sd cannot be negative")
    need(g["decline_stop_rate"] >= 0, "body.glycaemia.decline_stop_rate cannot be negative")
    need(g["fpg_offset_sd"] >= 0 and g["fpg_slope"] > 0, "body.glycaemia FPG offset SD must be >= 0 and slope > 0")
    need(g["start_min"] < g["start_mean"] < g["start_max"] < g["onset_level"],
         "body.glycaemia needs start_min < start_mean < start_max < onset_level")
    need(0 < g["fpg_floor"] < g["fpg_onset"], "body.glycaemia.fpg_floor must be between 0 and fpg_onset")
    need(g["start_mean"] < g["prediabetes_level"] < g["onset_level"] < g["cap"],
         "body.glycaemia needs start_mean < prediabetes_level < onset_level < cap")
    for key in ("personal_level_sd", "yearly_rise_sd", "fluct_sd", "fluct_years", "dbp_offset_sd"):
        need(bp[key] > 0, f"body.blood_pressure.{key} must be greater than 0")
    need(0 < bp["dbp_ratio"] < 1, "body.blood_pressure.dbp_ratio must be between 0 and 1")
    need(bp["start_mean"] < bp["onset_sbp"], "body.blood_pressure.start_mean must be below onset_sbp")


def _check_measurement_care(mc, need) -> None:
    """Noise sizes (SDs, CVs, the largest lab offset) cannot be negative; a correlation lies in [-1, 1].
    The white-coat and home offsets are shifts in either direction, so any finite number will do."""
    def number(x) -> bool:
        return _is_number(x) and math.isfinite(x)

    def pair(x) -> bool:
        return isinstance(x, list) and len(x) == 2 and all(number(v) for v in x)

    for key in ("hba1c_cv", "fpg_cv", "other_lab_cv", "lab_offset_hba1c", "lab_offset_glucose", "weight_sd",
                "height_sd"):
        need(number(mc[key]) and mc[key] >= 0, f"measurement.care.{key} must be a number >= 0")
    for key in ("kiosk_sd", "home_sd"):
        need(pair(mc[key]) and min(mc[key]) >= 0, f"measurement.care.{key} must be [systolic, diastolic] SDs >= 0")
    need(pair(mc["home_offset"]), "measurement.care.home_offset must be [morning, evening] numbers")
    need(number(mc["kiosk_white_coat"]), "measurement.care.kiosk_white_coat must be a number")
    r = mc["bp_noise_correlation"]
    need(number(r) and -1 <= r <= 1, "measurement.care.bp_noise_correlation must be between -1 and 1")


def _check_care(care, need) -> None:
    need(isinstance(care, dict), "care must be a mapping")
    missing, unknown = CARE_KEYS - set(care), set(care) - CARE_KEYS
    need(not missing, f"care is missing {sorted(missing)}")
    need(not unknown, f"care has unknown keys (typo?): {sorted(unknown)}")
    for key in CARE_PROBABILITIES:
        need(_is_number(care[key]) and 0 <= care[key] <= 1, f"care.{key} must be a probability between 0 and 1")
    for key in CARE_DAY_RANGES:
        r = care[key]
        need(isinstance(r, list) and len(r) == 2 and all(_is_number(v) for v in r) and 0 <= r[0] <= r[1],
             f"care.{key} must be [low, high] with 0 <= low <= high")
    need(isinstance(care["lab_partners"], list) and len(care["lab_partners"]) > 0, "care.lab_partners is empty")
    need(isinstance(care["panel"], dict) and set(care["panel"]) == {"hba1c", "fpg", "creatinine", "total_chol"}
         and all(0 <= v <= 1 for v in care["panel"].values()), "care.panel needs the four tests with probabilities")
    for key in ("adherence_beta", "epharmacy_share_beta"):
        need(isinstance(care[key], list) and len(care[key]) == 2 and all(_is_number(v) and v > 0 for v in care[key]),
             f"care.{key} must be two positive Beta parameters")
    for key in ("extra_kiosk_per_year", "acute_consults_per_year", "home_readings_per_week", "bp_drug_effect"):
        need(_is_number(care[key]) and care[key] >= 0, f"care.{key} cannot be negative")


def _check_export(ex: dict, care: dict, need) -> None:
    need(isinstance(ex, dict), "export must be a mapping")
    missing, unknown = EXPORT_KEYS - set(ex), set(ex) - EXPORT_KEYS
    need(not missing, f"export is missing {sorted(missing)}")
    need(not unknown, f"export has unknown keys (typo?): {sorted(unknown)}")
    for key in EXPORT_SHARES:
        need(_is_number(ex[key]) and 0 <= ex[key] <= 1, f"export.{key} must be between 0 and 1")
    for key in EXPORT_RANGES:
        pair = ex[key]
        need(isinstance(pair, list) and len(pair) == 2 and all(_is_number(v) for v in pair) and 0 < pair[0] <= pair[1],
             f"export.{key} must be [low, high] with 0 < low <= high")
    mis = ex["fpg_mislabelled"]
    need(isinstance(mis, dict) and set(mis) == {"partner", "from", "to"},
         "export.fpg_mislabelled needs exactly partner, from and to")
    need(mis["partner"] in care["lab_partners"], "export.fpg_mislabelled.partner must be one of care.lab_partners")
    try:
        ok = pd.Timestamp(str(mis["from"])) < pd.Timestamp(str(mis["to"]))
    except (ValueError, TypeError):
        ok = False
    need(ok, "export.fpg_mislabelled needs valid dates with from before to")
    # Phase 3 judges a lab's units per calendar month, so the stretch must cover whole months.
    need(ok and pd.Timestamp(str(mis["from"])).day == 1 and pd.Timestamp(str(mis["to"])).day == 1,
         "export.fpg_mislabelled must start and end on the 1st of a month (Phase 3 judges units per lab-month)")


def check_config(cfg: dict) -> None:
    def need(condition: bool, message: str) -> None:
        if not condition:
            raise ConfigError(message)

    need(isinstance(cfg, dict), "config must be a mapping")
    for key in sorted(TOP_KEYS):
        need(key in cfg, f"missing key: {key}")
    unknown = set(cfg) - TOP_KEYS
    need(not unknown, f"unknown keys (typo?): {sorted(unknown)}")

    need(_is_int(cfg["seed"]) and cfg["seed"] >= 0, "seed must be a non-negative integer")
    need(_is_int(cfg["n_members"]) and cfg["n_members"] > 0, "n_members must be a positive integer")
    try:
        start, end = window(cfg)
    except (ValueError, TypeError) as e:
        raise ConfigError(f"start/end are not valid dates: {e}") from None
    need(start < end, "start must be before end")
    window_days = (end - start).total_seconds() / 86400

    clients = cfg["corporate_clients"]
    need(isinstance(clients, list) and len(clients) > 0, "corporate_clients must be a non-empty list")
    for c in clients:
        need(isinstance(c, dict) and {"code", "sector", "weight"} <= set(c),
             "each corporate client needs code, sector and weight")
        need(_is_number(c["weight"]) and c["weight"] >= 0, "corporate client weights cannot be negative")
    codes = [c["code"] for c in clients]
    need(len(set(codes)) == len(codes), "corporate client codes must be unique")
    need(abs(sum(c["weight"] for c in clients) - 1) < 1e-9, "corporate client weights must sum to 1")

    cities = cfg["cities"]
    need(isinstance(cities, dict) and len(cities) > 0, "cities must be a non-empty mapping")
    need(all(_is_number(v) and v >= 0 for v in cities.values()), "city shares cannot be negative")
    need(abs(sum(cities.values()) - 1) < 1e-9, "city shares must sum to 1")

    pop = cfg["population"]
    need(isinstance(pop, dict), "population must be a mapping")
    missing, unknown = POPULATION_KEYS - set(pop), set(pop) - POPULATION_KEYS
    need(not missing, f"population is missing {sorted(missing)}")
    need(not unknown, f"population has unknown keys (typo?): {sorted(unknown)}")
    for key in NUMBERS:
        need(_is_number(pop[key]), f"population.{key} must be a number")
    for key in SHARES:
        need(0 <= pop[key] <= 1, f"population.{key} must be between 0 and 1")
    for key in POSITIVE:
        need(pop[key] > 0, f"population.{key} must be greater than 0")
    need(pop["age_min"] - pop["join_late_days"] / 365.25 >= BODY_START_AGE,
         f"everyone must be at least {BODY_START_AGE} when the window starts (the body is simulated from that age): "
         "raise population.age_min or lower join_late_days")
    need(pop["age_min"] < pop["age_max"], "age_min must be below age_max")
    need(pop["bmi_min"] < pop["bmi_mean"] < pop["bmi_max"], "bmi_mean must lie between bmi_min and bmi_max")
    need(pop["bmi_backward_gain_per_year"] >= 0, "population.bmi_backward_gain_per_year cannot be negative")
    need(pop["join_early_days"] < pop["join_late_days"] <= window_days,
         "need 0 < join_early_days < join_late_days <= length of the window in days")
    need(pop["leave_rate_per_year"] >= 0, "leave_rate_per_year cannot be negative")

    _check_body(cfg["body"], need)
    meas = cfg["measurement"]
    need(isinstance(meas, dict) and set(meas) == {"study", "care"}, "measurement needs exactly: study, care")
    mc = meas["care"]
    need(isinstance(mc, dict) and set(mc) == MEASUREMENT_CARE_KEYS,
         f"measurement.care needs exactly {sorted(MEASUREMENT_CARE_KEYS)}")
    _check_measurement_care(mc, need)
    _check_care(cfg["care"], need)
    _check_export(cfg["export"], cfg["care"], need)
    study = meas["study"]
    need(isinstance(study, dict) and set(study) == {"hba1c_cv", "fpg_cv", "bp_sd"},
         "measurement.study needs exactly hba1c_cv, fpg_cv and bp_sd")
    for key in ("hba1c_cv", "fpg_cv"):
        need(_is_number(study[key]) and 0 <= study[key] < 0.2, f"measurement.study.{key} must be between 0 and 0.2")
    need(_is_number(study["bp_sd"]) and 0 <= study["bp_sd"] < 20, "measurement.study.bp_sd must be between 0 and 20")

    heights = pop["height_cm"]
    need(isinstance(heights, dict) and set(heights) == {"M", "F"}, "height_cm needs exactly M and F")
    for sex, pair in heights.items():
        need(isinstance(pair, list) and len(pair) == 2 and all(_is_number(v) for v in pair) and pair[1] > 0,
             f"height_cm.{sex} must be [mean, SD] with SD > 0")
