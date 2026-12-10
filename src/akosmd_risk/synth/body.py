"""Step 2c: the body layer, the hidden truth (design sections 5 and 6.1).

Every member's blood sugar ("glycaemia", on the HbA1c scale), fasting glucose
and blood pressure move forward month by month from age 18 to the end of the
window. (Everyone is at least 21 when joining and joins at most two years into
the window, so starting at 18 covers every month of the window; config.py
checks it.) Nothing here knows about doctors, tests or medicines: these are
the values the member would have WITHOUT treatment. The care layer (step 2d)
subtracts treatment effects after a diagnosis.

Glycaemia G = trend + fluctuation.
- The trend starts at a personal level near `start_mean` at age 18 (never above
  `start_max`, so teenagers do not start diabetic) and drifts up slowly with
  age. Some people sit stably in the prediabetes range for years.
- At a random moment a "decline" may start (falling insulin secretion). The
  monthly chance is raised by risk factors and varies between people. While a
  decline runs, the trend climbs at a personal speed. A decline can also stop
  at a random moment, leaving the person stuck at a higher level. This
  matches the Whitehall II picture of flat glucose for years and a sharp rise
  before diagnosis (Tabak 2009). Nothing chooses an onset date in advance.
- The fluctuation has two parts, both Ornstein-Uhlenbeck processes (they
  wander away and are pulled back): a slow one over about `fluct_years`, and a
  fast one over a few months (`short_years`) for the real month-to-month ups
  and downs of diet, weight, illness and stress. The fast part is what keeps
  the next 12 months genuinely uncertain even for someone near the threshold.

Fasting glucose FPG = anchor + slope x (G - anchor HbA1c) + a fixed personal
offset (design 5.3), never below a physiological floor, so some people run
high on fasting glucose and others on HbA1c, as in real life.

Diabetes onset is the first month the 3-month average of G reaches 6.5% OR the
3-month average of FPG reaches 126 mg/dL, the same either-or rule doctors use.
Hypertension onset is the first month the 3-month average reaches 140
systolic or 90 diastolic. Onset dates are the start of the onset month.

Randomness: each calendar month's shocks have their own named stream (for
example "glyc_shock_2003-07"), so no member's path depends on any other
member, not even on who the oldest member is.

Everything in `Body.members` is hidden truth (decline dates and speeds, true
values at joining, onset dates). It exists for checking and for the oracle,
and must never become a model feature.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from akosmd_risk.synth.config import LOCAL_TZ, window
from akosmd_risk.synth.population import DAYS_PER_YEAR, SECONDS_PER_YEAR, bmi_at, truncated
from akosmd_risk.synth.rng import stream

STEP_YEARS = 1 / 12
BODY_START_AGE = 18.0


@dataclass
class Body:
    """Result of the body simulation.

    `months` are the first instants of the calendar months (Indian time,
    stored in UTC) that overlap the window. The arrays have one row per
    member and one column per month; float32 keeps 100,000 members small.
    """
    members: pd.DataFrame            # one row per member: hidden truth (never a model input)
    months: pd.DatetimeIndex
    glyc_trend: np.ndarray
    glyc_fluct: np.ndarray
    sbp_trend: np.ndarray
    sbp_fluct: np.ndarray
    dbp_offset: np.ndarray           # per member
    fpg_offset: np.ndarray           # per member, mg/dL
    glycaemia_cfg: dict              # body.glycaemia settings (for the shared formulas)
    bp_cfg: dict                     # body.blood_pressure settings

    def glycaemia(self) -> np.ndarray:
        return self.glyc_trend + self.glyc_fluct

    def fpg(self) -> np.ndarray:
        return fpg_from_glycaemia(self.glycaemia(), self.fpg_offset[:, None], self.glycaemia_cfg)

    def sbp(self) -> np.ndarray:
        return self.sbp_trend + self.sbp_fluct

    def dbp(self) -> np.ndarray:
        return dbp_from_sbp(self.sbp(), self.dbp_offset[:, None], self.bp_cfg)

    def month_index(self, when) -> np.ndarray:
        """Column index of the month containing each timestamp (-1 if outside)."""
        idx = self.months.searchsorted(pd.DatetimeIndex(when), side="right") - 1
        return np.where((idx >= 0) & (idx < len(self.months)), idx, -1)


def fpg_from_glycaemia(glyc, offset, g: dict):
    """True fasting glucose (mg/dL) from glycaemia (HbA1c scale) and a personal offset.

    One definition, used by the body (untreated values) and by the care layer
    (treated values). Never below the physiological floor.
    """
    return np.maximum(g["fpg_floor"], g["fpg_anchor"] + g["fpg_slope"] * (glyc - g["fpg_anchor_glycaemia"]) + offset)


def dbp_from_sbp(sbp, offset, bp: dict):
    """Diastolic from systolic plus a personal offset; one definition for body and care.

    Diastolic always stays at least `min_pulse_pressure` below systolic (without
    that, a low treated systolic and a high personal offset could put diastolic
    above systolic, which is impossible) and never below `dbp_floor`.
    """
    raw = np.minimum(bp["dbp_ratio"] * sbp + offset, sbp - bp["min_pulse_pressure"])
    return np.maximum(raw, bp["dbp_floor"])


def epoch_seconds(times) -> np.ndarray:
    """UTC timestamps as float seconds since 1970, independent of pandas' internal time unit."""
    idx = pd.DatetimeIndex(times).tz_convert("UTC").tz_localize(None).as_unit("s")
    return idx.asi8.astype(np.float64)


def _month_periods(first: pd.Timestamp, last: pd.Timestamp) -> pd.PeriodIndex:
    """Calendar months (Indian time) from the month of `first` to the month of `last`."""
    a = first.tz_convert(LOCAL_TZ).tz_localize(None).to_period("M")
    b = last.tz_convert(LOCAL_TZ).tz_localize(None).to_period("M")
    return pd.period_range(a, b, freq="M")


def _month_starts(periods: pd.PeriodIndex) -> pd.DatetimeIndex:
    return periods.to_timestamp().tz_localize(LOCAL_TZ).tz_convert("UTC")


def simulate_body(cfg: dict, members: pd.DataFrame) -> Body:
    g, bp = cfg["body"]["glycaemia"], cfg["body"]["blood_pressure"]
    seed, n = cfg["seed"], len(members)
    start, end = window(cfg)

    def rng(purpose):
        return stream(seed, "body", purpose)

    birth = members["birth_date"]
    first_body_month = birth + pd.to_timedelta(BODY_START_AGE * DAYS_PER_YEAR, unit="D")
    periods = _month_periods(first_body_month.min(), end)
    grid = _month_starts(periods)
    labels = [str(p) for p in periods]                       # "2003-07": names each month's streams
    in_window = (grid >= _month_starts(_month_periods(start, start))[0]) & (grid <= end)
    months = grid[in_window]
    birth_s = epoch_seconds(birth)
    grid_s = epoch_seconds(grid)
    male = (members["sex"] == "M").to_numpy()
    fh_dm = members["fam_hx_diabetes"].to_numpy()
    fh_htn = members["fam_hx_hypertension"].to_numpy()
    join_t = grid.searchsorted(pd.DatetimeIndex(members["joined_at"]), side="right") - 1

    # ---- fixed personal characteristics (one draw per member each)
    start_rng = rng("glyc_start")
    glyc_start = truncated(lambda k: g["start_mean"] + g["start_sd"] * start_rng.standard_normal(k),
                           n, g["start_min"], g["start_max"])
    decline_proneness = np.exp(g["personal_sd"] * rng("glyc_proneness").standard_normal(n))
    decline_speed = g["decline_speed_mean"] * np.exp(g["decline_speed_sd"] * rng("glyc_decline_speed").standard_normal(n))
    fpg_offset = g["fpg_offset_sd"] * rng("fpg_offset").standard_normal(n)
    sbp_level = bp["personal_level_sd"] * rng("sbp_level").standard_normal(n)
    sbp_rise = bp["yearly_rise_mean"] + bp["yearly_rise_sd"] * rng("sbp_rise").standard_normal(n)
    dbp_offset = bp["dbp_offset_mean"] + bp["dbp_offset_sd"] * rng("dbp_offset").standard_normal(n)

    phi_g = np.exp(-STEP_YEARS / g["fluct_years"])
    phi_f = np.exp(-STEP_YEARS / g["short_years"])
    shock_f = g["short_sd"] * np.sqrt(1 - phi_f ** 2)
    phi_b = np.exp(-STEP_YEARS / bp["fluct_years"])
    shock_g = g["fluct_sd"] * np.sqrt(1 - phi_g ** 2)
    shock_b = bp["fluct_sd"] * np.sqrt(1 - phi_b ** 2)
    p_stop = 1 - np.exp(-g["decline_stop_rate"] * STEP_YEARS)

    trend = np.full(n, np.nan)
    fluct_g = np.zeros(n)
    fluct_f = np.zeros(n)            # fast part of the glycaemia fluctuation
    fluct_b = np.zeros(n)
    started = np.zeros(n, dtype=bool)
    decline_start = np.full(n, -1, dtype=np.int64)  # grid index the decline was drawn; it acts from the next month
    decline_stop = np.full(n, -1, dtype=np.int64)   # grid index the decline stopped
    last3 = {k: np.full((3, n), np.nan) for k in ("glyc", "fpg", "sbp", "dbp")}
    dm_onset = np.full(n, -1, dtype=np.int64)       # grid index, -1 = none yet
    htn_onset = np.full(n, -1, dtype=np.int64)
    at_join = {k: np.full(n, np.nan) for k in ("glyc", "fpg", "sbp", "dbp")}

    m = len(months)
    out_gt = np.empty((n, m), dtype=np.float32)
    out_gf = np.empty((n, m), dtype=np.float32)
    out_st = np.empty((n, m), dtype=np.float32)
    out_sf = np.empty((n, m), dtype=np.float32)
    col = 0

    for t, label in enumerate(labels):
        age = (grid_s[t] - birth_s) / SECONDS_PER_YEAR
        active = age >= BODY_START_AGE
        new = active & ~started
        z_g = rng(f"glyc_shock_{label}").standard_normal(n)
        z_f = rng(f"glyc_fast_shock_{label}").standard_normal(n)
        z_b = rng(f"sbp_shock_{label}").standard_normal(n)
        u_start = rng(f"glyc_decline_start_{label}").random(n)
        u_stop = rng(f"glyc_decline_stop_{label}").random(n)

        # New 18-year-olds start at their personal level with a stationary fluctuation.
        trend[new] = glyc_start[new]
        fluct_g[new] = g["fluct_sd"] * z_g[new]
        fluct_f[new] = g["short_sd"] * z_f[new]
        fluct_b[new] = bp["fluct_sd"] * z_b[new]
        started |= new

        bmi = bmi_at(members, age, cfg)
        old = active & ~new
        if old.any():
            # A running decline may stop this month (it then leaves the level where it is).
            running = (decline_start >= 0) & (decline_start < t) & (decline_stop < 0)
            decline_stop = np.where(old & running & (u_stop < p_stop), t, decline_stop)
            # A new decline may start (a yearly hazard turned into a monthly probability).
            hazard = (g["decline_rate"] * decline_proneness
                      * np.exp(g["fam_hx_effect"] * fh_dm
                               + g["bmi_effect_per_5"] * (bmi - 23) / 5
                               + g["male_effect"] * male
                               + g["age_effect_per_decade"] * (age - 30) / 10))
            starts = old & (decline_start < 0) & (u_start < 1 - np.exp(-hazard * STEP_YEARS))
            decline_start = np.where(starts, t, decline_start)
            declining = old & (decline_start >= 0) & (decline_start < t) & (decline_stop < 0)
            rise = g["drift_per_year"] + np.where(declining, decline_speed, 0.0)
            trend = np.where(old, np.minimum(trend + rise * STEP_YEARS, g["cap"]), trend)
            fluct_g = np.where(old, phi_g * fluct_g + shock_g * z_g, fluct_g)
            fluct_f = np.where(old, phi_f * fluct_f + shock_f * z_f, fluct_f)
            fluct_b = np.where(old, phi_b * fluct_b + shock_b * z_b, fluct_b)

        sbp_trend = (bp["start_mean"] + bp["male_effect"] * male + bp["fam_hx_effect"] * fh_htn
                     + bp["bmi_effect"] * (bmi - 23) + sbp_level
                     + sbp_rise * np.maximum(0.0, age - BODY_START_AGE))
        now = {"glyc": trend + fluct_g + fluct_f, "sbp": sbp_trend + fluct_b}
        now["fpg"] = fpg_from_glycaemia(now["glyc"], fpg_offset, g)
        now["dbp"] = dbp_from_sbp(now["sbp"], dbp_offset, bp)

        # Rolling 3-month averages decide onset (members not yet 18 stay NaN).
        avg = {}
        for k in last3:
            last3[k] = np.roll(last3[k], -1, axis=0)
            last3[k][-1] = np.where(active, now[k], np.nan)
            avg[k] = last3[k].mean(axis=0)       # NaN until a member has 3 months of history
        with np.errstate(invalid="ignore"):
            dm_now = (avg["glyc"] >= g["onset_level"]) | (avg["fpg"] >= g["fpg_onset"])
            htn_now = (avg["sbp"] >= bp["onset_sbp"]) | (avg["dbp"] >= bp["onset_dbp"])
        dm_onset = np.where((dm_onset < 0) & dm_now, t, dm_onset)
        htn_onset = np.where((htn_onset < 0) & htn_now, t, htn_onset)

        # The state at joining uses the same 3-month yardstick, including months before the window.
        joining_now = join_t == t
        for k in at_join:
            at_join[k] = np.where(joining_now, avg[k], at_join[k])

        if in_window[t]:
            out_gt[:, col], out_gf[:, col] = trend, fluct_g + fluct_f
            out_st[:, col], out_sf[:, col] = sbp_trend, fluct_b
            col += 1

    def month_start(idx):
        return pd.Series(grid[np.maximum(idx, 0)]).where(idx >= 0)

    has_dm = (dm_onset >= 0) & (dm_onset <= join_t)
    state = np.where(has_dm, "diabetes",
                     np.where(at_join["glyc"] >= g["prediabetes_level"], "prediabetes", "normal"))
    truth = pd.DataFrame({
        "member_idx": members["member_idx"].to_numpy(),
        "dm_onset_at": month_start(dm_onset),
        "htn_onset_at": month_start(htn_onset),
        "glyc_state_at_join": state,
        "glyc_at_join": at_join["glyc"],
        "fpg_at_join": at_join["fpg"],
        "sbp_at_join": at_join["sbp"],
        "dbp_at_join": at_join["dbp"],
        "htn_at_join": (htn_onset >= 0) & (htn_onset <= join_t),
        "decline_start_at": month_start(decline_start),
        "decline_stop_at": month_start(decline_stop),
        "decline_speed": decline_speed,
        "decline_proneness": decline_proneness,
        "sbp_rise": sbp_rise,
    })
    return Body(truth, months, out_gt, out_gf, out_st, out_sf, dbp_offset.astype(np.float32),
                fpg_offset.astype(np.float32), dict(g), dict(bp))
