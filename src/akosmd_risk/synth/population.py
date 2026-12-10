"""Step 2b: who the members are (design section 4).

Produces one row per member with their fixed characteristics and their
membership dates. This is part of the hidden truth: the export layer (step
2e) later writes it out in AkosMD's messy members.csv format.

Each attribute is drawn from its own named random stream (see rng.py), with
whole-array numpy operations, so 100,000 members take well under a second.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from akosmd_risk.synth.config import window
from akosmd_risk.synth.rng import stream

DAYS_PER_YEAR = 365.25
SECONDS_PER_YEAR = DAYS_PER_YEAR * 86400

COLUMNS = [
    "member_idx", "member_id", "sex", "birth_date", "age_at_join", "joined_at", "left_at",
    "corporate_client", "sector", "city", "height_cm", "bmi_at_join", "bmi_slope",
    "fam_hx_diabetes", "fam_hx_hypertension",
]


CANDIDATES = 8   # draws per member for truncated(); all 8 out of range has probability far below 1e-15 here


def truncated(draw: Callable[[int], np.ndarray], n: int, low: float, high: float) -> np.ndarray:
    """Draw n values from a distribution restricted to [low, high].

    Each member gets a fixed block of CANDIDATES draws and keeps the first one
    inside the range. This is truncation: the shape inside the range is kept.
    Clipping instead would pile every out-of-range value up exactly on the
    boundary, an artificial spike.

    Fixed blocks (instead of redrawing the failures at the end of the stream)
    mean a member's value never depends on how many other members there are.
    """
    values = draw(n * CANDIDATES).reshape(n, CANDIDATES)
    inside = (values >= low) & (values <= high)
    if not inside.any(axis=1).all():
        raise ValueError(f"no value inside [{low}, {high}] after {CANDIDATES} draws; is the range sensible?")
    return values[np.arange(n), inside.argmax(axis=1)]


def make_population(cfg: dict) -> pd.DataFrame:
    pop = cfg["population"]
    n = cfg["n_members"]
    seed = cfg["seed"]
    start, end = window(cfg)

    def rng(purpose: str) -> np.random.Generator:
        return stream(seed, "population", purpose)

    women = rng("sex").random(n) < pop["share_women"]
    sex = np.where(women, "F", "M")

    # Age at joining: right-skewed, most employees in their late 20s and 30s.
    # Ages above age_max are redrawn (truncated), not capped.
    age_rng = rng("age")
    age = truncated(lambda k: pop["age_min"] + age_rng.gamma(pop["age_gamma_shape"], pop["age_gamma_scale"], k),
                    n, pop["age_min"], pop["age_max"])

    # Joining: most at the programme start, the rest spread over the following months.
    # One stream per draw: a second draw from the same stream would start
    # after the first n values, so it would shift whenever n changes.
    early = rng("joining_group").random(n) < pop["join_early_share"]
    join_days = np.where(early,
                         rng("joining_early_day").uniform(0, pop["join_early_days"], n),
                         rng("joining_late_day").uniform(pop["join_early_days"], pop["join_late_days"], n))
    joined_at = (start + pd.to_timedelta(join_days, unit="D")).floor("min")
    birth_date = (joined_at - pd.to_timedelta(age * DAYS_PER_YEAR, unit="D")).floor("D")
    # Age is recomputed from the stored dates so the two can never disagree.
    age_at_join = (joined_at - birth_date).total_seconds().to_numpy() / SECONDS_PER_YEAR

    # Leaving: a constant yearly rate gives an exponential waiting time. Health
    # plays no part in version 1, so it is drawn here with the other fixed
    # facts; a later version with health-related leaving would move it to the
    # care layer. Leaving after the window means still enrolled.
    rate = pop["leave_rate_per_year"]
    stay_years = rng("leaving").exponential(1 / rate, n) if rate > 0 else np.full(n, np.inf)
    stay_days = np.minimum(stay_years * DAYS_PER_YEAR, 1e6)    # cap keeps the timedelta finite
    left_at = pd.Series(joined_at + pd.to_timedelta(stay_days, unit="D")).dt.floor("min")
    left_at = left_at.where(left_at <= end)

    # Draw a standard normal for everyone, then scale by sex, so a member's
    # height never depends on how many men or women came before them.
    z = rng("height").standard_normal(n)
    (m_mean, m_sd), (f_mean, f_sd) = pop["height_cm"]["M"], pop["height_cm"]["F"]
    height = np.where(sex == "M", m_mean + m_sd * z, f_mean + f_sd * z)

    bmi_rng = rng("bmi")
    bmi = truncated(lambda k: bmi_rng.normal(pop["bmi_mean"], pop["bmi_sd"], k), n, pop["bmi_min"], pop["bmi_max"])
    bmi_slope = rng("bmi_slope").normal(pop["bmi_slope_mean"], pop["bmi_slope_sd"], n)

    clients = cfg["corporate_clients"]
    client_idx = rng("client").choice(len(clients), size=n, p=[c["weight"] for c in clients])
    cities = list(cfg["cities"])
    city = rng("city").choice(cities, size=n, p=list(cfg["cities"].values()))

    df = pd.DataFrame({
        "member_idx": np.arange(n, dtype=np.int64),
        "member_id": [f"AKM{i:07d}" for i in range(1, n + 1)],
        "sex": sex,
        "birth_date": birth_date,
        "age_at_join": age_at_join,
        "joined_at": joined_at,
        "left_at": left_at,
        "corporate_client": [clients[i]["code"] for i in client_idx],
        "sector": [clients[i]["sector"] for i in client_idx],
        "city": city,
        "height_cm": height.round(1),
        "bmi_at_join": bmi.round(2),
        "bmi_slope": bmi_slope,
        "fam_hx_diabetes": rng("fam_hx_diabetes").random(n) < pop["fam_hx_diabetes"],
        "fam_hx_hypertension": rng("fam_hx_hypertension").random(n) < pop["fam_hx_hypertension"],
    })
    return df[COLUMNS]


def bmi_at(members: pd.DataFrame, age: np.ndarray, cfg: dict) -> np.ndarray:
    """Each member's BMI at the given age (years), one value per member.

    - After joining: the member's own yearly change (`bmi_slope`), as drawn.
    - Before joining (needed because the body layer starts at age 20): a
      gentle average rise of `bmi_backward_gain_per_year`, the same for
      everyone. Projecting the personal slope backwards would be wrong: a
      member losing weight now would appear to have weighed far more at 20,
      and the spread over up to 40 years would give impossible values.
    - Always kept within the configured BMI range.
    """
    pop = cfg["population"]
    age = np.asarray(age, dtype=float)
    join_age = members["age_at_join"].to_numpy()
    bmi0 = members["bmi_at_join"].to_numpy()
    before = bmi0 - pop["bmi_backward_gain_per_year"] * (join_age - age)
    after = bmi0 + members["bmi_slope"].to_numpy() * (age - join_age)
    return np.clip(np.where(age < join_age, before, after), pop["bmi_min"], pop["bmi_max"])
