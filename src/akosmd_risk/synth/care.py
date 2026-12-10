"""Step 2d: the care layer (design section 7a).

What the wellness programme does and sees, month by month for each member:
check-ups with lab tests, kiosk and home blood pressure readings,
teleconsults, diagnoses (with a confirmation step), treatment, medicine taken
on and off, pharmacy orders and leaving.

The body (step 2c) holds each member's UNTREATED values. Treatment lowers them:
what any test sees is untreated value minus the medicine effect actually
working that month. The shared formulas from body.py turn treated glycaemia
into fasting glucose and treated systolic into diastolic.

Output: clean event tables with exact UTC timestamps and unrounded values, plus
care truth tables. Step 2e writes the events out in AkosMD's messy formats;
the truth tables are for checking only and never become model inputs.

Randomness: each member has their own stream ("care", "member_<idx>"), so the
care of one member never depends on any other member.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from akosmd_risk.drugs import classify, drug_dictionary
from akosmd_risk.synth.body import Body, dbp_from_sbp, epoch_seconds, fpg_from_glycaemia
from akosmd_risk.synth.config import window
from akosmd_risk.synth.hashrand import RowRandom
from akosmd_risk.synth.population import DAYS_PER_YEAR
from akosmd_risk.synth.rng import stream

DAY = pd.Timedelta(days=1)
IST_OFFSET_S = 5.5 * 3600          # India is UTC+05:30 all year (no daylight saving)
HOUR = pd.Timedelta(hours=1)
MINUTE = pd.Timedelta(minutes=1)
# Scheduled events that are teleconsults; they are moved to 09:00 to 20:00 Indian time.
PLANNED_CONSULTS = {"dm_followup", "dm_diagnosis", "pcos_consult", "consult_known", "htn_followup",
                    "htn_diagnosis", "intensify"}

# Brands from configs/drug_dictionary.csv
DM_FIRST = ["Glycomet 500", "Glyciphage 500", "Obimet 500", "Glycomet 1000"]
DM_ADD = ["Amaryl 1", "Glimestar 2", "Januvia 100", "Istavel 100", "Glycomet-GP 1"]
HTN_FIRST = ["Telma 40", "Telmikind 40", "Tazloc 40", "Amlong 5", "Losar 50", "Repace 50"]
HTN_ADD = ["Amlokind 5", "Stamlo 5", "Telma-AM 40", "Aquazide 12.5", "Met XL 50", "Cardace 5"]
STATINS = ["Atorva 10", "Storvas 10"]
PREVALENT_DX_DAYS = (365, 5 * 365)   # a diagnosis known at joining was made this many days before joining
RAAS_BLOCKERS = {"arb", "ace_inhibitor"}    # never two together: no second ARB, no ARB with an ACE inhibitor

STRIPS = "Accu-Chek Active Strips 50"
ACUTE = [
    ("URTI", "J06.9", ["Dolo 650", "Allegra 120"]),
    ("Acute gastritis", "K29.1", ["Pan 40"]),
    ("Viral fever", "R50.9", ["Dolo 650"]),
    ("Allergic rhinitis", "J30.4", ["Allegra 120"]),
    ("Low back pain", "M54.5", ["Dolo 650", "Brufen 400"]),
    ("Acute pharyngitis", "J02.9", ["Azithral 500", "Dolo 650"]),
    ("Vitamin D deficiency", "E55.9", ["Shelcal 500"]),
]
# A short oral steroid course after some of these acute consults (F12, step 5e). The steroids have no effect on
# the body (section 8 of the Phase 2 design); they exist so the glucose-raising feature has data to read.
STEROID_CONSULTS = {"Allergic rhinitis", "Low back pain"}
STEROIDS = ["Wysolone 10", "Omnacortil 10", "Dexona 0.5"]
DM_NEW_TEXT = ["T2DM", "Type 2 DM", "DM II - newly detected", "Type 2 diabetes mellitus"]
DM_KNOWN_TEXT = ["k/c/o T2DM on OHA", "Known case of DM II", "T2DM - follow up"]
HTN_NEW_TEXT = ["HTN", "Essential hypertension", "Stage 1 HTN", "Hypertension - newly detected"]
HTN_KNOWN_TEXT = ["k/c/o HTN", "Known hypertensive", "HTN - follow up"]
HTN_KNOWN_TREATED_TEXT = ["k/c/o HTN on meds", "Known hypertensive on meds"]
HOME_DEVICES = ["Omron HEM-7120", "Omron HEM-7156", "Dr Trust A1", "Beurer BM27"]
LAB_UNITS = {"hba1c": "%", "fpg": "mg/dL", "creatinine": "mg/dL", "total_chol": "mg/dL"}
# Clean readings stay inside a physiological range (a tiny clip of the noise's far
# tail). Implausible readings are added on purpose as "mess" in step 2e.
READING_RANGE = {"sbp": (70.0, 260.0), "dbp": (35.0, 170.0), "pulse": (35.0, 200.0)}


@dataclass
class Care:
    labs: pd.DataFrame
    kiosk: pd.DataFrame
    home_bp: pd.DataFrame
    consults: pd.DataFrame
    pharmacy: pd.DataFrame
    truth: pd.DataFrame          # one row per member: diagnoses, treatment, behaviour (hidden)
    lapses: pd.DataFrame         # one row per medicine lapse (hidden)
    treated_bp: pd.DataFrame     # one row per member-month on BP treatment: true treated BP and whether taking (hidden)
    treatment: pd.DataFrame      # one row per member-month on any chronic medicine: effects working that month (hidden)


@lru_cache(maxsize=None)
def bp_add_options(taken: tuple[str, ...]) -> tuple[str, ...]:
    """The add-on BP brands a member on `taken` may be given: none repeats a molecule already taken
    (Telma-AM 40 holds the telmisartan of Telma 40), and none adds a second RAAS blocker: no second ARB
    (losartan then telmisartan) and no ARB with an ACE inhibitor. The order of HTN_ADD is kept, so the
    pick is still one draw from a fixed list."""
    d = drug_dictionary()
    molecules = d.groupby("brand")["molecule"].agg(set).to_dict()
    classes = {b: {classify(a) for a in atcs} for b, atcs in d.groupby("brand")["atc"]}
    have_molecules = set().union(*(molecules[b] for b in taken))
    on_raas = any(classes[b] & RAAS_BLOCKERS for b in taken)
    return tuple(b for b in HTN_ADD
                 if not (molecules[b] & have_molecules) and not (on_raas and classes[b] & RAAS_BLOCKERS))


def treated_sbp(untreated, effect, min_sbp):
    """True systolic after treatment. Treatment never pushes it below min_sbp
    (doctors reduce the dose instead), and never raises it. Shared by the care
    layer and the truth file so they cannot disagree."""
    return np.maximum(np.asarray(untreated) - effect, np.minimum(untreated, min_sbp))


@dataclass
class _Tables:
    """Column lists, appended to while simulating; turned into DataFrames at the end."""
    cols: dict = field(default_factory=dict)

    def add(self, table: str, **row):
        t = self.cols.setdefault(table, {})
        for k, v in row.items():
            t.setdefault(k, []).append(v)

    def extend(self, table: str, **columns):
        """Append many rows at once (each argument is a list or array of equal length)."""
        t = self.cols.setdefault(table, {})
        for k, v in columns.items():
            t.setdefault(k, []).extend(list(v))

    def frame(self, table: str, columns: list[str]) -> pd.DataFrame:
        data = self.cols.get(table, {})
        return pd.DataFrame({c: data.get(c, []) for c in columns})


def simulate_care(cfg: dict, members: pd.DataFrame, body: Body) -> Care:
    out = _Tables()
    _, end = window(cfg)
    month_s = epoch_seconds(body.months)            # month starts as seconds, for fast lookups
    for i in range(len(members)):
        _MemberCare(cfg, members.iloc[i], body, i, end, out, month_s).run()
    utc = lambda c: pd.to_datetime(c, utc=True)   # noqa: E731
    labs = out.frame("labs", ["member_idx", "report_id", "test", "value", "unit", "collected_at", "reported_at",
                              "lab_partner", "reason"])
    kiosk = out.frame("kiosk", ["member_idx", "kiosk_id", "measured_at", "synced_at", "sbp", "dbp", "pulse",
                                "weight_kg", "height_cm"])
    home = out.frame("home", ["member_idx", "device", "reading_at", "uploaded_at", "sbp", "dbp", "pulse"])
    for c in ("reading_at", "uploaded_at"):          # stored as epoch seconds for speed
        home[c] = pd.to_datetime(np.asarray(home[c], dtype=float), unit="s", utc=True).floor("s")
    consults = out.frame("consults", ["member_idx", "consult_id", "consult_at", "note_closed_at", "specialty",
                                      "text", "icd10", "reason"])
    pharmacy = out.frame("pharmacy", ["member_idx", "order_line_id", "ordered_at", "delivered_at", "brand", "qty"])
    steroids = _steroid_orders(cfg, members, consults, end)
    if len(steroids):          # an empty frame would turn the integer columns into floats
        pharmacy = pd.concat([pharmacy, steroids], ignore_index=True)
    truth = out.frame("truth", ["member_idx", "dm_known_at_join", "dm_dx_at", "dm_treat_at", "pcos_metformin",
                                "htn_aware_at_join", "htn_dx_at", "htn_treat_at", "adherence", "epharmacy_share",
                                "cuff_owner", "cuff_reason", "cuff_from", "engagement"])
    lapses = out.frame("lapses", ["member_idx", "lapse_start", "lapse_end"])
    treated_bp = out.frame("treated_bp", ["member_idx", "month", "true_sbp", "true_dbp", "taking"])
    treatment = out.frame("treatment", ["member_idx", "month", "taking", "dm_effect", "bp_effect"])
    for df, cols in ((labs, ["collected_at", "reported_at"]), (kiosk, ["measured_at", "synced_at"]),
                     (consults, ["consult_at", "note_closed_at"]),
                     (pharmacy, ["ordered_at", "delivered_at"]),
                     (truth, ["dm_dx_at", "dm_treat_at", "htn_dx_at", "htn_treat_at", "cuff_from"]),
                     (lapses, ["lapse_start", "lapse_end"]), (treated_bp, ["month"]), (treatment, ["month"])):
        for c in cols:
            df[c] = utc(df[c])
    return Care(labs, kiosk, home, consults, pharmacy, truth, lapses, treated_bp, treatment)


def _steroid_orders(cfg: dict, members: pd.DataFrame, consults: pd.DataFrame, end) -> pd.DataFrame:
    """Steroid course orders after acute allergic rhinitis and back pain consults (F12, added in step 5e).

    Drawn from row hashes keyed on (member, the consult's number among that member's such consults), not from
    the member's care stream, and appended after every other order: the existing rows keep their values and
    their row numbers within each member, so nothing the generator made before is re-rolled. Order IDs are
    OS<member>-<n>, n being the consult's number among that member's such consults (from 1), so a consult with
    no order leaves a gap. The OS prefix keeps them apart from the care stream's O orders."""
    c = consults[(consults["reason"].to_numpy() == "acute") & consults["text"].isin(STEROID_CONSULTS).to_numpy()]
    m = c["member_idx"].to_numpy(dtype=np.int64)
    k = c.groupby("member_idx", sort=False).cumcount().to_numpy()
    R = RowRandom(cfg["seed"], "steroid_orders", m, k)
    consult_at = pd.to_datetime(c["consult_at"], utc=True).reset_index(drop=True)
    ordered = consult_at + pd.to_timedelta(R.between("order_minutes", 10, 300), unit="min")
    lo, hi = cfg["care"]["delivery_hours"]
    delivered = ordered + pd.to_timedelta(R.between("delivery_hours", lo, hi), unit="h")
    left = pd.Series(m).map(members.set_index("member_idx")["left_at"])
    stop = left.where(left.notna() & (left < end), end)
    keep = R.chance("ordered", cfg["care"]["acute_steroid_order"]) & (ordered <= stop).to_numpy()
    return pd.DataFrame({
        "member_idx": m[keep].tolist(),
        "order_line_id": [f"OS{i:07d}-{j + 1:05d}" for i, j in zip(m[keep].tolist(), k[keep].tolist())],
        "ordered_at": ordered[keep].tolist(), "delivered_at": delivered[keep].tolist(),
        "brand": R.choice("brand", STEROIDS)[keep].tolist(), "qty": R.integers("qty", 1, 3)[keep].tolist(),
    })


class _MemberCare:
    """Simulates one member's care. Kept as a small class so each rule is one method."""

    def __init__(self, cfg, member, body: Body, i: int, end, out: _Tables, month_s: np.ndarray):
        self.month_s = month_s
        self.cfg, self.c, self.mc = cfg, cfg["care"], cfg["measurement"]["care"]
        self.g, self.bp = cfg["body"]["glycaemia"], cfg["body"]["blood_pressure"]
        self.m, self.body, self.i, self.out = member, body, i, out
        self.idx = int(member["member_idx"])
        self.rng = stream(cfg["seed"], "care", f"member_{self.idx}")
        self.joined = member["joined_at"]
        self.stop = min(member["left_at"], end) if pd.notna(member["left_at"]) else end
        self.end = end
        self.male = member["sex"] == "M"
        self.n_ids = 0
        self.events: list = []          # heap of (time, order, kind, data)
        self.order = 0
        # treatment state
        self.dm_drugs, self.bp_drugs = 0, 0
        self.bp_brands: list[str] = []
        self.dm_effect, self.bp_effect = 0.0, 0.0
        self.chronic: list[str] = []    # brands ordered monthly while taking
        self.taking, self.lapse_start = True, None
        self.dm_dx = self.htn_dx = None
        self.pending_dm = self.pending_htn = False
        self.htn_flags: list = []
        self.recent_home: list = []
        self.last_home_s = None             # time of the last home reading (epoch seconds)
        # personal behaviour
        a, b = self.c["adherence_beta"]
        self.adherence = float(self.rng.beta(a, b))
        a, b = self.c["epharmacy_share_beta"]
        self.eshare = float(self.rng.beta(a, b))
        self.engagement = float(self.rng.gamma(2.0, self.c["home_readings_per_week"] / 2.0))
        self.cuff_from, self.cuff_reason = None, None
        self.device = HOME_DEVICES[int(self.rng.integers(len(HOME_DEVICES)))]
        self.lab_offsets = {p: (self._u(-1, 1) * self.mc["lab_offset_hba1c"], self._u(-1, 1) * self.mc["lab_offset_glucose"])
                            for p in self.c["lab_partners"]}
        self.creat = float(self.rng.normal(0.95 if self.male else 0.75, 0.14))
        self.chol = float(self.rng.normal(185 + 0.8 * (member["age_at_join"] - 30), 34))
        self.pulse = float(self.rng.normal(77, 7))
        self.dm_known = self.htn_aware = self.pcos = False
        self.full_effect_at_start = False
        self.lapse_p = self._lapse_probabilities()
        self.strip_phase = int(self.rng.integers(3))     # strips every 3 months, each member on their own cycle
        self.pending_intensify = set()

    # ---------------------------------------------------------------- helpers
    def _u(self, lo, hi):
        return float(self.rng.uniform(lo, hi))

    def _p(self, p):
        return bool(self.rng.random() < p)

    def _pick(self, xs):
        return xs[int(self.rng.integers(len(xs)))]

    def _id(self, prefix):
        self.n_ids += 1
        return f"{prefix}{self.idx:07d}-{self.n_ids:05d}"

    def _schedule(self, when, kind, data=None):
        self.order += 1
        heapq.heappush(self.events, (when, self.order, kind, data))

    def _month_of(self, t) -> int:
        return int(np.searchsorted(self.month_s, t.timestamp(), side="right") - 1)

    def _age(self, t) -> float:
        return (t - self.m["birth_date"]).total_seconds() / (DAYS_PER_YEAR * 86400)

    # ---------------------------------------------------------------- true (treated) values
    def true_glyc(self, col):
        return float(self.body.glyc_trend[self.i, col] + self.body.glyc_fluct[self.i, col]) - self.dm_effect

    def true_fpg(self, col):
        return float(fpg_from_glycaemia(self.true_glyc(col), self.body.fpg_offset[self.i], self.g))

    def untreated_sbp(self, col):
        return float(self.body.sbp_trend[self.i, col] + self.body.sbp_fluct[self.i, col])

    def true_bp(self, col):
        untreated = self.untreated_sbp(col)
        # Treatment never pushes systolic below min_treated_sbp (doctors reduce the dose instead).
        sbp = float(treated_sbp(untreated, self.bp_effect, self.c["min_treated_sbp"]))
        return sbp, float(dbp_from_sbp(sbp, self.body.dbp_offset[self.i], self.bp))

    # ---------------------------------------------------------------- the monthly loop
    def run(self):
        months = self.body.months
        first = self._month_of(self.joined)
        last = self._month_of(self.stop)
        self._at_joining()
        self._schedule_checkups()
        for col in range(first, last + 1):
            m_start = months[col]
            m_end = months[col + 1] if col + 1 < len(months) else self.end
            self._update_treatment(col)
            if self.chronic:
                self.out.add("treatment", member_idx=self.idx, month=m_start, taking=self.taking,
                             dm_effect=self.dm_effect, bp_effect=self.bp_effect)
            self._record_treated_bp(col, m_start)
            self._monthly_events(col, m_start, m_end)
            while self.events and self.events[0][0] < m_end:
                when, _, kind, data = heapq.heappop(self.events)
                if kind in PLANNED_CONSULTS:         # planned teleconsults happen in working hours
                    when = self._at_local_hour(when, 9, 20)
                if when > self.stop:
                    continue
                getattr(self, f"_on_{kind}")(when, data)
        if self.lapse_start is not None:
            self.out.add("lapses", member_idx=self.idx, lapse_start=self.lapse_start, lapse_end=None)
        self.out.add("truth", member_idx=self.idx, dm_known_at_join=self.dm_known,
                     dm_dx_at=self._truth_dx(self.dm_dx, "dm"),
                     dm_treat_at=getattr(self, "dm_treat_at", None), pcos_metformin=self.pcos,
                     htn_aware_at_join=self.htn_aware, htn_dx_at=self._truth_dx(self.htn_dx, "htn"),
                     htn_treat_at=getattr(self, "htn_treat_at", None), adherence=self.adherence,
                     epharmacy_share=self.eshare, cuff_owner=self.cuff_from is not None,
                     cuff_reason=self.cuff_reason, cuff_from=self.cuff_from, engagement=self.engagement)

    # ---------------------------------------------------------------- joining
    def _at_joining(self):
        b = self.body.members.iloc[self.i]
        j = self.joined
        if b["glyc_state_at_join"] == "diabetes" and self._p(self.c["known_dm_at_join"]):
            self.dm_known = True
            self.dm_dx = j - DAY * self._u(*PREVALENT_DX_DAYS)
            self._start_dm_drug(j, first=True)
            self.full_effect_at_start = True
            self._schedule(j + DAY * self._u(5, 90), "consult_known", ("dm",))
        if b["htn_at_join"] and self._p(self.c["htn_aware_at_join"]):
            self.htn_aware = True
            self.htn_dx = j - DAY * self._u(*PREVALENT_DX_DAYS)
            treated = self._p(self.c["htn_treated_if_aware"])
            if treated:
                self._start_bp_drug(j, first=True)
                self.full_effect_at_start = True
            self._schedule(j + DAY * self._u(5, 90), "consult_known", ("htn_treated" if treated else "htn",))
            if self._p(self.c["rpm_enrol"]):
                self._give_cuff(j, "remote_monitoring")
        if self.cuff_from is None and self._p(self.c["own_cuff"]):
            self._give_cuff(j, "own_purchase")
        if self._age(j) >= self.c["statin_age"] and self._p(self.c["statin_share"]):
            self._schedule(j + DAY * self._u(30, 720), "start_statin")

    def _truth_dx(self, dx, disease):
        """The diagnosis time written to the truth file. A diagnosis known at joining was drawn 1 to 5
        years before joining, which can fall before the true onset; the truth file then gets the same
        draw mapped into [onset, joining), keeping its share of the range. Only the truth file
        changes: the care rules keep the drawn time, so no event moves."""
        known = self.dm_known if disease == "dm" else self.htn_aware
        onset = self.body.members.iloc[self.i][f"{disease}_onset_at"]
        if dx is None or not known or dx >= onset:
            return dx
        lo, hi = PREVALENT_DX_DAYS
        share = ((self.joined - dx) / DAY - lo) / (hi - lo)
        return onset + (self.joined - onset) * share

    def _give_cuff(self, when, reason):
        if self.cuff_from is None:
            self.cuff_from, self.cuff_reason = when, reason

    def _schedule_checkups(self):
        lo, hi = self.c["checkup_first_days"]
        t = self.joined + DAY * self._u(lo, hi)
        while t <= self.stop:
            if self._p(self.c["checkup_attendance"]):
                self._schedule(self._at_local_hour(t, 7, 11), "checkup")   # fasting, morning
            jit = self.c["checkup_jitter_days"]
            t = t + DAY * (365 + self._u(-jit, jit))

    # ---------------------------------------------------------------- treatment and adherence
    def _start_dm_drug(self, when, first=False):
        self.dm_drugs += 1
        brand = self._pick(DM_FIRST if self.dm_drugs == 1 else DM_ADD)
        self.chronic.append(brand)
        if first or not hasattr(self, "dm_treat_at"):
            self.dm_treat_at = when

    def _start_bp_drug(self, when, first=False):
        self.bp_drugs += 1
        brand = self._pick(HTN_FIRST if self.bp_drugs == 1 else bp_add_options(tuple(self.bp_brands)))
        self.bp_brands.append(brand)
        self.chronic.append(brand)
        if first or not hasattr(self, "htn_treat_at"):
            self.htn_treat_at = when

    def _lapse_probabilities(self):
        """Monthly chances of a lapse starting and ending, so that the long-run share
        of months taking equals the adherence level a: share = p_end / (p_start + p_end).
        Lapses normally end with probability r a month; for very low adherence, where
        r(1 - a)/a would exceed 1, lapses start every month and end more rarely instead."""
        a = min(max(self.adherence, 0.02), 0.98)
        r = self.c["lapse_end_per_month"]
        p_start = r * (1 - a) / a
        if p_start <= 1:
            return p_start, r
        return 1.0, a / (1 - a)

    def _update_treatment(self, col):
        on_treatment = bool(self.chronic)
        if on_treatment:
            # Medicine-taking switches between taking and lapsed (long-run share taking = adherence).
            p_start, p_end = self.lapse_p
            if self.taking and self._p(p_start):
                self.taking, self.lapse_start = False, self.body.months[col]
            elif not self.taking and self._p(p_end):
                self.out.add("lapses", member_idx=self.idx, lapse_start=self.lapse_start, lapse_end=self.body.months[col])
                self.taking, self.lapse_start = True, None
        taking = on_treatment and self.taking
        # Effects build up while taking and fade while lapsed.
        d1, d2 = self.c["dm_drug_effects"]
        if self.dm_dx is None and self.pcos:
            d1 = self.c["pcos_metformin_effect"]        # metformin lowers HbA1c far less without diabetes
        dm_target = (d1 * (self.dm_drugs >= 1) + d2 * (self.dm_drugs >= 2)) if taking else 0.0
        extra = max(0.0, self.untreated_sbp(col) - 150) / 10 * self.c["bp_effect_per_10_above_150"]
        bp_target = (self.c["bp_drug_effect"] + extra) * self.bp_drugs if taking else 0.0
        if self.full_effect_at_start:
            # Members already treated when they join have had their medicine for years.
            self.dm_effect, self.bp_effect = dm_target, bp_target
            self.full_effect_at_start = False
            return
        self.dm_effect += (dm_target - self.dm_effect) / self.c["dm_ramp_months"]
        self.bp_effect += (bp_target - self.bp_effect) / self.c["bp_ramp_months"]

    def _record_treated_bp(self, col, m_start):
        if self.bp_drugs > 0:
            sbp, dbp = self.true_bp(col)
            self.out.add("treated_bp", member_idx=self.idx, month=m_start, true_sbp=sbp, true_dbp=dbp,
                         taking=self.taking)

    # ---------------------------------------------------------------- events that happen each month
    def _bp_noise(self, k):
        """Correlated standard normal errors for k systolic and diastolic readings."""
        r = self.mc["bp_noise_correlation"]
        z_s = self.rng.standard_normal(k)
        z_d = r * z_s + np.sqrt(1 - r * r) * self.rng.standard_normal(k)
        return z_s, z_d

    def _rand_in(self, start, stop):
        return start + (stop - start) * self.rng.random()

    def _monthly_events(self, col, m_start, m_end):
        c = self.c
        m_start = max(m_start, self.joined)      # nothing happens before joining
        span_end = min(m_end, self.stop)         # or after leaving
        if span_end <= m_start:
            return
        month_years = (span_end - m_start).total_seconds() / (DAYS_PER_YEAR * 86400)   # partial months count partly
        for _ in range(self.rng.poisson(c["extra_kiosk_per_year"] * month_years)):
            self._schedule(self._rand_in(m_start, span_end), "kiosk_visit")
        if self.htn_dx is not None and self.htn_dx <= m_start:
            if self._p(1.0 / c["htn_followup_kiosk_months"]):
                self._schedule(self._rand_in(m_start, span_end), "kiosk_visit")
        for _ in range(self.rng.poisson(c["acute_consults_per_year"] * month_years)):
            self._schedule(self._rand_in(m_start, span_end), "acute")
        if self.cuff_from is not None and self.cuff_from <= span_end:
            self._home_month(col, max(m_start, self.cuff_from), span_end)
        if self.chronic and self.taking:
            for brand in self.chronic:
                if self._p(self.eshare):
                    self._order(self._rand_in(m_start, span_end), brand, 1)
        if self.dm_dx is not None and getattr(self, "strips", None) is None:
            self.strips = self._p(c["strips_share"])
        if getattr(self, "strips", False) and (col + self.strip_phase) % 3 == 0 and self._p(self.eshare):
            self._order(self._rand_in(m_start, span_end), STRIPS, 1)
        if self.true_glyc(col) > c["symptom_glycaemia"] and self.dm_dx is None and not self.pending_dm:
            if self._p(c["symptom_consult_per_month"]):
                self.pending_dm = True
                self._schedule(self._rand_in(m_start, span_end), "dm_followup", ("symptoms",))

    # ---------------------------------------------------------------- records
    def _order(self, when, brand, qty):
        if when > self.stop:
            return
        lo, hi = self.c["delivery_hours"]
        self.out.add("pharmacy", member_idx=self.idx, order_line_id=self._id("O"), ordered_at=when,
                     delivered_at=when + HOUR * self._u(lo, hi), brand=brand, qty=qty)

    def _consult(self, when, text, icd, reason, specialty="GP"):
        if when > self.stop:
            return
        if self._p(self.c["note_close_quick"]):
            closed = when + MINUTE * self._u(15, 240)
        else:
            closed = when + DAY * self._u(1, 5)
        self.out.add("consults", member_idx=self.idx, consult_id=self._id("C"), consult_at=when,
                     note_closed_at=closed, specialty=specialty, text=text, icd10=icd, reason=reason)

    def _lab(self, when, test, true_value, partner, reason):
        mc = self.mc
        cv = {"hba1c": mc["hba1c_cv"], "fpg": mc["fpg_cv"]}.get(test, mc["other_lab_cv"])
        off_h, off_g = self.lab_offsets[partner]
        offset = {"hba1c": off_h, "fpg": off_g}.get(test, 0.0)
        value = true_value * (1 + offset) * (1 + cv * self.rng.standard_normal())
        lo, hi = self.c["report_delay_hours"]
        reported = when + HOUR * self._u(lo, hi)
        self.out.add("labs", member_idx=self.idx, report_id=self._id("R"), test=test, value=value,
                     unit=LAB_UNITS[test], collected_at=when, reported_at=reported, lab_partner=partner, reason=reason)
        return value, reported

    def _kiosk(self, when, col):
        mc = self.mc
        if when > self.stop:
            return None, None
        sbp, dbp = self.true_bp(col)
        z_s, z_d = self._bp_noise(1)
        s = float(np.clip(sbp + mc["kiosk_white_coat"] + mc["kiosk_sd"][0] * z_s[0], *READING_RANGE["sbp"]))
        d = float(np.clip(min(dbp + mc["kiosk_white_coat"] * 0.6 + mc["kiosk_sd"][1] * z_d[0], s - 10),
                          *READING_RANGE["dbp"]))
        age = self._age(when)
        join_age = self.m["age_at_join"]
        if age < join_age:
            bmi = self.m["bmi_at_join"] - self.cfg["population"]["bmi_backward_gain_per_year"] * (join_age - age)
        else:
            bmi = self.m["bmi_at_join"] + self.m["bmi_slope"] * (age - join_age)
        bmi = min(max(bmi, self.cfg["population"]["bmi_min"]), self.cfg["population"]["bmi_max"])
        weight = bmi * (self.m["height_cm"] / 100) ** 2 + mc["weight_sd"] * self.rng.standard_normal()
        synced = when + (MINUTE * self._u(0, 5) if self._p(0.9) else HOUR * self._u(2, 72))
        self.out.add("kiosk", member_idx=self.idx, kiosk_id=f"KSK-{int(self.rng.integers(1, 61)):03d}",
                     measured_at=when, synced_at=synced, sbp=s, dbp=d,
                     pulse=float(np.clip(self.pulse + 5 * self.rng.standard_normal(), *READING_RANGE["pulse"])),
                     weight_kg=weight,
                     height_cm=self.m["height_cm"] + mc["height_sd"] * self.rng.standard_normal())
        return s, d

    def _home_month(self, col, start, stop):
        """All home cuff readings in one month, generated together (they are the bulk of the data)."""
        mc, c = self.mc, self.c
        rate = self.engagement * (1.0 if self.taking or not self.chronic else c["lapse_engagement"])
        a, b = start.timestamp(), stop.timestamp()
        k = int(self.rng.poisson(rate * max(b - a, 0.0) / (7 * 86400)))
        if k == 0:
            return
        raw = np.sort(self.rng.uniform(a, b, k))
        evening = self.rng.random(k) < 0.5
        hour = np.where(evening, self.rng.uniform(17, 22, k), self.rng.uniform(6, 10, k))
        local_day = np.floor((raw + IST_OFFSET_S) / 86400) * 86400
        when = np.floor(local_day + hour * 3600 - IST_OFFSET_S)  # morning or evening, Indian time, whole seconds
        order = np.argsort(when, kind="stable")
        when, evening = when[order], evening[order]
        for j in range(1, k):                                     # a device never records two readings
            if when[j] < when[j - 1] + 60:                        # within the same minute
                when[j] = when[j - 1] + 60
        if self.last_home_s is not None and k and when[0] < self.last_home_s + 60:
            when = when + (self.last_home_s + 60 - when[0])
        keep = (when >= a) & (when <= min(b, self.stop.timestamp()))
        if not keep.any():
            return
        when, evening = when[keep], evening[keep]
        k = len(when)
        self.last_home_s = float(when[-1])
        sbp, dbp = self.true_bp(col)
        off = np.where(evening, mc["home_offset"][1], mc["home_offset"][0])
        z_s, z_d = self._bp_noise(k)
        s_val = np.clip(sbp - off + mc["home_sd"][0] * z_s, *READING_RANGE["sbp"])
        d_val = np.clip(np.minimum(dbp - off * 0.6 + mc["home_sd"][1] * z_d, s_val - 10), *READING_RANGE["dbp"])
        quick = self.rng.random(k) < 0.8
        delay = np.where(quick, self.rng.uniform(60, 1800, k), self.rng.uniform(86400, 5 * 86400, k))
        self.out.extend("home", member_idx=[self.idx] * k, device=[self.device] * k, reading_at=when,
                        uploaded_at=when + delay, sbp=s_val, dbp=d_val,
                        pulse=np.clip(self.pulse - 3 + 5 * self.rng.standard_normal(k), *READING_RANGE["pulse"]))
        if self.htn_dx is None:
            for s_i, d_i, t_i in zip(s_val, d_val, when):
                self.recent_home = (self.recent_home + [(s_i, d_i)])[-4:]
                if len(self.recent_home) == 4:
                    ms = sum(x[0] for x in self.recent_home) / 4
                    md = sum(x[1] for x in self.recent_home) / 4
                    if ms >= 135 or md >= 85:
                        self._htn_trigger(pd.Timestamp(t_i, unit="s", tz="UTC"))
                        self.recent_home = []
                        break

    def _at_local_hour(self, when, lo, hi):
        """Move an event to a random hour between lo and hi (Indian time) on the same day,
        never earlier than joining."""
        local = when.tz_convert("Asia/Kolkata")
        moved = (local.normalize() + HOUR * self._u(lo, hi)).tz_convert("UTC")
        if moved < self.joined:                       # never before joining, and never on the same instant
            moved = self.joined + MINUTE * self._u(1, 120)
        return moved

    # ---------------------------------------------------------------- event handlers
    def _on_checkup(self, when, _):
        col = self._month_of(when)
        partner = self._pick(self.c["lab_partners"])
        panel = self.c["panel"]
        h = f = None
        if self._p(panel["hba1c"]):
            h, rep_h = self._lab(when, "hba1c", self.true_glyc(col), partner, "checkup")
        if self._p(panel["fpg"]):
            f, rep_f = self._lab(when, "fpg", self.true_fpg(col), partner, "checkup")
        if self._p(panel["creatinine"]):
            self._lab(when, "creatinine", self.creat, partner, "checkup")
        if self._p(panel["total_chol"]):
            self._lab(when, "total_chol", self.chol, partner, "checkup")
        s, d = self._kiosk(when + MINUTE * self._u(20, 90), col)
        if s is not None:
            self._bp_seen(when, s, d)
        reported = when + HOUR * 96
        diabetic = (h is not None and h >= self.g["onset_level"]) or (f is not None and f >= self.g["fpg_onset"])
        pre = h is not None and self.g["prediabetes_level"] <= h < self.g["onset_level"] and not diabetic
        if self.dm_dx is None and diabetic and not self.pending_dm:
            if self._p(self.c["abnormal_followup"]):
                self.pending_dm = True
                lo, hi = self.c["followup_days"]
                self._schedule(reported + DAY * self._u(lo, hi), "dm_followup", ("checkup",))
        elif self.dm_dx is None and pre:
            if self._p(self.c["prediabetes_repeat"]):
                lo, hi = self.c["prediabetes_repeat_days"]
                self._schedule(reported + DAY * self._u(lo, hi), "repeat_test", ("prediabetes",))
            if (not self.male and not self.pcos and self._age(when) <= self.c["pcos_max_age"]
                    and self._p(self.c["pcos_metformin"])):
                self._schedule(reported + DAY * self._u(5, 30), "pcos_consult")
        if (self.dm_dx is not None and self.dm_drugs == 1 and h is not None and h >= self.c["intensify_dm_hba1c"]
                and "dm" not in self.pending_intensify and self._p(self.c["intensify_dm"])):
            self.pending_intensify.add("dm")
            self._schedule(reported + DAY * self._u(3, 20), "intensify", ("dm",))

    def _on_dm_followup(self, when, data):
        self._consult(when, "Raised sugars - repeat test advised", "R73.9", "dm_followup")
        lo, hi = self.c["repeat_test_days"]
        self._schedule(when + DAY * self._u(lo, hi), "repeat_test", ("confirm",))

    def _on_repeat_test(self, when, data):
        when = self._at_local_hour(when, 7, 11)          # fasting sample, morning (like check-ups)
        if when > self.stop:
            return
        col = self._month_of(when)
        partner = self._pick(self.c["lab_partners"])
        h, rep = self._lab(when, "hba1c", self.true_glyc(col), partner, f"repeat_{data[0]}")
        f, _ = self._lab(when, "fpg", self.true_fpg(col), partner, f"repeat_{data[0]}")
        diabetic = h >= self.g["onset_level"] or f >= self.g["fpg_onset"]
        if data[0] == "confirm":
            if diabetic:
                self._schedule(rep + DAY * self._u(1, 7), "dm_diagnosis")
            else:
                self._consult(self._at_local_hour(rep + DAY * self._u(1, 7), 9, 20), "Sugars borderline - repeat at next check-up",
                              "R73.9", "dm_not_confirmed")
                self.pending_dm = False
        elif diabetic and self.dm_dx is None and not self.pending_dm:
            self.pending_dm = True
            self._schedule(rep + DAY * self._u(1, 7), "dm_followup", ("repeat",))

    def _on_dm_diagnosis(self, when, _):
        if self.dm_dx is None:
            self.dm_dx = when
            self._consult(when, self._pick(DM_NEW_TEXT), "E11.9", "dm_diagnosis",
                          "Diabetologist" if self._p(0.3) else "GP")
            if self.dm_drugs == 0 and self._p(self.c["start_metformin"]):
                self._start_dm_drug(when)
            elif self.pcos and not hasattr(self, "dm_treat_at"):
                self.dm_treat_at = when     # her PCOS metformin becomes diabetes treatment at diagnosis
        self.pending_dm = False

    def _on_pcos_consult(self, when, _):
        if self.pcos or self.dm_drugs > 0 or self.dm_dx is not None:
            return
        self.pcos = True
        self._consult(when, "PCOS / prediabetes - metformin advised", "E28.2", "pcos_metformin", "Gynaecologist")
        self.dm_drugs = 1
        self.chronic.append(self._pick(DM_FIRST))

    def _on_intensify(self, when, data):
        kind = data[0]
        self.pending_intensify.discard(kind)
        if kind == "dm" and self.dm_drugs == 1:
            self._consult(when, "Sugars uncontrolled - second drug added", "E11.65", "dm_intensify")
            self._start_dm_drug(when)
        elif kind == "bp" and self.bp_drugs == 1:
            self._consult(when, "BP uncontrolled - second drug added", "I10", "htn_intensify")
            self._start_bp_drug(when)
        elif kind == "bp_start" and self.bp_drugs == 0:
            self._consult(when, "BP still raised - treatment started", "I10", "htn_treatment_start")
            self._start_bp_drug(when)

    def _on_consult_known(self, when, data):
        kind = data[0]
        if kind == "dm":
            self._consult(when, self._pick(DM_KNOWN_TEXT), "E11.9", "dm_known")
        elif kind == "htn_treated":
            self._consult(when, self._pick(HTN_KNOWN_TREATED_TEXT), "I10", "htn_known")
        else:
            self._consult(when, self._pick(HTN_KNOWN_TEXT), "I10", "htn_known")

    def _on_kiosk_visit(self, when, _):
        when = self._at_local_hour(when, 9, 19)
        if when > self.stop:
            return
        s, d = self._kiosk(when, self._month_of(when))
        if s is not None:
            self._bp_seen(when, s, d)

    def _bp_seen(self, when, s, d):
        if self.htn_dx is None:
            if s >= 140 or d >= 90:
                self.htn_flags = [t for t in self.htn_flags if (when - t) <= DAY * self.c["htn_flag_days"]]
                self.htn_flags.append(when)
                old_enough = [t for t in self.htn_flags if (when - t) >= 7 * DAY]
                if s >= 160 or old_enough:
                    self._htn_trigger(when)
                    self.htn_flags = []
        elif (self.bp_drugs == 1 and s >= self.c["intensify_bp_sbp"] and "bp" not in self.pending_intensify
              and self._p(self.c["intensify_bp"])):
            self.pending_intensify.add("bp")
            self._schedule(when + DAY * self._u(3, 20), "intensify", ("bp",))
        elif (self.bp_drugs == 0 and (s >= 140 or d >= 90) and "bp_start" not in self.pending_intensify
              and self._p(self.c["bp_reoffer"])):
            # Diagnosed but untreated: a raised reading leads to treatment being offered again.
            self.pending_intensify.add("bp_start")
            self._schedule(when + DAY * self._u(3, 20), "intensify", ("bp_start",))

    def _htn_trigger(self, when):
        """Raised readings lead (sometimes) to a teleconsult that asks for confirmation."""
        if self.pending_htn or self.htn_dx is not None:
            return
        if self._p(self.c["htn_dx_after_flags"]):
            self.pending_htn = True
            lo, hi = self.c["htn_dx_days"]
            self._schedule(when + DAY * self._u(lo, hi), "htn_followup")

    def _on_htn_followup(self, when, _):
        self._consult(when, "BP raised - repeat readings advised", "R03.0", "htn_followup")
        lo, hi = self.c["htn_confirm_days"]
        self._schedule(when + DAY * self._u(lo, hi), "htn_confirm")

    def _on_htn_confirm(self, when, _):
        """Confirmation visit: two kiosk readings; diagnose only if their average is raised."""
        when = self._at_local_hour(when, 9, 19)
        col = self._month_of(when)
        first = self._kiosk(when, col)
        second = self._kiosk(when + MINUTE * self._u(2, 10), col)
        if first[0] is None or second[0] is None:
            self.pending_htn = False
            return
        s = (first[0] + second[0]) / 2
        d = (first[1] + second[1]) / 2
        if s >= self.bp["onset_sbp"] or d >= self.bp["onset_dbp"]:
            self._schedule(when + DAY * self._u(1, 7), "htn_diagnosis")
        else:
            self._consult(self._at_local_hour(when + DAY * self._u(1, 7), 9, 20), "BP borderline - lifestyle advice, recheck later",
                          "R03.0", "htn_not_confirmed")
            self.pending_htn = False

    def _on_htn_diagnosis(self, when, _):
        self.pending_htn = False
        if self.htn_dx is not None:
            return
        self.htn_dx = when
        self._consult(when, self._pick(HTN_NEW_TEXT), "I10", "htn_diagnosis",
                      "Cardiologist" if self._p(0.2) else "GP")
        if self._p(self.c["start_bp_drug"]):
            self._start_bp_drug(when)
        if self._p(self.c["rpm_enrol"]):
            self._give_cuff(when + DAY * self._u(3, 30), "remote_monitoring")

    def _on_acute(self, when, _):
        text, icd, brands = ACUTE[int(self.rng.integers(len(ACUTE)))]
        when = self._at_local_hour(when, 8, 22)
        if when > self.stop:
            return
        self._consult(when, text, icd, "acute")
        if self._p(self.c["acute_otc_order"]):
            for b in brands:
                self._order(when + MINUTE * self._u(10, 300), b, int(self.rng.integers(1, 3)))

    def _on_start_statin(self, when, _):
        self.chronic.append(self._pick(STATINS))
