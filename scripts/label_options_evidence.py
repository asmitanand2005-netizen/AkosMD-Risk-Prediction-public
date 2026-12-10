"""Evidence for the step 4a label decisions (docs/design/phase4_labels.md, section 11.3).

EVIDENCE PROTOTYPE, NOT THE STEP 4b IMPLEMENTATION. This script is a measuring tool for the
design: it applies each decision's options to the canonical tables of synthetic exports and
prints what each option costs (counts, label rates, PPV, sensitivity and so on), so that the
user can sign off the rules with the consequences visible. Step 4b rebuilds the chosen rules,
with tests, in src/; nothing here is imported by the project.

Data it reads:
- the canonical tables (the label rules use only these, as of each index time, through
  available_time, exactly as section 2 of the design says);
- the raw export, the adapter's row log and the hidden truth (data/raw/_truth/), only to
  MEASURE the labels (PPV, sensitivity, truth groups, adapter counts). They never decide who is
  in a cohort or what a label is.

Runs: the export given by --raw and --canonical (the project's standard seed 42 unless --seed
says otherwise), plus seeds 777 and 901 (the seeds the reviewers used) and the fresh seed 1213,
each 20,000 members. Missing runs are generated in --work exactly as scripts/make_synthetic.py
(with --seed) and scripts/run_adapter.py do. The care layer is simulated again in-process once
per seed (cached in --work) to know why each lab test was taken (check-up or repeat); the
script checks that the regenerated members match the export's truth file, which proves the seed.

Output: the full evidence (every key, with per-seed and pooled tables) is saved to
docs/study/label_options_4a.md, and the text between <!-- BEGIN GENERATED: evidence --> and
<!-- END GENERATED: evidence --> in the design is replaced by a short summary: for each decision of
section 11.1 that names evidence keys, one small table of pooled figures for the recommended option
and the others, copied cell for cell from the full tables (TABLE_LOG), with a pointer to the keys.
Every number in both is computed here. The runtime is printed at the end (not written to the files,
so that a rerun gives identical files).

Usage:
  python scripts/label_options_evidence.py --raw data/raw --canonical data/canonical
      [--seed 42] [--extra-seeds 777 901 1213] [--work DIR] [--design docs/design/phase4_labels.md]
      [--study docs/study/label_options_4a.md]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.adapters.akosmd_v0 import reference                    # noqa: E402
from akosmd_risk.adapters.base import epoch_ms_to_utc, local_to_utc, read_raw   # noqa: E402
from akosmd_risk.drugs import classify                                   # noqa: E402
from akosmd_risk.schema import TABLES, validate                          # noqa: E402

# ------------------------------------------------------------------ settings of this prototype

N_MEMBERS = 20_000
MAIN_SEED = 42
REVIEWER_SEEDS = (777, 901)
FRESH_SEED = 1213          # fresh: not on DECISIONS.md's used-seed list before this script (added there)
HASH_KEY = "akosmd_cohort_4a"   # stands in for the cohort seed step 4b puts in configs/ (pandas needs 16 characters)
BEGIN, END = "<!-- BEGIN GENERATED: evidence -->", "<!-- END GENERATED: evidence -->"

IST = "Asia/Kolkata"
IST_OFFSET = 19_800        # seconds: India is UTC+05:30 all year
DAY = 86_400
NEVER = np.int64(2**62)    # "no such time" (an empty date, never left, no onset)
EPOCH = pd.Timestamp("2000-01-01", tz="UTC")
# The extract date (end of the data window) and the data start date, design section 2.
EXTRACT = np.int64((pd.Timestamp("2026-09-30 23:59:59", tz=IST) - EPOCH).total_seconds())
DATA_START = np.int64((pd.Timestamp("2022-01-01 00:00:00", tz=IST) - EPOCH).total_seconds())
HBA, FPG = "4548-4", "1558-6"
GLUCOSE_LOINC = (HBA, FPG)
HBA_DM, FPG_DM = 6.5, 126.0           # the phenotype thresholds (design 3.3)
HBA_PRE, FPG_PRE = 5.7, 100.0         # prediabetic range (design section 6)
EXT_KIOSK_GAP_DAYS = 90               # evidence only: lookback and maximum pair gap of the D11 hypertension alternative
C_LAG_DAYS = 90                       # group C "near": true onset at most 90 days after T + H (3-month average lag)
AGE_BANDS = [(21, 30, "21 to 29"), (30, 40, "30 to 39"), (40, 50, "40 to 49"), (50, 200, "50 and over")]

# Drug lists of design 2.1, by ATC prefix.
RULE4_PREFIXES = ("A10BB", "A10BH", "A10BG", "A10BF", "A10A", "A10BX02", "A10BX03")
BP_TREAT_PREFIXES = ("C02", "C03", "C07", "C08", "C09")
BP_CORE_PREFIXES = ("C09A", "C09C", "C08C", "C03AA", "C03BA")
BP_MULTI_PREFIXES = ("C07", "C08D", "C03CA", "C03DA", "C02CA", "C02A", "C09DX04")

# The two rule sets used throughout (design section 11.1). RECOMMENDED: every decision's
# recommended option. DRAFT: the first draft of step 4a (commit 19d1c32).
DM_REC = dict(dating="first", H=395, L=455, g1=90, between=True, g4=90, r4="d6", lists="2.1", d4a=True,
              d5=True, d13="a", d14="a", d20="a", cutoff=True, per_index=False, r3="either")
DM_DRAFT = dict(dating="first", H=425, L=365, g1=None, between=False, g4=None, r4="draft", lists="draft",
                d4a=False, d5=True, d13="e", d14="b", d20="b", cutoff=False, per_index=True, r3="either")
HTN_REC = dict(construct="B", sessions=True, manual=False, lists="2.1", d4c=False, d20="a")
HTN_DRAFT = dict(construct="draft", sessions=True, manual=False, lists="draft", d4c=False, d20="b")


# ------------------------------------------------------------------ text patterns (design 2.1 prototype)
# Step 4b writes these as a reviewed pattern file; here they only show which synthetic texts
# each group would catch, and pass or fail the test texts listed in 2.1.

DM_WORD = r"(\bt2\s?dm\b|\bdm\s*(ii|2|type\s*2)\b|\btype\s*(2|ii)\s*(dm|diabet\w*)|\bdiabet\w*|\bdm\b)"
SUGAR_UNCONTROLLED = r"(\b(uncontrolled|poorly controlled) sugars?\b|\bsugars? (uncontrolled|poorly controlled)\b)"
HTN_WORD = r"(\bhtn\b|\bhypertensi\w*|\bbp uncontrolled\b|\bbp still raised\b|\bhigh blood pressure\b)"
TEXT_GROUPS = {   # named groups
    "dm_known": [r"(\bk/c/o\b|\bkco\b|\bknown\b)[^.;]*" + DM_WORD, r"\bon (oha|insulin)\b",
                 DM_WORD + r"[^.;]*\bfollow[- ]?up\b", r"\bknown diabetic\b"],
    "dm_mention": [DM_WORD, SUGAR_UNCONTROLLED],
    "dm_type1": [r"\btype\s*(1|i)\s*(dm|diabet\w*)", r"\bt1dm\b", r"\biddm\b", r"\bjuvenile diabet\w*"],
    "dm_gestational": [r"\bgestational\b", r"\bgdm\b"],
    "dm_steroid": [r"\bsteroid[- ]induced\b"],
    "pregnancy": [r"\bpregnan\w*", r"\bpih\b", r"\bantenatal\b"],
    "htn_known": [HTN_WORD],
}
BLOCKS = {        # blocking groups
    "family": r"(\bf/h\w*|\bfhx?\b|\bfamily\b|\bmother\b|\bfather\b|\bparents?\b|\bbrother\b|\bsister\b)",
    "negation_dm": r"\b(no|not|non|nil|denies|without)\b[^.;]{0,15}?" + DM_WORD,
    "negation_htn": r"\b(no|not|non|nil|denies|without)\b[^.;]{0,15}?" + HTN_WORD,
    "doubt": r"(\?|\br/o\b|\brule[sd]?\s*out\b|\bruled out\b|\bsuspect\w*|\bquery\b|\bprobable\b|\bpossible\b)",
    "lookalike_dm": r"(\bpre-?diabet\w*|\binsipidus\b|\bgestational\b|\bgdm\b|\btype\s*(1|i)\s*(dm|diabet)|\bt1dm\b"
                    r"|\bsteroid[- ]induced\b)",
    "lookalike_htn": r"(\bpulmonary\b|\bocular\b|\bintracranial\b|\bportal\b|\bwhite coat\b|\bpre-?hypertensi\w*"
                     r"|\bpregnan\w*|\bpih\b|\bgestational\b"
                     r"|\bsecondary\b|\brenovascular\b|\brenal hypertensi\w*)",   # I15 wording (D4b)
}
GROUP_BLOCKS = {
    "dm_known": ("family", "negation_dm", "doubt", "lookalike_dm"),
    "dm_mention": ("family", "negation_dm", "doubt", "lookalike_dm"),
    "dm_type1": ("family", "negation_dm", "doubt"),
    "dm_gestational": ("family", "negation_dm", "doubt"),
    "dm_steroid": ("family", "negation_dm", "doubt"),
    "pregnancy": ("negation_dm",),
    "htn_known": ("family", "negation_htn", "doubt", "lookalike_htn"),
}
MUST = {   # design 2.1 test texts: (text, group set, should match)
    "diabetes": (("dm_known", "dm_mention"),
                 ["Known case of DM II, no complications", "Raised sugars in k/c/o T2DM", "k/c/o T2DM on OHA",
                  "T2DM - follow up"],
                 ["Father - T2DM", "F/h/o T2DM", "T2DM ruled out", "Rule out T2DM", "Suspected T2DM",
                  "Not a k/c/o DM/HTN", "Weight uncontrolled, no DM", "Prediabetes", "Diabetes insipidus"]),
    "hypertension": (("htn_known",),
                     ["HTN not controlled", "k/c/o HTN, not on regular meds", "Known hypertensive on meds"],
                     ["No HTN", "?HTN", "Family history of hypertension", "Pulmonary hypertension",
                      "White coat hypertension", "Pre-hypertension", "Pregnancy induced hypertension", "PIH",
                      "Secondary hypertension", "Renovascular hypertension"]),
}


def text_groups(text: str) -> tuple[set, set]:
    """(groups matched and not blocked, groups matched but blocked) for one diagnosis text."""
    low = text.lower()
    matched, blocked = set(), set()
    for group, patterns in TEXT_GROUPS.items():
        if any(re.search(p, low) for p in patterns):
            if any(re.search(BLOCKS[b], low) for b in GROUP_BLOCKS[group]):
                blocked.add(group)
            else:
                matched.add(group)
    return matched, blocked


# ------------------------------------------------------------------ small helpers

def secs(values, exact: bool = True) -> np.ndarray:
    """Times as whole seconds since 2000-01-01 UTC (int64); missing times become NEVER. Canonical
    times are whole seconds (checked); truth times are floored to the second (exact=False)."""
    s = pd.Series(values)
    if not isinstance(s.dtype, pd.DatetimeTZDtype):
        s = pd.to_datetime(s, utc=True, format="mixed")
    us = s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[us]").astype("int64")
    missing = us == np.iinfo(np.int64).min
    rel = us - EPOCH.value // 1000
    if exact and (rel[~missing] % 1_000_000).any():
        raise ValueError("canonical times are expected in whole seconds")
    return np.where(missing, NEVER, rel // 1_000_000).astype(np.int64)


def ts(sec) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(seconds=int(sec))


def ist_day(sec):
    return (np.asarray(sec) + IST_OFFSET) // DAY


def _ist_dt(sec):
    sec = np.asarray(sec, dtype=np.int64)
    safe = np.where(sec >= NEVER, 0, sec)
    return np.datetime64("2000-01-01T00:00:00", "s") + (safe + IST_OFFSET).astype("timedelta64[s]")


def ist_month(sec):
    """Indian calendar month index, 0 = January 2022."""
    return _ist_dt(sec).astype("datetime64[M]").astype(np.int64) - np.datetime64("2022-01", "M").astype(np.int64)


def ist_year(sec):
    return _ist_dt(sec).astype("datetime64[Y]").astype(np.int64) + 1970


def ist_half(sec):
    """Indian calendar half-year as 2024.0 (January to June) or 2024.5 (July to December)."""
    m = ist_month(sec) % 12
    return ist_year(sec) + np.where(m >= 6, 0.5, 0.0)


def ist_date_text(sec) -> str:
    return str(_ist_dt([sec])[0].astype("datetime64[D]"))


K = np.int64(2**32)


def comp(g, t):
    """One sortable int64 key per (group, time); times must be 0 <= t < 2**32 seconds since 2000."""
    return np.asarray(g, dtype=np.int64) * K + np.asarray(t, dtype=np.int64)


def next_at_or_after(qg, qt, rg, rt):
    """For each query (group qg, time qt): position of the first row (rows sorted by group then
    time) of the same group with time >= qt, or -1."""
    rc = comp(rg, rt)
    pos = np.searchsorted(rc, comp(qg, qt), "left")
    ok = pos < len(rc)
    ok[ok] = rg[pos[ok]] == np.asarray(qg)[ok]
    return np.where(ok, pos, -1)


def last_at_or_before(qg, qt, rg, rt):
    """Position of the last row of the same group with time <= qt, or -1 (rows sorted by group, time)."""
    rc = comp(rg, rt)
    pos = np.searchsorted(rc, comp(qg, qt), "right") - 1
    ok = pos >= 0
    ok[ok] = rg[pos[ok]] == np.asarray(qg)[ok]
    return np.where(ok, pos, -1)


def expand(lo, hi):
    """Turn per-query row ranges [lo, hi) into (query, row) pairs."""
    n = np.maximum(np.asarray(hi) - np.asarray(lo), 0)
    q = np.repeat(np.arange(len(n)), n)
    r = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
    return q, r.astype(np.int64)


def in_range(qg, lo_t, hi_t, rg, rt):
    """(query, row) pairs for rows of the query's group with lo_t <= time <= hi_t (rows sorted by group, time)."""
    rc = comp(rg, rt)
    lo = np.searchsorted(rc, comp(qg, np.maximum(lo_t, 0)), "left")
    hi = np.searchsorted(rc, comp(qg, hi_t), "right")
    return expand(lo, hi)


def first_per_group(g, n_groups, values, mask=None):
    """values of the first row (in the current order) of each group where mask holds; NEVER if none."""
    out = np.full(n_groups, NEVER, dtype=np.int64)
    idx = np.arange(len(g)) if mask is None else np.flatnonzero(mask)
    if len(idx):
        gg = np.asarray(g)[idx]
        first = np.unique(gg, return_index=True)[1]
        out[gg[first]] = np.asarray(values)[idx[first]]
    return out


def group_min(g, n_groups, values):
    out = np.full(n_groups, NEVER, dtype=np.int64)
    np.minimum.at(out, np.asarray(g), np.asarray(values, dtype=np.int64))
    return out


def group_max(g, n_groups, values, empty=-NEVER):
    out = np.full(n_groups, empty, dtype=np.int64)
    np.maximum.at(out, np.asarray(g), np.asarray(values, dtype=np.int64))
    return out


def sample_key(member_id, t) -> np.ndarray:
    """The one-per-period lottery number: a hash of (member, index time, cohort key), design section 2."""
    df = pd.DataFrame({"m": pd.Series(member_id, dtype=object).to_numpy(), "t": np.asarray(t, dtype=np.int64)})
    return pd.util.hash_pandas_object(df, index=False, hash_key=HASH_KEY).to_numpy()


def one_per_period(member_id, t, period, keep) -> np.ndarray:
    """True for the index date with the smallest key per member and period, among rows where keep holds."""
    out = np.zeros(len(t), dtype=bool)
    idx = np.flatnonzero(keep)
    if not len(idx):
        return out
    df = pd.DataFrame({"m": np.asarray(member_id)[idx], "p": np.asarray(period)[idx],
                       "k": sample_key(np.asarray(member_id)[idx], np.asarray(t)[idx]), "t": np.asarray(t)[idx],
                       "i": idx})
    df = df.sort_values(["m", "p", "k", "t", "i"])
    out[df.drop_duplicates(["m", "p"])["i"].to_numpy()] = True
    return out


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    # clipped to [0, 1]: with k = 0 (or k = n), c - h (or c + h) can miss 0 (or 1) by a rounding error
    return p, max(0.0, c - h), min(1.0, c + h)


# ------------------------------------------------------------------ markdown formatting

def f_int(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "none"
    return f"{int(round(x)):,d}"


def f_num(x, d=1) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "none"
    return f"{x:,.{d}f}"


def f_share(k, n, d=3) -> str:
    """A proportion with its Wilson 95% interval, as 0.812 (0.795 to 0.828); "none" if n is 0."""
    if n == 0:
        return "none (0 of 0)"
    p, lo, hi = wilson(k, n)
    return f"{p:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def f_sens(k, n, d=3) -> str:
    """A sensitivity with its interval and its denominator (the index dates with a true event in that
    row's own cohort), as 0.511 (0.480 to 0.540) of 1,234."""
    return f"{f_share(k, n, d)} of {int(n):,d}"


def f_plain_share(k, n, d=3) -> str:
    return "none (0 of 0)" if n == 0 else f"{k / n:.{d}f}"


def f_q(values, qs=(0.5,), d=0) -> str:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return "none"
    return ", ".join(f_num(np.quantile(v, q), d) for q in qs)


# Every table printed for the full evidence is also kept here, as its cell text, under the key being
# built, so that the short summary in the design (build_summary) quotes the very same cells.
TABLE_LOG: dict = {}
CURRENT_KEY = [None]


def md_table(header: list, rows: list, tag: str | None = None) -> str:
    """A markdown table. tag (never printed) names the table for the summary, for a key that prints one
    table per seed without a Seed column."""
    def cell(x):
        return str(x).replace("|", "/")
    head = [cell(h) for h in header]
    body = [[cell(x) for x in r] for r in rows]
    if CURRENT_KEY[0] is not None:
        TABLE_LOG.setdefault(CURRENT_KEY[0], []).append((head, body, tag))
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def seed_groups(df: pd.DataFrame, seeds: list):
    """(label, part) for each seed, then the pooled data (counts added)."""
    for s in seeds:
        yield str(s), df[df["seed"] == s]
    yield "pooled", df


# ------------------------------------------------------------------ runs: generate, adapt, re-simulate care

@dataclass
class RunPaths:
    seed: int
    raw: Path
    canonical: Path
    work: Path


def ensure_run(paths: RunPaths) -> None:
    """Generate and adapt a run if its files are missing (as make_synthetic.py and run_adapter.py do)."""
    if not (paths.raw / "_truth" / "members.csv").exists():
        print(f"seed {paths.seed}: generating {N_MEMBERS:,d} members", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic.py"), "--n", str(N_MEMBERS),
                        "--seed", str(paths.seed), "--out", str(paths.raw)], check=True)
    if not (paths.canonical / "vitals.parquet").exists():
        print(f"seed {paths.seed}: running the adapter", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_adapter.py"), "--raw", str(paths.raw),
                        "--out", str(paths.canonical)], check=True)


def care_lab_reasons(paths: RunPaths, truth: pd.DataFrame) -> pd.DataFrame:
    """Why each clean lab test was taken (care layer `reason`), one row per care.labs row, in its
    order (the answer key's src_row). Re-simulated in-process and cached; the regenerated member
    references must equal the truth file's, which proves the export was made with this seed."""
    cache = paths.work / f"seed{paths.seed}" / "care_lab_reasons.parquet"
    if not cache.exists():
        from akosmd_risk.synth.body import simulate_body
        from akosmd_risk.synth.care import simulate_care
        from akosmd_risk.synth.config import load_config
        from akosmd_risk.synth.export import mem_refs
        from akosmd_risk.synth.population import make_population
        print(f"seed {paths.seed}: re-simulating the care layer for lab reasons (about 4 minutes)", flush=True)
        cfg = load_config()
        cfg["seed"], cfg["n_members"] = paths.seed, len(truth)
        members = make_population(cfg)
        refs = mem_refs(paths.seed, members)
        if not np.array_equal(refs.loc[truth["member_idx"]].to_numpy(), truth["mem_ref"].to_numpy()):
            raise RuntimeError(f"seed {paths.seed}: regenerated members differ from the export's truth file")
        care = simulate_care(cfg, members, simulate_body(cfg, members))
        out = pd.DataFrame({"member_idx": care.labs["member_idx"].to_numpy(), "test": care.labs["test"].to_numpy(),
                            "collected_s": secs(care.labs["collected_at"].dt.floor("s")),
                            "reason": care.labs["reason"].to_numpy()})
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache, index=False)
    out = pd.read_parquet(cache)
    return out


# ------------------------------------------------------------------ one run's data, prepared once

@dataclass
class Run:
    seed: int
    counts: dict = field(default_factory=dict)
    problems: int = 0
    n: int = 0
    ids: np.ndarray = None           # member_id by member code
    M: pd.DataFrame = None           # members by code
    L: pd.DataFrame = None           # lab rows (every version) with version and raw-link columns
    D: pd.DataFrame = None           # diagnosis rows with code and text groups
    R: pd.DataFrame = None           # pharmacy order lines (one row per rx_line_id)
    TRX: pd.DataFrame = None         # teleconsult prescription rows (none in the synthetic data)
    KB: pd.DataFrame = None          # kiosk BP readings
    HB: pd.DataFrame = None          # home BP readings with entry_mode
    KW: pd.DataFrame = None          # kiosk weight and height rows
    T: dict = field(default_factory=dict)        # truth arrays by member code
    monthly: dict = field(default_factory=dict)  # truth matrices [member code, Indian month index]
    extra: dict = field(default_factory=dict)    # anything else measured once per run
    text_groups: dict = field(default_factory=dict)


def _log_lines(log: pd.DataFrame, file: str) -> pd.DataFrame:
    return log[log["file"] == file].sort_values("line")


def prepare(paths: RunPaths) -> Run:
    t0 = time.time()
    run = Run(paths.seed)
    tables = {name: pd.read_parquet(paths.canonical / f"{name}.parquet") for name in TABLES}
    run.counts = {name: len(df) for name, df in tables.items()}
    run.problems = len(validate(tables))
    mem = tables["members"].sort_values("member_id").reset_index(drop=True)
    run.ids = mem["member_id"].to_numpy(dtype=object)
    run.n = len(mem)
    index = pd.Index(run.ids)

    def code(member_ids):
        c = index.get_indexer(pd.Series(member_ids).astype(object))
        if (c < 0).any():
            raise RuntimeError("rows for unknown members")
        return c

    M = pd.DataFrame({"member_id": run.ids, "sex": mem["sex"].astype(object).to_numpy(),
                      "birth": secs(mem["birth_date"]), "enrolled": secs(mem["enrolled_at"]),
                      "left": secs(mem["left_at"]),
                      "fam_dm": mem["fam_hx_diabetes"].astype("float").to_numpy(),
                      "fam_htn": mem["fam_hx_hypertension"].astype("float").to_numpy()})
    M["obs_start"] = np.maximum(M["enrolled"], DATA_START)
    run.M = M
    log = pd.read_csv(paths.canonical / "_row_log.csv", dtype=str, keep_default_na=False)
    log["line"] = log["line"].astype(int)
    key = pd.read_csv(paths.raw / "_truth" / "export_key.csv", dtype=str, keep_default_na=False,
                      usecols=["file", "line", "src_table", "src_row", "mess"])
    key["line"] = key["line"].astype(int)

    # ---- labs, linked line by line to the raw report (canonical rows keep the raw order)
    lab = tables["lab_results"]
    L = pd.DataFrame({"m": code(lab["member_id"]), "loinc": lab["loinc"].astype(object).to_numpy(),
                      "value": lab["value"].to_numpy(float), "t": secs(lab["event_time"]),
                      "a": secs(lab["available_time"])})
    used = _log_lines(log, "lab_reports.csv")
    used = used[used["disposition"] == "used"]
    raw_lab = read_raw(paths.raw / "lab_reports.csv")
    r = raw_lab.iloc[used["line"].to_numpy() - 1]
    if len(r) != len(L) or not (r["mem_ref"].str.strip().to_numpy() == lab["member_id"].astype(object).to_numpy()).all():
        raise RuntimeError("lab rows do not line up with the raw report lines")
    if not (secs(local_to_utc(r["collected_at"].str.strip(), "%d-%m-%Y %H:%M")) == L["t"].to_numpy()).all():
        raise RuntimeError("lab collection times do not line up with the raw report")
    L["line"] = used["line"].to_numpy()
    L["release"] = secs(local_to_utc(r["reported_at"].str.strip(), "%d-%m-%Y %H:%M"))
    notes = used["notes"].to_numpy(dtype=object)
    L["assumed_mmol"] = ["assumed_mmol" in x for x in notes]
    L["stated_mmol"] = (L["loinc"] == FPG).to_numpy() & np.array(["converted_unit" in x for x in notes])
    L["held"] = (L["a"] > L["release"]).to_numpy()
    L["diab"] = (((L["loinc"] == HBA) & (L["value"] >= HBA_DM))
                 | ((L["loinc"] == FPG) & (L["value"] >= FPG_DM))).to_numpy()
    L["day"] = ist_day(L["t"].to_numpy())
    L = L.sort_values(["m", "loinc", "t", "a"]).reset_index(drop=True)
    L["sample"] = L.groupby(["m", "loinc", "t"], sort=False).ngroup()
    same_next = (L["sample"].shift(-1) == L["sample"]).to_numpy()
    L["next_a"] = np.where(same_next, L["a"].shift(-1).fillna(0).astype(np.int64), NEVER)
    L["first"] = (L["sample"].shift(1) != L["sample"]).to_numpy()
    vis = L["a"] <= EXTRACT
    last_vis = L[vis].groupby("sample")["a"].transform("max")
    L["final"] = False
    L.loc[last_vis.index, "final"] = (L.loc[last_vis.index, "a"] == last_vis).to_numpy()
    L["eid"] = np.arange(len(L))
    # why each test was taken (care layer), through the answer key's src_row
    k = key[(key["file"] == "lab_reports.csv")].set_index("line")
    src = k.loc[L["line"].to_numpy()]
    if not (src["src_table"] == "labs").all():
        raise RuntimeError("a kept lab line does not come from the clean labs table")
    run.extra["truth_members"] = pd.read_csv(paths.raw / "_truth" / "members.csv")
    reasons = care_lab_reasons(paths, run.extra["truth_members"])
    s = reasons.iloc[src["src_row"].astype(int).to_numpy()]
    ref_of_idx = run.extra["truth_members"].set_index("member_idx")["mem_ref"]
    if not ((ref_of_idx.loc[s["member_idx"]].to_numpy() == run.ids[L["m"]]).all()
            and ((s["collected_s"].to_numpy() // 60) * 60 == L["t"].to_numpy()).all()):
        raise RuntimeError("care lab reasons do not line up with the canonical lab rows")
    L["reason"] = s["reason"].to_numpy()
    run.L = L
    run.extra["care_reasons"] = reasons.assign(m=index.get_indexer(ref_of_idx.loc[reasons["member_idx"]].to_numpy()))
    run.extra["lab_log"] = _log_lines(log, "lab_reports.csv")
    run.extra["raw_lab"] = raw_lab[["line", "test_name", "result", "unit"]]

    # ---- diagnoses with code and text groups
    dx = tables["diagnoses"]
    icd = dx["icd10"].astype(object).where(dx["icd10"].notna(), None).to_numpy(dtype=object)
    D = pd.DataFrame({"m": code(dx["member_id"]), "t": secs(dx["event_time"]), "a": secs(dx["available_time"]),
                      "icd": icd, "text": dx["dx_text"].astype(object).to_numpy(),
                      "inferred": dx["icd_inferred"].to_numpy(bool)})
    groups = {txt: text_groups(txt) for txt in pd.unique(D["text"])}
    run.text_groups = groups
    g = [groups[x][0] for x in D["text"]]
    c = pd.Series([x or "" for x in icd], dtype=object)
    c3 = c.str[:3]
    D["dm_text"] = [bool(x & {"dm_known", "dm_mention"}) for x in g]
    D["dm_known_text"] = ["dm_known" in x for x in g]
    D["dm_anygroup_text"] = [bool(x & {"dm_known", "dm_mention", "dm_type1", "dm_gestational", "dm_steroid"}) for x in g]
    D["htn_text"] = ["htn_known" in x for x in g]
    D["type1_text"] = ["dm_type1" in x for x in g]
    D["gest_text"] = ["dm_gestational" in x for x in g]
    D["steroid_text"] = ["dm_steroid" in x for x in g]
    D["preg_text"] = ["pregnancy" in x for x in g]
    D["c3"] = c3.to_numpy(dtype=object)
    D["icd_s"] = c.to_numpy(dtype=object)
    o24_pre = c.str.match(r"^O24\.[0-3]").fillna(False)
    D["dm_code_excl"] = (c3.isin(["E11", "E12", "E13", "E14"]) | o24_pre).to_numpy()   # 3.2 item 1 codes
    D["dm_code_any"] = c3.isin(["E10", "E11", "E12", "E13", "E14", "O24"]).to_numpy()  # D13 codes
    D["type1_code"] = (c3 == "E10").to_numpy()
    D["gest_code"] = (c.str.match(r"^O24\.[49]").fillna(False) | (c == "O24")).to_numpy()
    D["e11"], D["e14"] = (c3 == "E11").to_numpy(), (c3 == "E14").to_numpy()
    D["htn_code"] = c3.isin(["I10", "I11", "I12", "I13"]).to_numpy()
    D["i10"] = (c3 == "I10").to_numpy()
    D["item1"] = D["dm_code_excl"] | D["dm_text"]
    D["item1_draft"] = D["e11"] | D["dm_text"]
    D["type1"] = D["type1_code"] | D["type1_text"]
    D["gest_or_steroid"] = D["gest_code"] | D["gest_text"] | D["steroid_text"]
    D = D.sort_values(["m", "t", "a"]).reset_index(drop=True)
    D["eid"] = 10_000_000 + np.arange(len(D))
    run.D = D

    # ---- pharmacy order lines (a dispensing is one distinct line) and teleconsult prescriptions
    rx = tables["prescriptions"]
    atc = rx["atc"].astype(object).where(rx["atc"].notna(), "").astype(str)
    px = pd.DataFrame({"line": rx["rx_line_id"].astype(object).to_numpy(), "m": code(rx["member_id"]),
                       "t": secs(rx["event_time"]), "a": secs(rx["available_time"]), "atc": atc.to_numpy(),
                       "cls": [classify(x) if x else None for x in atc],
                       "brand": rx["brand"].astype(object).to_numpy(),
                       "supply": (rx["product_type"].astype(object) == "diabetes_supply").to_numpy(),
                       "source": rx["rx_source"].astype(object).to_numpy()})
    px["a10"] = px["atc"].str.startswith("A10")
    px["a10ba"] = px["atc"].str.startswith("A10BA")
    px["a10_nonmet"] = px["a10"] & ~px["a10ba"]
    px["r4"] = px["atc"].str.startswith(RULE4_PREFIXES)
    px["bp_treat"] = px["atc"].str.startswith(BP_TREAT_PREFIXES)
    px["bp_core"] = px["atc"].str.startswith(BP_CORE_PREFIXES)
    px["bp_multi"] = px["atc"].str.startswith(BP_MULTI_PREFIXES)
    px["a10_cls"] = np.where(px["a10"], px["cls"].astype(object), None)
    ph = px[px["source"] == "pharmacy_order"]
    agg = ph.groupby("line", sort=False).agg(
        m=("m", "first"), t=("t", "first"), a=("a", "max"), brand=("brand", "first"), n_comp=("atc", "size"),
        a10=("a10", "any"), a10ba=("a10ba", "any"), a10_nonmet=("a10_nonmet", "any"), r4=("r4", "any"),
        supply=("supply", "any"), bp_treat=("bp_treat", "any"), bp_core=("bp_core", "any"),
        bp_multi=("bp_multi", "any"),
        classes=("cls", lambda x: ";".join(sorted({v for v in x if isinstance(v, str)}))),
        a10_classes=("a10_cls", lambda x: ";".join(sorted({v for v in x if isinstance(v, str)}))))
    R = agg.reset_index().sort_values(["m", "t", "line"]).reset_index(drop=True)
    R["eid"] = 20_000_000 + np.arange(len(R))
    # Two timestamps: t (event_time, the delivery) dates a dispensing inside a rule; a (available_time,
    # the latest of the line's rows) decides whether it is visible at an index time T. The two are
    # equal in the synthetic data, but every "visible at T" check below uses a, as step 4b must.
    run.R = R
    run.extra["R_by_a"] = R.sort_values(["m", "a", "line"]).reset_index(drop=True)
    run.TRX = px[px["source"] == "teleconsult_rx"].reset_index(drop=True)
    run.extra["rx_rows"] = px

    # ---- BP readings: a systolic row and a diastolic row sharing member, device and event time
    v = tables["vitals"]
    vv = pd.DataFrame({"m": code(v["member_id"]), "measure": v["measure"].astype(object).to_numpy(),
                       "device": v["device_type"].astype(object).to_numpy(), "t": secs(v["event_time"]),
                       "a": secs(v["available_time"]), "value": v["value"].to_numpy(float)})
    del tables

    def bp(device):
        s_ = vv[(vv["device"] == device) & (vv["measure"] == "sbp")][["m", "t", "a", "value"]]
        d_ = vv[(vv["device"] == device) & (vv["measure"] == "dbp")][["m", "t", "a", "value"]]
        b = s_.merge(d_, on=["m", "t"], suffixes=("", "_d"))
        if not (b["a"] == b["a_d"]).all():
            raise RuntimeError("systolic and diastolic of one reading have different available times")
        b = b.rename(columns={"value": "sbp", "value_d": "dbp"}).drop(columns="a_d")
        return b.sort_values(["m", "t"]).reset_index(drop=True)

    KB = bp("kiosk")
    KB["high"] = ((KB["sbp"] >= 140) | (KB["dbp"] >= 90)).to_numpy()
    run.KB = KB
    HB = bp("home_bp")
    # entry_mode from the raw home file (joined on member and reading time; D8 measures only)
    raw_home = read_raw(paths.raw / "vitals_home_bp.csv")
    hl = _log_lines(log, "vitals_home_bp.csv")
    kept = raw_home.iloc[hl.loc[hl["disposition"] == "used", "line"].to_numpy() - 1]
    em = pd.DataFrame({"m": code(kept["mem_ref"].str.strip()), "t": secs(epoch_ms_to_utc(kept["reading_ts"])),
                       "manual": (kept["entry_mode"].str.strip() == "manual").to_numpy(),
                       "device_id": kept["device_id"].str.strip().to_numpy()})
    HB = HB.merge(em, on=["m", "t"], how="left", validate="one_to_one")
    if HB["manual"].isna().any():
        raise RuntimeError("a home reading has no raw line")
    HB["manual"] = HB["manual"].astype(bool)
    run.HB = HB
    real = raw_home[~raw_home["mem_ref"].str.strip().str.match(r"^TEST\d+$")]
    run.extra["home_devices"] = real.groupby(real["mem_ref"].str.strip())["device_id"].nunique()
    KW = vv[(vv["device"] == "kiosk") & vv["measure"].isin(["weight_kg", "height_cm"])]
    run.KW = KW.sort_values(["m", "a"]).reset_index(drop=True)
    del vv

    # ---- swapped BP lines (D19b), from the raw files and the row log; the key's mess is a cross-check
    def swapped(file, sys_col, dia_col, cols, raw=None):
        raw = read_raw(paths.raw / file) if raw is None else raw
        lg = _log_lines(log, file).set_index("line")
        ss = pd.to_numeric(raw[sys_col].str.strip(), errors="coerce").to_numpy()
        dd = pd.to_numeric(raw[dia_col].str.strip(), errors="coerce").to_numpy()
        lost = ((lg["reason"] == "implausible_bp") | lg["notes"].str.contains("bp_removed"))
        lost = lost.reindex(raw["line"]).fillna(False).to_numpy(bool)
        with np.errstate(invalid="ignore"):
            not_above = (ss <= dd) & lost
            back_ok = (dd >= 60) & (dd <= 280) & (ss >= 30) & (ss <= 180) & (dd > ss)
        mess = key[key["file"] == file].set_index("line")["mess"].reindex(raw["line"]).fillna("").to_numpy()
        out = raw.loc[not_above, ["line", "mem_ref"] + cols].copy()
        out["sys"], out["dia"] = ss[not_above], dd[not_above]
        out["repairable"] = back_ok[not_above]
        out["mess"] = mess[not_above]
        return out

    ks = swapped("vitals_kiosk.csv", "sys", "dia", ["measured_at", "synced_at"])
    hs = swapped("vitals_home_bp.csv", "systolic", "diastolic", ["reading_ts", "uploaded_ts", "entry_mode"], raw_home)
    del raw_home
    kiosk_mess = key[(key["file"] == "vitals_kiosk.csv") & key["mess"].str.contains("cuff_swapped")]
    home_mess = key[(key["file"] == "vitals_home_bp.csv") & key["mess"].str.contains("manual_swapped")]
    run.extra["swapped"] = {"kiosk": ks, "home": hs, "kiosk_key_lines": set(kiosk_mess["line"]),
                            "home_key_lines": set(home_mess["line"])}
    ks_ok = ks[ks["repairable"] & ks["mem_ref"].str.strip().isin(index)]
    kiosk_time = "%Y-%m-%dT%H:%M:%S%z"
    rk = pd.DataFrame({"m": index.get_indexer(ks_ok["mem_ref"].str.strip()),
                       "t": secs(pd.to_datetime(ks_ok["measured_at"].str.strip(), format=kiosk_time, utc=True)),
                       "a": secs(pd.to_datetime(ks_ok["synced_at"].str.strip(), format=kiosk_time, utc=True)),
                       "sbp": ks_ok["dia"].to_numpy(float), "dbp": ks_ok["sys"].to_numpy(float)})
    hs_ok = hs[hs["repairable"] & hs["mem_ref"].str.strip().isin(index)]
    rh = pd.DataFrame({"m": index.get_indexer(hs_ok["mem_ref"].str.strip()),
                       "t": secs(epoch_ms_to_utc(hs_ok["reading_ts"])),
                       "a": secs(epoch_ms_to_utc(hs_ok["uploaded_ts"])), "sbp": hs_ok["dia"].to_numpy(float),
                       "dbp": hs_ok["sys"].to_numpy(float),
                       "manual": (hs_ok["entry_mode"].str.strip() == "manual").to_numpy()})

    def adapter_later_rules(rr, readings):
        """A repaired reading must still pass the adapter's later rules: inside membership, a sane
        clock, and no other reading of the member at that moment."""
        if not len(rr):
            return rr
        mm = M.loc[rr["m"].to_numpy()]
        t_, a_ = rr["t"].to_numpy(), rr["a"].to_numpy()
        ok = (t_ >= mm["enrolled"].to_numpy()) & (t_ <= mm["left"].to_numpy()) & (a_ >= t_) & (a_ < NEVER)
        rr = rr[ok]
        clash = pd.MultiIndex.from_arrays([rr["m"], rr["t"]]).isin(pd.MultiIndex.from_arrays([readings["m"], readings["t"]]))
        rr = rr[~clash].drop_duplicates(["m", "t"], keep=False)
        return rr.sort_values(["m", "t"]).reset_index(drop=True)

    rk = adapter_later_rules(rk, KB)
    rk["high"] = ((rk["sbp"] >= 140) | (rk["dbp"] >= 90)).to_numpy()
    run.extra["repaired"] = {"kiosk": rk, "home": adapter_later_rules(rh, HB)}

    # ---- truth by member code (measuring only)
    tr = run.extra["truth_members"].set_index("mem_ref").reindex(run.ids)
    if tr["member_idx"].isna().any():
        raise RuntimeError("a canonical member is missing from the truth file")
    for col in ("dm_onset_at", "htn_onset_at", "dm_dx_at", "dm_treat_at", "htn_treat_at", "htn_dx_at", "cuff_from"):
        run.T[col] = secs(tr[col], exact=False)
    for col in ("dm_known_at_join", "pcos_metformin", "cuff_owner"):
        run.T[col] = tr[col].astype(bool).to_numpy()
    mo = pd.read_parquet(paths.raw / "_truth" / "monthly.parquet",
                         columns=["mem_ref", "month", "true_glycaemia", "true_fpg", "true_sbp", "true_dbp",
                                  "on_treatment"])
    mi = ist_month(secs(mo["month"]))
    mc = index.get_indexer(mo["mem_ref"].astype(object))
    n_months = int(ist_month(np.array([EXTRACT]))[0]) + 1
    keep = (mc >= 0) & (mi >= 0) & (mi < n_months)
    for col, name in (("true_glycaemia", "glyc"), ("true_fpg", "fpg"), ("true_sbp", "sbp"), ("true_dbp", "dbp")):
        arr = np.full((run.n, n_months + 8), np.nan, dtype=np.float32)
        arr[mc[keep], mi[keep]] = mo[col].to_numpy()[keep]
        run.monthly[name] = arr
    on = np.zeros((run.n, n_months + 8), dtype=bool)
    on[mc[keep], mi[keep]] = mo["on_treatment"].to_numpy()[keep]
    run.monthly["on_treatment"] = on
    run.extra["summary"] = pd.read_csv(paths.canonical / "_summary.csv", index_col=0)
    run.extra["lab_lines_log"] = log[log["file"] == "lab_reports.csv"]
    print(f"seed {run.seed}: prepared in {time.time() - t0:.0f}s", flush=True)
    return run


# ------------------------------------------------------------------ diabetes: qualifying pairs (design 3.3)

def _ev(df, g=None):
    """An event frame g, t, eid (plus flags) sorted by (g, t)."""
    out = df.copy()
    out["g"] = out["m"] if g is None else g
    return out.sort_values(["g", "t", "eid"]).reset_index(drop=True)


def find_starts(H, Hn, F, Dx, Rx, p) -> pd.DataFrame:
    """Every qualifying pair, kept as one row per (first event, rule) with its EARLIEST confirming
    partner: enough for the onset (earliest first event), the confirmation dating (earliest
    partner) and the per-index draft onset. Inputs are sorted by (g, t): H abnormal HbA1c,
    Hn HbA1c below 6.5%, F abnormal fasting glucose, Dx rule-3 diagnoses, Rx dispensing lines."""
    parts = []
    d90 = 90 * DAY

    def emit(q, r, ok, jj, rule, swap=False):
        if not ok.any():
            return
        ft, ct = q["t"].to_numpy()[ok], r["t"].to_numpy()[jj[ok]]
        fe, ce = q["eid"].to_numpy()[ok], r["eid"].to_numpy()[jj[ok]]
        parts.append(pd.DataFrame({"g": q["g"].to_numpy()[ok], "first_t": ft, "conf_t": ct, "rule": rule,
                                   "first_eid": fe, "conf_eid": ce}))

    def partner(q, r, offset, max_gap):
        if not len(q) or not len(r):
            return np.zeros(len(q), bool), np.zeros(len(q), np.int64)
        j = next_at_or_after(q["g"].to_numpy(), q["t"].to_numpy() + offset, r["g"].to_numpy(), r["t"].to_numpy())
        ok = j >= 0
        jj = np.where(ok, j, 0)
        if max_gap is not None:
            ok &= (r["t"].to_numpy()[jj] - q["t"].to_numpy()) <= max_gap
        return ok, jj

    # rule 1: two HbA1c >= 6.5%, 14 days to g1 days apart, no HbA1c below 6.5% strictly between
    ok, jj = partner(H, H, 14 * DAY, None if p["g1"] is None else p["g1"] * DAY)
    if p["between"] and len(H) and len(Hn):
        nn = next_at_or_after(H["g"].to_numpy(), H["t"].to_numpy() + 1, Hn["g"].to_numpy(), Hn["t"].to_numpy())
        nn_t = np.where(nn >= 0, Hn["t"].to_numpy()[np.maximum(nn, 0)], NEVER)
        ok &= nn_t > H["t"].to_numpy()[jj]
    emit(H, H, ok, jj, 1)
    # rule 2: one HbA1c >= 6.5% and one FPG >= 126 within 90 days, either order (same sample counts)
    ok, jj = partner(H, F, 0, d90)
    emit(H, F, ok, jj, 2)
    ok, jj = partner(F, H, 0, d90)
    emit(F, H, ok, jj, 2)
    # rule 3: a type 2 diagnosis plus a qualifying lab result or an A10 dispensing within 90 days
    Q = pd.concat([H[["g", "t", "eid"]], F[["g", "t", "eid"]], Rx.loc[Rx["a10"], ["g", "t", "eid"]]])
    Q = Q.sort_values(["g", "t", "eid"]).reset_index(drop=True)
    # (the D12 option r3="after" accepts only a lab result or dispensing at or after the consult)
    ok, jj = partner(Dx, Q, 0, d90)
    emit(Dx, Q, ok, jj, 3)
    if p.get("r3", "either") == "either":
        ok, jj = partner(Q, Dx, 0, d90)
        emit(Q, Dx, ok, jj, 3)
    # rule 4: two dispensings of the rule-4 classes (D6), 30 to g4 days apart; draft: any A10 pair
    # with at least one line that is not metformin, at least 30 days apart
    if p["r4"] == "d6":
        R4 = Rx[Rx["r4"]].reset_index(drop=True)
        ok, jj = partner(R4, R4, 30 * DAY, None if p["g4"] is None else p["g4"] * DAY)
        emit(R4, R4, ok, jj, 4)
    else:
        A = Rx[Rx["a10"]].reset_index(drop=True)
        Anm = Rx[Rx["a10_nonmet"]].reset_index(drop=True)
        gap = None if p["g4"] is None else p["g4"] * DAY
        first_nm = A[A["a10_nonmet"]].reset_index(drop=True)
        first_met = A[~A["a10_nonmet"]].reset_index(drop=True)
        ok, jj = partner(first_nm, A, 30 * DAY, gap)
        emit(first_nm, A, ok, jj, 4)
        ok, jj = partner(first_met, Anm, 30 * DAY, gap)
        emit(first_met, Anm, ok, jj, 4)
    if not parts:
        return pd.DataFrame({c: np.zeros(0, np.int64) for c in ("g", "first_t", "conf_t", "rule", "first_eid", "conf_eid")})
    return pd.concat(parts, ignore_index=True)


def phenotype(starts: pd.DataFrame, n_groups: int, dating: str) -> dict:
    """One onset per group (design 3.3, D11): first-event dating takes the earliest first event, then the
    earliest confirmation among pairs starting then, then the lowest rule; confirmation dating takes the
    earliest confirming event of any pair."""
    keys = ["g", "first_t", "conf_t", "rule"] if dating == "first" else ["g", "conf_t", "rule", "first_t"]
    s = starts.sort_values(keys + ["first_eid"]).drop_duplicates("g")
    out = {k: np.full(n_groups, NEVER, np.int64) for k in ("onset_t", "conf_t", "pair_first_t", "first_eid", "conf_eid")}
    out["rule"] = np.zeros(n_groups, np.int64)
    g = s["g"].to_numpy()
    out["onset_t"][g] = (s["first_t"] if dating == "first" else s["conf_t"]).to_numpy()
    out["conf_t"][g] = s["conf_t"].to_numpy()
    out["pair_first_t"][g] = s["first_t"].to_numpy()
    out["first_eid"][g] = s["first_eid"].to_numpy()
    out["conf_eid"][g] = s["conf_eid"].to_numpy()
    out["rule"][g] = s["rule"].to_numpy()
    return out


def rule3_dx(D: pd.DataFrame, p) -> np.ndarray:
    code = D["e11"].to_numpy() | (D["e14"].to_numpy() if (p["lists"] == "2.1" and p["d4a"]) else False)
    return code & (D["inferred"].to_numpy() == False if not p["d5"] else True)   # noqa: E712


def member_events(run: Run, p):
    """Event frames from rows visible by the extract date: final lab versions, diagnoses, dispensings."""
    L = run.L
    fin = L[L["final"]]
    H = _ev(fin[(fin["loinc"] == HBA) & fin["diab"]])
    Hn = _ev(fin[(fin["loinc"] == HBA) & ~fin["diab"]])
    F = _ev(fin[(fin["loinc"] == FPG) & fin["diab"]])
    D = run.D
    Dx = _ev(D[(D["a"] <= EXTRACT) & rule3_dx(D, p)])
    Rx = _ev(run.R[run.R["a"] <= EXTRACT])
    return H, Hn, F, Dx, Rx


def starts_key(p):
    return (p["g1"], p["between"], p["g4"], p["r4"], p["lists"], p["d4a"], p["d5"], p.get("r3", "either"))


def member_starts(run: Run, p) -> pd.DataFrame:
    cache = run.extra.setdefault("starts", {})
    k = starts_key(p)
    if k not in cache:
        cache[k] = find_starts(*member_events(run, p), p)
    return cache[k]


def asof_pairs_exist(run: Run, qm, qT, p) -> np.ndarray:
    """3.2 item 3: does any qualifying pair exist among rows available at T (lab rows: the latest
    version visible at T)? One cross join of index dates with their member's rows."""
    out = np.zeros(len(qm), bool)
    rel = run.extra.get("dm_relevant")
    if rel is None:
        L, D, R = run.L, run.D, run.R
        rel = np.zeros(run.n, bool)
        rel[L.loc[L["diab"], "m"]] = True
        rel[D.loc[D["e11"] | D["e14"], "m"]] = True
        rel[R.loc[R["a10"], "m"]] = True
        run.extra["dm_relevant"] = rel
        run.extra["L_by_a"] = run.L.sort_values(["m", "a"]).reset_index(drop=True)
        run.extra["D_by_a"] = run.D.sort_values(["m", "a"]).reset_index(drop=True)
    sel = np.flatnonzero(rel[qm])
    if not len(sel):
        return out
    m, T = qm[sel], qT[sel]
    La, Da, R = run.extra["L_by_a"], run.extra["D_by_a"], run.R
    q, r = in_range(m, np.zeros(len(m), np.int64), T, La["m"].to_numpy(), La["a"].to_numpy())
    lab = La.iloc[r].assign(g=q).sort_values(["g", "sample", "a"]).drop_duplicates(["g", "sample"], keep="last")
    H = _ev(lab[(lab["loinc"] == HBA) & lab["diab"]], lab.loc[(lab["loinc"] == HBA) & lab["diab"], "g"])
    Hn = _ev(lab[(lab["loinc"] == HBA) & ~lab["diab"]], lab.loc[(lab["loinc"] == HBA) & ~lab["diab"], "g"])
    F = _ev(lab[(lab["loinc"] == FPG) & lab["diab"]], lab.loc[(lab["loinc"] == FPG) & lab["diab"], "g"])
    q, r = in_range(m, np.zeros(len(m), np.int64), T, Da["m"].to_numpy(), Da["a"].to_numpy())
    dxx = Da.iloc[r].assign(g=q)
    dxx = dxx[rule3_dx(dxx, p)]
    Dx = _ev(dxx, dxx["g"])
    Ra = run.extra["R_by_a"]          # dispensings available at T (two-timestamp rule)
    q, r = in_range(m, np.zeros(len(m), np.int64), T, Ra["m"].to_numpy(), Ra["a"].to_numpy())
    rxx = Ra.iloc[r].assign(g=q)
    Rx = _ev(rxx, rxx["g"])
    st = find_starts(H, Hn, F, Dx, Rx, p)
    hit = np.zeros(len(sel), bool)
    hit[st["g"].to_numpy()] = True
    out[sel] = hit
    return out


# ------------------------------------------------------------------ diabetes: check-ups, exclusions, labels

def checkup_days(run: Run) -> pd.DataFrame:
    """Every lab sampling day (member by Indian calendar day of collection, rows visible by the extract)."""
    L = run.L
    V = L[L["a"] <= EXTRACT].copy()
    V["gl"] = V["loinc"].isin(GLUCOSE_LOINC).to_numpy()
    V["ngl"] = ~V["gl"]
    V["first_a"] = np.where(V["first"], V["a"], -1)
    V["is_checkup_reason"] = (V["reason"] == "checkup").to_numpy()
    V["is_repeat_reason"] = V["reason"].str.startswith("repeat").to_numpy()
    days = V.groupby(["m", "day"]).agg(
        n_tests=("loinc", "nunique"), has_glu=("gl", "any"), has_non=("ngl", "any"), coll=("t", "min"),
        T_all=("a", "max"), T_first=("first_a", "max"), true_checkup=("is_checkup_reason", "any"),
        true_repeat=("is_repeat_reason", "any")).reset_index()
    last = V.sort_values(["m", "day", "a", "eid"]).drop_duplicates(["m", "day"], keep="last")
    days = days.merge(last[["m", "day", "first", "held", "loinc"]].rename(
        columns={"first": "last_is_first", "held": "last_held", "loinc": "last_loinc"}), on=["m", "day"])
    days["d1"] = (days["n_tests"] >= 3) & days["has_glu"] & days["has_non"]
    return days.sort_values(["m", "coll"]).reset_index(drop=True)


def dm_base(run: Run) -> pd.DataFrame:
    """Candidate index dates (D1 check-ups) with every exclusion fact that does not depend on options."""
    days = checkup_days(run)
    run.extra["days"] = days
    X = days[days["d1"]].reset_index(drop=True)
    X["T"] = X["T_all"]
    m = X["m"].to_numpy()
    M = run.M
    T = X["T"].to_numpy()
    X["age"] = (T - M["birth"].to_numpy()[m]) / (365.25 * DAY)
    X["incl"] = (X["age"] >= 21) & (M["enrolled"].to_numpy()[m] <= T) & (M["left"].to_numpy()[m] > T)
    X["hist_days"] = (T - M["obs_start"].to_numpy()[m]) / DAY
    same = np.r_[False, m[1:] == m[:-1]]
    X["prev_coll"] = np.where(same, np.r_[NEVER, X["coll"].to_numpy()[:-1]], NEVER)
    nxt = np.r_[m[1:] == m[:-1], False]
    X["next_coll"] = np.where(nxt, np.r_[X["coll"].to_numpy()[1:], NEVER], NEVER)
    # earliest available time of each kind of exclusion row, per member
    D, R, TRX = run.D, run.R, run.TRX

    def earliest(mask_rows, times, ms):
        return group_min(ms[mask_rows], run.n, times[mask_rows])

    Dm, Da = D["m"].to_numpy(), D["a"].to_numpy()
    e1 = earliest(D["item1"].to_numpy(), Da, Dm)
    e1d = earliest(D["item1_draft"].to_numpy(), Da, Dm)
    e5t = earliest(D["type1"].to_numpy(), Da, Dm)
    e_dmany = earliest((D["dm_code_any"] | D["dm_anygroup_text"]).to_numpy(), Da, Dm)
    Rm, Ra = R["m"].to_numpy(), R["a"].to_numpy()      # available_time: visible at T means a <= T
    item2 = (R["a10"] | R["supply"]).to_numpy()
    e2 = earliest(item2, Ra, Rm)
    e2_a10 = earliest(R["a10"].to_numpy(), Ra, Rm)
    e2_strip = earliest(R["supply"].to_numpy(), Ra, Rm)
    e2_nonmet = earliest((R["a10_nonmet"] | R["supply"]).to_numpy(), Ra, Rm)
    if len(TRX):                       # teleconsult prescriptions exclude too (none in the synthetic data)
        tm, ta = TRX["m"].to_numpy(), TRX["a"].to_numpy()
        e2 = np.minimum(e2, earliest(TRX["a10"].to_numpy(), ta, tm))
        e2_a10 = np.minimum(e2_a10, earliest(TRX["a10"].to_numpy(), ta, tm))
        e2_nonmet = np.minimum(e2_nonmet, earliest(TRX["a10_nonmet"].to_numpy(), ta, tm))
    for name, arr in (("e1", e1), ("e1d", e1d), ("e5t", e5t), ("e_dmany", e_dmany), ("e2", e2), ("e2_a10", e2_a10),
                      ("e2_strip", e2_strip), ("e2_nonmet", e2_nonmet)):
        X[name] = arr[m]
    # the class of each member's earliest excluding line (3.2 item 2)
    first_line = R[item2].drop_duplicates("m")
    cls = pd.Series(np.where(first_line["supply"], "diabetes supply", first_line["a10_classes"]),
                    index=first_line["m"].to_numpy())
    X["e2_class"] = cls.reindex(m).to_numpy()
    X["e2_combination"] = pd.Series(first_line["n_comp"].to_numpy() > 1, index=first_line["m"].to_numpy()).reindex(m).fillna(False).to_numpy(bool)
    X["e2_brand"] = pd.Series(first_line["brand"].to_numpy(), index=first_line["m"].to_numpy()).reindex(m).to_numpy()
    # gestational or steroid-induced mentions (none in the synthetic data): any time and within 365 days
    gs = D[D["gest_or_steroid"]]
    X["gs_any"] = False
    X["gs_365"] = False
    if len(gs):
        q, r = in_range(m, np.zeros(len(m), np.int64), T, gs.sort_values(["m", "a"])["m"].to_numpy(),
                        gs.sort_values(["m", "a"])["a"].to_numpy())
        g2 = gs.sort_values(["m", "a"]).iloc[r]
        X.loc[np.unique(q), "gs_any"] = True
        recent = g2["t"].to_numpy() >= T[q] - 365 * DAY
        X.loc[np.unique(q[recent]), "gs_365"] = True
    # diabetic-range versions visible at T (the latest version of their sample at T)
    DV = run.L[run.L["diab"]].sort_values(["m", "a"]).reset_index(drop=True)
    q, r = in_range(m, np.zeros(len(m), np.int64), T, DV["m"].to_numpy(), DV["a"].to_numpy())
    vis = DV["next_a"].to_numpy()[r] > T[q]
    q, r = q[vis], r[vis]
    dt = DV["t"].to_numpy()[r]
    X["last_diab_t"] = group_max(q, len(X), dt, empty=-1)
    conv = (DV["assumed_mmol"] | DV["stated_mmol"]).to_numpy()[r]
    X["last_diab_t_nonconv"] = group_max(q[~conv], len(X), dt[~conv], empty=-1)
    own = ist_day(dt) == X["day"].to_numpy()[q]
    X["own_day_diab"] = group_max(q[own], len(X), np.ones(own.sum(), np.int64), empty=0) > 0
    order = np.lexsort((dt, q))
    lastrow = pd.DataFrame({"q": q[order], "loinc": DV["loinc"].to_numpy()[r][order]}).drop_duplicates("q", keep="last")
    X["last_diab_loinc"] = pd.Series(lastrow["loinc"].to_numpy(), index=lastrow["q"].to_numpy()).reindex(range(len(X))).to_numpy()
    # own samples whose final diabetic-range version is not visible at T, under T_all and T_first
    fin = run.L[run.L["final"] & run.L["diab"]]
    own_fin = X[["m", "day", "T", "T_first"]].reset_index().merge(fin[["m", "day", "a"]], on=["m", "day"])
    X["own_final_hidden"] = group_max(own_fin["index"].to_numpy(), len(X), (own_fin["a"] > own_fin["T"]).to_numpy().astype(np.int64), empty=0) > 0
    X["own_final_hidden_first"] = group_max(own_fin["index"].to_numpy(), len(X), (own_fin["a"] > own_fin["T_first"]).to_numpy().astype(np.int64), empty=0) > 0
    # D13 (a): onset dated at joining
    dmx = D[(D["a"] <= EXTRACT) & (D["dm_code_any"] | D["dm_anygroup_text"])].sort_values(["m", "t", "a"]).drop_duplicates("m")
    obs = M["obs_start"].to_numpy()
    jd = dmx[dmx["dm_known_text"].to_numpy() & (dmx["t"].to_numpy() <= obs[dmx["m"].to_numpy()] + 182 * DAY)]
    join = np.zeros(run.n, bool)
    join[jd["m"].to_numpy()] = True
    run.extra["join_dated"] = join
    run.extra["join_mention_t"] = pd.Series(jd["t"].to_numpy(), index=jd["m"].to_numpy())
    X["year"] = ist_year(T)
    X["member_id"] = run.ids[m]
    # truth (measuring only)
    on = run.T["dm_onset_at"][m]
    X["true_onset"] = on
    X["dm_known_at_join"] = run.T["dm_known_at_join"][m]
    return X


def cutoff_starters(run: Run, p) -> pd.DataFrame:
    """Events that could begin a pair, with the end of their confirmation period (3.3 step 4)."""
    big = 10**9
    g1 = big if p["g1"] is None else p["g1"] * DAY
    g4 = big if p["g4"] is None else p["g4"] * DAY
    L = run.L
    fin = L[L["final"] & L["diab"]]
    parts = [pd.DataFrame({"m": fin["m"], "t": fin["t"], "kind": np.where(fin["loinc"] == HBA, "HbA1c", "fasting glucose"),
                           "end": fin["t"] + np.where(fin["loinc"] == HBA, max(g1, 90 * DAY), 90 * DAY)})]
    D = run.D[(run.D["a"] <= EXTRACT) & rule3_dx(run.D, p)]
    parts.append(pd.DataFrame({"m": D["m"], "t": D["t"], "kind": "diagnosis", "end": D["t"] + 90 * DAY}))
    R = run.R[run.R["a10"] & (run.R["a"] <= EXTRACT)]
    r4 = R["r4"].to_numpy() if p["r4"] == "d6" else R["a10"].to_numpy()
    parts.append(pd.DataFrame({"m": R["m"], "t": R["t"], "kind": "A10 dispensing",
                               "end": R["t"] + np.where(r4, max(90 * DAY, g4), 90 * DAY)}))
    return pd.concat(parts, ignore_index=True).sort_values(["m", "t"]).reset_index(drop=True)


def dm_run(run: Run, X: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Apply one option set to every candidate index date. Returns, per index date, the status
    (first exclusion reason, or the label step that dropped it, or 'labelled'), the label, the onset
    behind it and whether one-per-year sampling kept it."""
    n = len(X)
    m, T = X["m"].to_numpy(), X["T"].to_numpy()
    M = run.M
    left = M["left"].to_numpy()[m]
    obs = M["obs_start"].to_numpy()[m]
    out = pd.DataFrame(index=X.index)
    status = np.full(n, "labelled", dtype=object)
    # inclusion (section 5 step 2): age, enrolment, D13 minimum history
    incl = X["incl"].to_numpy().copy()
    hist = np.ones(n, bool)
    if p["d13"] == "b":
        hist = X["hist_days"].to_numpy() >= 90
    elif p["d13"] == "c":
        hist = X["hist_days"].to_numpy() >= 180
    elif p["d13"] == "d":
        hist = X["prev_coll"].to_numpy() < NEVER
    status[~incl] = "not_included"
    status[incl & ~hist] = "history"
    # exclusions at T (3.2), in order; every reason is recorded
    L = p["L"]
    r1 = (X["e1"] if p["lists"] == "2.1" else X["e1d"]).to_numpy() <= T
    r2 = X["e2"].to_numpy() <= T
    alive0 = incl & hist
    r3 = np.zeros(n, bool)
    r3[alive0] = asof_pairs_exist(run, m[alive0], T[alive0], p)
    if L == "e":
        r4 = X["own_day_diab"].to_numpy()
    else:
        r4 = X["last_diab_t"].to_numpy() >= T - L * DAY
    r5 = (X["e5t"].to_numpy() <= T) | (X["gs_365"] if p["d14"] == "a" else X["gs_any"]).to_numpy()
    reasons = np.vstack([r1, r2, r3, r4, r5])
    out["n_reasons"] = np.where(alive0, reasons.sum(axis=0), 0)
    for i in range(5):
        out[f"r{i + 1}"] = reasons[i] & alive0
    first = np.where(reasons.any(axis=0), reasons.argmax(axis=0) + 1, 0)
    ex = alive0 & (first > 0)
    status[ex] = np.array([f"excluded:{k}" for k in first[ex]], dtype=object)
    alive = alive0 & (first == 0)
    # the onset (member phenotype, or per index date for the first draft)
    H = p["H"] * DAY
    st = member_starts(run, p)
    if p["per_index"]:
        s = st.sort_values(["g", "first_t", "conf_t", "rule"]).drop_duplicates(["g", "first_t"]).reset_index(drop=True)
        j = next_at_or_after(m, T + 1, s["g"].to_numpy(), s["first_t"].to_numpy())
        okj = j >= 0
        jj = np.maximum(j, 0)
        onset = np.where(okj, s["first_t"].to_numpy()[jj], NEVER)
        conf = np.where(okj, s["conf_t"].to_numpy()[jj], NEVER)
        rule = np.where(okj, s["rule"].to_numpy()[jj], 0)
        fe = np.where(okj, s["first_eid"].to_numpy()[jj], -1)
        ce = np.where(okj, s["conf_eid"].to_numpy()[jj], -1)
        joined = np.zeros(n, bool)
    else:
        ph = phenotype(st, run.n, p["dating"])
        onset, conf, rule = ph["onset_t"][m], ph["conf_t"][m], ph["rule"][m]
        fe, ce = ph["first_eid"][m], ph["conf_eid"][m]
        joined = np.zeros(n, bool)
        if p["d13"] == "a":
            jm = run.extra["join_dated"][m]
            joined = jm.copy()
            mention = run.extra["join_mention_t"].reindex(m).to_numpy()
            onset = np.where(jm, obs, onset)
            conf = np.where(jm, np.nan_to_num(mention, nan=NEVER).astype(np.int64), conf)
            rule = np.where(jm, 0, rule)
    # step 1: onset at or before T
    s1 = alive & (onset <= T)
    status[s1 & joined] = "drop:known diabetic at joining, found later"
    status[s1 & ~joined] = "drop:onset before the index, reported after it"
    alive &= ~s1
    # step 2: follow-up (D20)
    end = T + H
    pos = (onset > T) & (onset <= end)
    past = end > EXTRACT
    leaver = left < end
    if p["d20"] == "a":
        # a leaver keeps label 1 only if the outcome happened in the window AND was confirmed before
        # leaving (design 3.3 step 2); pos is narrowed for leavers so the label below follows it
        pos = pos & (~leaver | (conf < left))
        d_ext = alive & past
        d_left = alive & ~past & leaver & ~pos
    elif p["d20"] == "b":
        d_ext = alive & past & ~pos
        d_left = alive & ~past & leaver & ~pos
    else:
        d_ext = alive & past
        d_left = alive & ~past & leaver
    status[d_ext] = "drop:window ends after the extract"
    status[d_left] = "drop:left before the window ended, no outcome"
    alive &= ~(d_ext | d_left)
    # step 3: label 1; step 4: unknown, confirmation cut off (first-event dating only)
    label = np.where(alive & pos, 1, 0)
    cut = np.zeros(n, bool)
    cut_cause = np.full(n, "", dtype=object)
    cut_kind = np.full(n, "", dtype=object)
    if p["cutoff"] and p["dating"] == "first":
        cand = np.flatnonzero(alive & ~pos)
        S = cutoff_starters(run, p)
        q, r = in_range(m[cand], T[cand] + 1, end[cand], S["m"].to_numpy(), S["t"].to_numpy())
        if len(q):
            e = S["end"].to_numpy()[r]
            order = np.lexsort((e, q))
            last = pd.DataFrame({"q": q[order], "e": e[order], "kind": S["kind"].to_numpy()[r][order]}).drop_duplicates("q", keep="last")
            qi = cand[last["q"].to_numpy()]
            limit = np.minimum(left[qi], EXTRACT)
            hit = last["e"].to_numpy() > limit
            cut[qi[hit]] = True
            cut_cause[qi[hit]] = np.where(EXTRACT <= left[qi[hit]], "extract", "leaving")
            cut_kind[qi[hit]] = last["kind"].to_numpy()[hit]
    status[cut] = "drop:unknown, confirmation cut off"
    alive &= ~cut
    out["status"] = status
    out["label"] = np.where(alive, label, -1)
    out["onset_t"], out["conf_t"], out["rule"] = onset, conf, rule
    out["first_eid"], out["conf_eid"] = fe, ce
    out["joined"] = joined
    out["cut_cause"], out["cut_kind"] = cut_cause, cut_kind
    out["sampled"] = one_per_period(X["member_id"].to_numpy(), T, X["year"].to_numpy(), alive)
    out["past_extract_pos"] = alive & pos & past
    out["leaver_pos"] = alive & pos & leaver & ~past
    # D13 flags: a later known-case mention starting a rule-3 label
    known_eids = set(run.D.loc[run.D["dm_known_text"], "eid"])
    out["flagged"] = alive & (label == 1) & (rule == 3) & (pd.Series(fe).isin(known_eids).to_numpy()
                                                          | pd.Series(ce).isin(known_eids).to_numpy())
    return out


# ------------------------------------------------------------------ hypertension (design section 4)

def session_ids(q, t, anchored=True, window=120):
    """Home BP sessions inside each query group (rows sorted by group, then time). Anchored: a
    session holds the readings within `window` seconds of its FIRST reading (design 4.3);
    chained: each reading within `window` seconds of the previous one."""
    q, t = np.asarray(q), np.asarray(t)
    n = len(t)
    if n == 0:
        return np.zeros(0, np.int64)
    brk = np.ones(n, bool)
    brk[1:] = (q[1:] != q[:-1]) | (t[1:] - t[:-1] > window)
    if anchored:
        starts = np.flatnonzero(brk)
        ends = np.append(starts[1:], n)
        span = t[ends - 1] - t[starts]
        for s_, e_ in zip(starts[span > window], ends[span > window]):
            anchor = t[s_]
            for i in range(s_ + 1, e_):
                if t[i] - anchor > window:
                    brk[i] = True
                    anchor = t[i]
    return np.cumsum(brk) - 1


def bp_rule(qm, lo, hi, cut, K, Hm, sessions=True, include_manual=False, f_extra=None, valid_from=None,
            means=False) -> dict:
    """The 4.3 rule for each query (member qm, readings with lo <= event_time <= hi and
    available_time <= cut): the completion time of the kiosk route (two high kiosk readings at
    least 7 days apart) and of the home route (a 14-day window with at least 8 sessions, or
    readings, whose mean is 135/85 or more). NEVER where not completed."""
    nq = len(qm)
    out = {}
    q, r = in_range(qm, lo, hi, K["m"].to_numpy(), K["t"].to_numpy())
    keep = K["a"].to_numpy()[r] <= cut[q]
    q, r = q[keep], r[keep]
    kt, kh = K["t"].to_numpy()[r], K["high"].to_numpy()[r]
    if means:
        cnt = np.bincount(q, minlength=nq)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["k_n"] = cnt
            out["k_msbp"] = np.bincount(q, K["sbp"].to_numpy()[r], nq) / cnt
            out["k_mdbp"] = np.bincount(q, K["dbp"].to_numpy()[r], nq) / cnt
    hq, ht = q[kh], kt[kh]
    f = first_per_group(hq, nq, ht)
    if f_extra is not None:
        f = np.minimum(f, f_extra)
    ok = ht >= f[hq] + 7 * DAY
    if valid_from is not None:
        ok &= ht >= valid_from[hq]
    out["comp_k"] = first_per_group(hq, nq, ht, ok)
    q, r = in_range(qm, lo, hi, Hm["m"].to_numpy(), Hm["t"].to_numpy())
    keep = Hm["a"].to_numpy()[r] <= cut[q]
    if not include_manual:
        keep &= ~Hm["manual"].to_numpy()[r]
    q, r = q[keep], r[keep]
    t = Hm["t"].to_numpy()[r]
    sid = session_ids(q, t) if sessions else np.arange(len(q))
    if len(sid):
        ns = int(sid[-1]) + 1
        last = np.r_[np.flatnonzero(np.diff(sid)), len(sid) - 1]
        sq, st = q[last], t[last]
        cnt = np.bincount(sid, minlength=ns)
        ssbp = np.bincount(sid, Hm["sbp"].to_numpy()[r], ns) / cnt
        sdbp = np.bincount(sid, Hm["dbp"].to_numpy()[r], ns) / cnt
    else:
        sq = st = np.zeros(0, np.int64)
        ssbp = sdbp = np.zeros(0)
    if means:
        c = np.bincount(sq, minlength=nq)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["h_n"] = c
            out["h_msbp"] = np.bincount(sq, ssbp, nq) / c
            out["h_mdbp"] = np.bincount(sq, sdbp, nq) / c
    ck = comp(sq, st)
    left = np.searchsorted(ck, comp(sq, st - 14 * DAY + 1), "left")
    idx = np.arange(len(sq))
    n14 = idx - left + 1
    cs = np.r_[0.0, np.cumsum(ssbp)]
    cd = np.r_[0.0, np.cumsum(sdbp)]
    with np.errstate(invalid="ignore", divide="ignore"):
        ms = (cs[idx + 1] - cs[left]) / n14
        md = (cd[idx + 1] - cd[left]) / n14
    ok = (n14 >= 8) & ((ms >= 135) | (md >= 85))
    if valid_from is not None:
        ok &= st >= valid_from[sq]
    out["comp_h"] = first_per_group(sq, nq, st, ok)
    out["n_sessions"] = len(sq)
    return out


def second_dispensing(R: pd.DataFrame, mask: np.ndarray, n: int) -> np.ndarray:
    """Per member, when the "two dispensings 30 days apart" diagnosis route becomes visible: the first
    dispensing and the first one delivered at least 30 days after it (event times), dated by the later
    of their two available times; NEVER if none. (This is the first pair by event time; with
    available_time equal to event_time, as in the synthetic data, it is also the first visible pair.)"""
    sub = R[mask]                                   # R is sorted by member, event time
    g, t, a = sub["m"].to_numpy(), sub["t"].to_numpy(), sub["a"].to_numpy()
    out = np.full(n, NEVER, np.int64)
    has, first_pos = np.unique(g, return_index=True)
    j = next_at_or_after(has, t[first_pos] + 30 * DAY, g, t)
    ok = j >= 0
    out[has[ok]] = np.maximum(a[first_pos[ok]], a[j[ok]])
    return out


def htn_base(run: Run, K: pd.DataFrame, Hm: pd.DataFrame) -> pd.DataFrame:
    """Candidate index dates (every kiosk BP reading, T = its sync time) with the at-risk facts and the
    rule completions before and after T for every reading setting the evidence needs."""
    t0 = time.time()
    C = K[K["a"] <= EXTRACT].reset_index(drop=True).rename(columns={"t": "t_ev"})
    m, T = C["m"].to_numpy(), C["a"].to_numpy()
    M = run.M
    C["T"] = T
    C["age"] = (T - M["birth"].to_numpy()[m]) / (365.25 * DAY)
    C["incl"] = (C["age"] >= 21) & (M["enrolled"].to_numpy()[m] <= T) & (M["left"].to_numpy()[m] > T)
    D, R = run.D, run.R
    Dm, Da = D["m"].to_numpy(), D["a"].to_numpy()
    for name, col in (("code_t", "htn_code"), ("code_t_draft", "i10"), ("text_t", "htn_text")):
        sel = D[col].to_numpy()
        C[name] = group_min(Dm[sel], run.n, Da[sel])[m]
    C["core_t"] = second_dispensing(R, R["bp_core"].to_numpy(), run.n)[m]
    C["multi_t"] = second_dispensing(R, (R["bp_core"] | R["bp_multi"]).to_numpy(), run.n)[m]
    C["any_t"] = second_dispensing(R, R["bp_treat"].to_numpy(), run.n)[m]
    # a BP dispensing delivered in [T - 180 days, T] and available by T (two-timestamp rule)
    Rb = R[R["bp_treat"]]
    q, r = in_range(m, T - 180 * DAY, T, Rb["m"].to_numpy(), Rb["t"].to_numpy())
    vis = Rb["a"].to_numpy()[r] <= T[q]
    treated = np.zeros(len(C), bool)
    treated[q[vis]] = True
    C["treated"] = treated
    diag_any = np.minimum.reduce([C[c].to_numpy() for c in ("code_t", "code_t_draft", "text_t", "core_t",
                                                              "multi_t", "any_t")])
    C["pool"] = C["incl"] & C["treated"] & (diag_any <= T)
    P = np.flatnonzero(C["pool"].to_numpy())
    pm, pT = m[P], T[P]
    zeros = np.zeros(len(P), np.int64)

    def put(name, values, fill):
        arr = np.full(len(C), fill, dtype=float if isinstance(fill, float) else np.int64)
        arr[P] = values
        C[name] = arr

    settings = {"rec": dict(sessions=True, include_manual=False), "manual_in": dict(sessions=True, include_manual=True),
                "readings": dict(sessions=False, include_manual=False)}
    for name, kw in settings.items():
        chk = bp_rule(pm, pT - 90 * DAY, pT, pT, K, Hm, means=(name == "rec"), **kw)
        lab = bp_rule(pm, pT + 1, pT + 182 * DAY, zeros + EXTRACT, K, Hm, **kw)
        put(f"chk_k_{name}", chk["comp_k"], NEVER)
        put(f"chk_h_{name}", chk["comp_h"], NEVER)
        put(f"lab_k_{name}", lab["comp_k"], NEVER)
        put(f"lab_h_{name}", lab["comp_h"], NEVER)
        if name == "rec":
            for k_ in ("k_n", "k_msbp", "k_mdbp", "h_n", "h_msbp", "h_mdbp"):
                put(k_, chk[k_].astype(float), np.nan)
    # Readings or sessions at or before T may help complete the rule (D11 alternative, evidence only).
    # The alternative needs bounds, so this variant uses EXT_KIOSK_GAP_DAYS for the kiosk route: a high
    # kiosk reading in [T - gap, T] may pair with a high kiosk reading in (T, T + 182 days] at least 7 and
    # at most gap days later. Pairs wholly after T are as written (no maximum gap). The home route's
    # 14-day window may start before T (sessions in (T - 14 days, T] count), but must end after T.
    hk = K[K["high"] & (K["a"] <= EXTRACT)].reset_index(drop=True)
    hm_, ht_ = hk["m"].to_numpy(), hk["t"].to_numpy()
    gap = EXT_KIOSK_GAP_DAYS * DAY
    q, r = in_range(pm, pT - gap, pT, hm_, ht_)        # (index date, pre-T high kiosk reading) pairs
    start = np.maximum(ht_[r] + 7 * DAY, pT[q] + 1)
    j = next_at_or_after(pm[q], start, hm_, ht_)
    jj = np.maximum(j, 0)
    ok = (j >= 0) & (ht_[jj] <= np.minimum(ht_[r] + gap, pT[q] + 182 * DAY))
    cross = np.full(len(P), NEVER, np.int64)
    np.minimum.at(cross, q[ok], ht_[jj[ok]])
    put("lab_k_ext", np.minimum(C["lab_k_rec"].to_numpy()[P], cross), NEVER)
    ext = bp_rule(pm, pT - 14 * DAY + 1, pT + 182 * DAY, zeros + EXTRACT, K, Hm, valid_from=pT + 1)
    put("lab_h_ext", ext["comp_h"], NEVER)
    # facts used only to describe or measure
    first_home = group_min(Hm["m"].to_numpy(), run.n, Hm["a"].to_numpy())
    C["cuff_before"] = first_home[m] <= T
    C["member_id"] = run.ids[m]
    C["half"] = ist_half(T)
    C["year"] = ist_year(T)
    m0, m1 = ist_month(T), ist_month(T + 182 * DAY)
    sbp, dbp = run.monthly["sbp"], run.monthly["dbp"]
    with np.errstate(invalid="ignore"):
        unc = (sbp >= 140) | (dbp >= 90)
        ctrl = (sbp < 140) & (dbp < 90)
    cs = np.concatenate([np.zeros((run.n, 1), np.int64), np.cumsum(unc, axis=1)], axis=1)
    C["true_unc_index"] = unc[m, m0]
    C["true_ctrl_index"] = ctrl[m, m0]
    C["true_any_unc_window"] = (cs[m, m1 + 1] - cs[m, m0 + 1]) > 0
    C["true_loss"] = C["true_ctrl_index"] & C["true_any_unc_window"]
    # Variant for the report: only window months lying fully inside (T, T + 182 days], i.e. without the
    # month containing T + 182 days (which runs up to about 30 days past the label window).
    C["true_any_unc_window_inner"] = (cs[m, m1] - cs[m, m0 + 1]) > 0
    C["true_loss_inner"] = C["true_ctrl_index"] & C["true_any_unc_window_inner"]
    C["true_bp_treated"] = run.T["htn_treat_at"][m] <= T
    C["monthly_on_treatment"] = run.monthly["on_treatment"][m, m0]
    print(f"seed {run.seed}: hypertension base in {time.time() - t0:.0f}s ({len(P):,d} pooled candidates)", flush=True)
    return C


HTN_REASONS = {"a": "at-risk: index reading 140/90 or more", "b": "at-risk: 90-day kiosk mean 140/90 or more",
               "c": "at-risk: rule completed in the 90 days before T",
               "ck": "at-risk: kiosk rule completed in the 90 days before T",
               "C": "at-risk: 90-day home session mean 135/85 or more"}
CONSTRUCT_CHECKS = {"draft": ("c",), "A": ("a",), "B": ("a", "b", "c"), "C": ("a", "b", "c", "C"),
                    "opt2_kiosk": ("ck",), "opt2_none": ()}
CONSTRUCT_NAMES = {"draft": "first draft (rule not completed in the 90 days before T)",
                   "A": "variant A (index reading below 140/90)", "B": "variant B (recommended)",
                   "C": "variant C (B plus home mean)", "opt2_kiosk": "option 2, kiosk-only exclusion",
                   "opt2_none": "option 2, no exclusion"}


def htn_run(run: Run, C: pd.DataFrame, construct="B", setting="rec", d20="a", kiosk_only=False, lists="2.1",
            d4c=False, label_setting=None) -> pd.DataFrame:
    """Apply one option set to every candidate kiosk reading (design 4.1 to 4.3, section 5)."""
    n = len(C)
    m, T = C["m"].to_numpy(), C["T"].to_numpy()
    left = run.M["left"].to_numpy()[m]
    status = np.full(n, "labelled", dtype=object)
    incl = C["incl"].to_numpy()
    status[~incl] = "not_included"
    code_t = C["code_t" if lists == "2.1" else "code_t_draft"].to_numpy()
    disp_t = C["any_t"].to_numpy() if lists == "draft" else C["multi_t" if d4c else "core_t"].to_numpy()
    diag = np.minimum.reduce([code_t, C["text_t"].to_numpy(), disp_t]) <= T
    alive = incl.copy()
    status[alive & ~diag] = "at-risk: not diagnosed"
    alive &= diag
    treated = C["treated"].to_numpy()
    status[alive & ~treated] = "at-risk: no BP dispensing in the 180 days before T"
    alive &= treated
    with np.errstate(invalid="ignore"):
        checks = {
            "a": C["high"].to_numpy(),
            "b": (C["k_msbp"].to_numpy() >= 140) | (C["k_mdbp"].to_numpy() >= 90),
            "c": (C[f"chk_k_{setting}"].to_numpy() < NEVER) | (C[f"chk_h_{setting}"].to_numpy() < NEVER),
            "ck": C[f"chk_k_{setting}"].to_numpy() < NEVER,
            "C": (C["h_n"].to_numpy() > 0) & ((C["h_msbp"].to_numpy() >= 135) | (C["h_mdbp"].to_numpy() >= 85)),
        }
    reached_c = np.zeros(n, bool)
    for c in CONSTRUCT_CHECKS[construct]:
        if c in ("c", "ck"):
            reached_c = alive.copy()
        hit = alive & checks[c].astype(bool)
        status[hit] = HTN_REASONS[c]
        alive &= ~hit
    ls = label_setting or setting
    comp_k = C[f"lab_k_{ls}"].to_numpy()
    comp_t = comp_k if kiosk_only else np.minimum(comp_k, C[f"lab_h_{ls}"].to_numpy())
    pos = comp_t < NEVER
    end = T + 182 * DAY
    past = end > EXTRACT
    leaver = left < end
    if d20 == "a":
        # a leaver keeps label 1 only if the rule was completed before leaving (design 4.3)
        pos = pos & (~leaver | (comp_t < left))
        d_ext, d_left = alive & past, alive & ~past & leaver & ~pos
    elif d20 == "b":
        d_ext, d_left = alive & past & ~pos, alive & ~past & leaver & ~pos
    else:
        d_ext, d_left = alive & past, alive & ~past & leaver
    status[d_ext] = "drop:window ends after the extract"
    status[d_left] = "drop:left before the window ended, no outcome"
    alive &= ~(d_ext | d_left)
    out = pd.DataFrame({"status": status, "label": np.where(alive, pos.astype(int), -1), "comp_t": comp_t,
                        "comp_route": np.where(comp_k <= comp_t, "kiosk", "home")}, index=C.index)
    out["sampled"] = one_per_period(C["member_id"].to_numpy(), T, C["half"].to_numpy(), alive)
    out["past_extract_pos"] = alive & pos & past
    out["leaver_pos"] = alive & pos & leaver & ~past
    out["reached_c"] = reached_c
    return out


# ------------------------------------------------------------------ every option set, per run

def dm_options() -> dict:
    opts = {"rec": DM_REC, "draft": DM_DRAFT}
    for dating in ("first", "confirm"):
        for H in (365, 395, 425, 455, 485):
            opts[f"{dating}_{H}"] = {**DM_REC, "dating": dating, "H": H}
    for g1 in (180, 455, None):
        opts[f"g1_{g1}"] = {**DM_REC, "g1": g1, "L": max(455, g1 or 0)}
    for g4 in (180, None):
        opts[f"g4_{g4}"] = {**DM_REC, "g4": g4}
    opts["no_between"] = {**DM_REC, "between": False}
    opts["r4_draft"] = {**DM_REC, "r4": "draft"}
    opts["d5_no"] = {**DM_REC, "d5": False}
    opts["r3_after"] = {**DM_REC, "r3": "after"}
    for d13 in "bcde":
        opts[f"d13_{d13}"] = {**DM_REC, "d13": d13}
    for L in (365, 425, "e"):
        opts[f"L_{L}"] = {**DM_REC, "L": L}
    for d20 in "abc":
        for H in (365, 395, 425, 455):
            opts[f"d20{d20}_{H}"] = {**DM_REC, "d20": d20, "H": H}
    opts["lists_draft"] = {**DM_REC, "lists": "draft", "d4a": False}
    opts["d14_b"] = {**DM_REC, "d14": "b"}
    return opts


DM_OPTS = dm_options()


@dataclass
class Result:
    seed: int
    run: Run
    X: pd.DataFrame
    dm: dict
    C: pd.DataFrame
    ht: dict
    C2: pd.DataFrame
    ht2: dict


def analyse(paths: RunPaths) -> Result:
    run = prepare(paths)
    t0 = time.time()
    has = np.zeros(run.n, bool)
    for df in (run.L, run.D, run.R, run.TRX, run.KB, run.HB, run.KW):
        has[df["m"].to_numpy()] = True
    run.extra["has_record"] = has
    run.extra["with_records"] = int(has.sum())
    X = dm_base(run)
    dm = {name: dm_run(run, X, p) for name, p in DM_OPTS.items()}
    C = htn_base(run, run.KB, run.HB)
    ht = {}
    for con in CONSTRUCT_CHECKS:
        for d20 in "abc":
            ht[f"{con}_{d20}"] = htn_run(run, C, construct=con, d20=d20)
    ht["rec"] = ht["B_a"]
    ht["kiosk_only"] = htn_run(run, C, kiosk_only=True)
    ht["manual_in"] = htn_run(run, C, setting="manual_in")
    ht["readings"] = htn_run(run, C, setting="readings")
    ht["ext"] = htn_run(run, C, label_setting="ext")
    ht["draft"] = htn_run(run, C, construct="draft", lists="draft", d20="b")
    ht["d4c_yes"] = htn_run(run, C, d4c=True)
    rep = run.extra["repaired"]
    K2 = pd.concat([run.KB, rep["kiosk"]], ignore_index=True).sort_values(["m", "t"]).reset_index(drop=True)
    H2 = pd.concat([run.HB, rep["home"].assign(device_id="")], ignore_index=True).sort_values(["m", "t"]).reset_index(drop=True)
    C2 = htn_base(run, K2, H2)
    ht2 = {"rec": htn_run(run, C2)}
    print(f"seed {run.seed}: option sets applied in {time.time() - t0:.0f}s", flush=True)
    return Result(run.seed, run, X, dm, C, ht, C2, ht2)


# ------------------------------------------------------------------ shared measures

def groups_of(R: list):
    """(label, runs) for each seed, then all runs pooled."""
    for r in R:
        yield str(r.seed), [r]
    yield "pooled", R


def cat(R: list, f) -> pd.DataFrame:
    """Concatenate one frame per run (from f(result)), with a seed column."""
    return pd.concat([f(r).assign(seed=r.seed) for r in R], ignore_index=True)


def dm_frame(r: Result, name: str, H: int | None = None) -> pd.DataFrame:
    """Index dates of one diabetes option set with the truth group of each (measuring only)."""
    X, o = r.X, r.dm[name]
    p = DM_OPTS[name]
    H = (H or p["H"]) * DAY
    T, on = X["T"].to_numpy(), X["true_onset"].to_numpy()
    grp = np.where(on >= NEVER, "D", np.where(on <= T, "B", np.where(on <= T + H, "A", "C")))
    vis = (X["last_diab_t"].to_numpy() >= 0) | (X["e_dmany"].to_numpy() <= T) | (X["e2"].to_numpy() <= T)
    sub = np.where(grp == "B", np.where(vis, "B1", np.where(X["dm_known_at_join"].to_numpy(), "B2", "B3")), grp)
    m = X["m"].to_numpy()
    df = pd.DataFrame({"m": m, "member_id": X["member_id"].to_numpy(), "T": T, "true_onset": on, "grp": grp,
                       "sub": sub, "age": X["age"].to_numpy(), "sex": r.run.M["sex"].to_numpy()[m],
                       "year": X["year"].to_numpy(), "known": X["dm_known_at_join"].to_numpy()})
    for c in o.columns:
        df[c] = o[c].to_numpy()
    df["H"] = H
    df["left"] = r.run.M["left"].to_numpy()[m]
    return df


def age_band(age):
    out = np.full(len(age), "", dtype=object)
    for lo, hi, name in AGE_BANDS:
        out[(age >= lo) & (age < hi)] = name
    return out


def per20k(events_per_member: np.ndarray, n_runs: int):
    """Events per 20,000 members with a 95% interval from the spread between members (members are
    independent; several events of one member are not)."""
    x = np.asarray(events_per_member, float)
    mean, sd = x.mean(), x.std(ddof=1)
    half = 1.959964 * sd / np.sqrt(len(x))
    return N_MEMBERS * mean, N_MEMBERS * (mean - half), N_MEMBERS * (mean + half)


def events_by_member(R: list, frames: list, pos_col="label") -> np.ndarray:
    """Per member (every member of every run, zeros included): events in the sampled cohort."""
    out = []
    for r, f in zip(R, frames):
        e = np.bincount(f.loc[f["sampled"] & (f[pos_col] == 1), "m"].to_numpy(), minlength=r.run.n)
        out.append(e)
    return np.concatenate(out)


def auroc(score, y) -> float:
    score, y = np.asarray(score, float), np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = pd.Series(score).rank().to_numpy()
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def latest_at(rows: pd.DataFrame, qm, qT, value_col="value"):
    """The value of the row with the latest available time at or before T (rows sorted by m, a)."""
    j = last_at_or_before(qm, qT, rows["m"].to_numpy(), rows["a"].to_numpy())
    return np.where(j >= 0, rows[value_col].to_numpy()[np.maximum(j, 0)], np.nan)


def bmi_at(run: Run, qm, qT):
    kw = run.KW
    w = latest_at(kw[kw["measure"] == "weight_kg"].reset_index(drop=True), qm, qT)
    h = latest_at(kw[kw["measure"] == "height_cm"].reset_index(drop=True), qm, qT)
    return w / (h / 100) ** 2


def prediabetic_at(run: Run, qm, qT):
    """The most recently released HbA1c and fasting glucose at T: is either in the prediabetic range?"""
    La = run.extra.get("L_by_a")
    if La is None:
        La = run.extra["L_by_a"] = run.L.sort_values(["m", "a"]).reset_index(drop=True)
    h = latest_at(La[La["loinc"] == HBA].reset_index(drop=True), qm, qT)
    f = latest_at(La[La["loinc"] == FPG].reset_index(drop=True), qm, qT)
    return ((h >= HBA_PRE) & (h < HBA_DM)) | ((f >= FPG_PRE) & (f < FPG_DM))


def sampled(df):
    return df[df["sampled"]]


def quality_row(s: pd.DataFrame) -> dict:
    """Truth-group counts and the section 7.2 measures for one sampled diabetes cohort."""
    y = s["label"].to_numpy() == 1
    g, sub = s["grp"].to_numpy(), s["sub"].to_numpy()
    n1, n0 = int(y.sum()), int((~y).sum())
    A = int((y & (g == "A")).sum())
    B = int((y & (g == "B")).sum())
    inc_den = int((g == "A").sum())
    case_den = int(((g == "A") | (g == "B")).sum())
    # Group C split by how far the true onset falls after the window's end. The truth onset is the
    # first month a 3-month trailing average crosses the threshold (synth/body.py), so it lags the
    # measured values the label sees; "near" (at most C_LAG_DAYS after T + H) fits that lag, "later"
    # does not.
    after = s["true_onset"].to_numpy() - (s["T"].to_numpy() + s["H"].to_numpy())
    C = int((y & (g == "C")).sum())
    C_near = int((y & (g == "C") & (after <= C_LAG_DAYS * DAY)).sum())
    return dict(n=len(s), n1=n1, A=A, B1=int((y & (sub == "B1")).sum()), B2=int((y & (sub == "B2")).sum()),
                B3=int((y & (sub == "B3")).sum()), C=C, C_near=C_near, C_later=C - C_near,
                D=int((y & (g == "D")).sum()),
                inc_ppv=f_share(A, n1), case_ppv=f_share(A + B, n1), inc_ppv_lag=f_share(A + C_near, n1),
                inc_sens=f_sens(int((y & (g == "A")).sum()), inc_den),
                case_sens=f_sens(int((y & ((g == "A") | (g == "B"))).sum()), case_den),
                inc_npv=f_share(int((~y & (g != "A")).sum()), n0),
                case_npv=f_share(int((~y & ((g == "C") | (g == "D"))).sum()), n0),
                rate=f_share(n1, len(s)))


DM_STEPS = ["drop:known diabetic at joining, found later", "drop:onset before the index, reported after it",
            "drop:window ends after the extract", "drop:left before the window ended, no outcome",
            "drop:unknown, confirmation cut off"]
EXCL_NAMES = {1: "item 1, known diabetes (code or text)", 2: "item 2, glucose-lowering drug or diabetes supply",
              3: "item 3, phenotype already met at T", 4: "item 4, diabetic-range result in the lookback",
              5: "item 5, type 1, gestational or steroid-induced"}


# ------------------------------------------------------------------ the evidence keys (one function each)

def seed_role(seed: int, main_seed: int) -> str:
    if seed == main_seed:
        return "the export named on the command line (raw and canonical folders)"
    if seed in REVIEWER_SEEDS:
        return "a reviewers' seed"
    if seed == FRESH_SEED:
        return "the fresh seed named in the script"
    return "an extra seed"


def seeds_text(R) -> str:
    return ", ".join(str(r.seed) for r in R)


def k_runs(R, main_seed) -> str:
    rows = []
    for r in R:
        c = r.run.counts
        rows.append([r.seed, seed_role(r.seed, main_seed), f_int(r.run.n), f_int(r.run.extra["with_records"]),
                     f_int(c["lab_results"]), f_int(c["vitals"]), f_int(c["prescriptions"]), f_int(c["diagnoses"]),
                     r.run.problems])
    rows.append(["pooled", "counts added", f_int(sum(r.run.n for r in R)),
                 f_int(sum(r.run.extra["with_records"] for r in R)),
                 *[f_int(sum(r.run.counts[t] for r in R)) for t in ("lab_results", "vitals", "prescriptions", "diagnoses")],
                 sum(r.run.problems for r in R)])
    return (md_table(["Seed", "Role", "Members", "Members with a record", "lab_results rows", "vitals rows",
                      "prescriptions rows", "diagnoses rows", "validate() problems"], rows)
            + "\n\nEach run was generated by `make_synthetic.py` with 20,000 members and seed S and adapted by `run_adapter.py`; "
              "a run's seed is confirmed by regenerating its members and matching the truth file.\n\n"
              "**Rule sets used throughout.** RECOMMENDED: every decision's recommended option (D1 check-up rule and "
              "all-version index time; D2 H = 395 days; D3 L = 455 days; D4 2.1 lists with D4a yes, D4b no, D4c no; "
              "D5 yes; D6 rule-4 classes; D7 180 days; D8 manual home readings left out; D9 kiosk index, one per Indian "
              "half-year; D10 age 21; D11 diabetes dated at the first event, hypertension at completion; D12 90-day "
              "gaps with the in-between clause and rule 4 at 30 to 90 days; D13 (a); D14 (a); D15 anchored sessions; "
              "D16 variant B; D19 adapter as is; D20 (a)). DRAFT: the first draft of step 4a (onset per index date from "
              "results after T, no maximum gap and no in-between clause, rule 4 'any two glucose-lowering dispensings "
              "30 days apart, at least one not metformin', D3 365 days, H = 425 days, no cut-off drop, positives kept "
              "past the extract and for leavers (D20 b), codes E11 and I10 only with every C02, C03, C07, C08 and C09 "
              "class counting alone, no joining rule, hypertension at-risk check 'rule not completed in the 90 days "
              "before T'). Unless a table says otherwise, a diabetes figure uses the RECOMMENDED set and the final "
              "cohort (after one-per-year sampling by the hash key of section 2). Proportions are printed as "
              "share (Wilson 95% interval).")


def _cnt(rs, f):
    """(index dates, members) over runs, where f(result) gives (mask, member codes) for that run."""
    n = mem = 0
    for r in rs:
        mask, m = f(r)
        mask = np.asarray(mask, bool)
        n += int(mask.sum())
        mem += len(np.unique(np.asarray(m)[mask]))
    return n, mem


def _cell(nm):
    return f"{f_int(nm[0])} ({f_int(nm[1])})"


def k_dm_flow(R) -> str:
    groups = list(groups_of(R))
    steps = []

    def row(name, f, members=True):
        vals = [_cnt(rs, f) for _, rs in groups]
        steps.append([name] + [(_cell(v) if members else f_int(v[0])) for v in vals])

    def st(name):
        return lambda r: (r.dm["rec"]["status"].to_numpy() == name, r.X["m"].to_numpy())

    row("1. Members with at least one record", lambda r: (np.ones(r.run.n, bool) & r.run.extra["has_record"],
                                                         np.arange(r.run.n)))
    row("2. Candidate check-ups (D1), all members", lambda r: (np.ones(len(r.X), bool), r.X["m"].to_numpy()))
    row("3. Dropped: not aged 21 or over, or not enrolled, at T", st("not_included"))
    row("3. Dropped: minimum history (D13 a: none)", st("history"))
    row("After steps 1 to 3", lambda r: (r.X["incl"].to_numpy(), r.X["m"].to_numpy()))
    for k in range(1, 6):
        row(f"4. Excluded, first reason {EXCL_NAMES[k]}", st(f"excluded:{k}"))
    row("4. Index dates with more than one reason (any position)",
        lambda r: (r.dm["rec"]["n_reasons"].to_numpy() > 1, r.X["m"].to_numpy()))
    row("4. Item 3 with no other reason",
        lambda r: (r.dm["rec"]["r3"].to_numpy() & (r.dm["rec"]["n_reasons"].to_numpy() == 1), r.X["m"].to_numpy()))
    row("After step 4 (at risk)", lambda r: (r.X["incl"].to_numpy() & ~r.dm["rec"]["status"].str.startswith("excluded").to_numpy(),
                                            r.X["m"].to_numpy()))
    for s in DM_STEPS:
        row(f"5. {s.replace('drop:', 'Dropped: ')}", st(s))
    row("After step 5 (labelled)", st("labelled"))
    row("6. After one-per-year sampling", lambda r: (r.dm["rec"]["sampled"].to_numpy(), r.X["m"].to_numpy()))
    row("7. Label 1", lambda r: (r.dm["rec"]["sampled"].to_numpy() & (r.dm["rec"]["label"].to_numpy() == 1), r.X["m"].to_numpy()))
    row("7. Label 0", lambda r: (r.dm["rec"]["sampled"].to_numpy() & (r.dm["rec"]["label"].to_numpy() == 0), r.X["m"].to_numpy()))
    row("7. Flagged labels (D13: a later known-case mention starts a rule-3 label)",
        lambda r: (r.dm["rec"]["sampled"].to_numpy() & r.dm["rec"]["flagged"].to_numpy(), r.X["m"].to_numpy()))
    return ("Diabetes cohort flow, RECOMMENDED set. Each cell: index dates (members); members are counted per run "
            "and added. Section 5 step numbers (inclusion, step 3, is checked at each candidate's T); a row starting 'Dropped' or 'Excluded' counts the index dates "
            "removed there, under the first reason that applies.\n\n"
            + md_table(["Step"] + [g for g, _ in groups], steps))


def k_dm_checkup_days(R) -> str:
    rows = []
    for g, rs in groups_of(R):
        days = pd.concat([r.run.extra["days"] for r in rs])
        by_n = [int((days["n_tests"] == k).sum()) for k in (1, 2, 3, 4)]
        three = days["n_tests"] >= 3
        true = days["true_checkup"]
        ident = days["d1"]
        care_days = 0
        for r in rs:
            cr = r.run.extra["care_reasons"]
            cr = cr[cr["reason"] == "checkup"]
            care_days += len(pd.unique(pd.Series(list(zip(cr["m"], ist_day(cr["collected_s"].to_numpy()))))))
        rows.append([g, *[f_int(x) for x in by_n], f_int(three.sum()), f_int((three & ~days["has_glu"]).sum()),
                     f_int((three & ~days["has_non"]).sum()), f_int(care_days), f_int(true.sum()),
                     f_share(int((true & ident).sum()), int(true.sum())),
                     f_int((true & ~ident & (days["n_tests"] < 3)).sum()),
                     f_int((ident & days["true_repeat"] & ~true).sum()),
                     f_int(three.sum()), f_int(ident.sum())])
    return ("Lab sampling days (member by Indian calendar day of collection, rows visible by the extract). "
            "True check-up days come from the care layer's lab reason 'checkup' (re-simulated, linked through the "
            "answer key's source rows).\n\n"
            + md_table(["Seed", "Days with 1 test", "2 tests", "3 tests", "4 tests", "Days with 3 or more tests",
                        "of these lacking a glucose test", "lacking a non-glucose test",
                        "Care-layer check-up days", "True check-up days with a visible row",
                        "Share identified by D1", "True check-up days missed with fewer than 3 tests",
                        "Repeat or confirmation days identified as check-ups",
                        "Check-ups under '3 or more tests' alone", "Check-ups under the full D1 rule"], rows))


def k_dm_index_time(R) -> str:
    rows = []
    for g, rs in groups_of(R):
        X = pd.concat([r.X for r in rs])
        h_all = (X["T_all"] - X["coll"]) / 3600
        h_first = (X["T_first"] - X["coll"]) / 3600
        n = len(X)
        amend = (~X["last_is_first"]) & (X["T_all"] > X["T_first"])
        held = X["last_held"]
        diff = X["T_all"] != X["T_first"]
        kept = pd.concat([r.X[r.X["incl"].to_numpy() & ~r.dm["rec"]["status"].str.startswith("excluded").to_numpy()]
                          for r in rs])
        rows.append([g, f_int(n), f_q(h_all, (0.5, 0.9, 0.99, 1.0), 0), f_q(h_first, (0.5, 0.9, 0.99, 1.0), 0),
                     f"{f_int(amend.sum())} ({f_plain_share(int(amend.sum()), n)})",
                     f"{f_int(held.sum())} ({f_plain_share(int(held.sum()), n)})",
                     f_int(diff.sum()), f_num(((X["T_all"] - X["T_first"]) / DAY).max(), 1),
                     f_int(X["own_final_hidden"].sum()), f_int(X["own_final_hidden_first"].sum()),
                     f_int(kept["own_final_hidden"].sum())])
    return ("Identified check-ups (D1). Hours from the day's earliest collection to T under (i) the D1 index time "
            "(latest available time over every version visible by the extract) and (ii) first versions only, as "
            "median, p90, p99, max.\n\n"
            + md_table(["Seed", "Check-ups", "T minus collection, hours (i)", "(ii)",
                        "T moved later by an amendment: count (share)", "by a month-held glucose: count (share)",
                        "Check-ups whose T differs between (i) and (ii)", "Largest difference, days",
                        "Own final diabetic-range value hidden at T (i)", "hidden at T (ii)",
                        "Among index dates kept after exclusions (i), expected 0"], rows))


def k_dm_next_checkup_gap(R) -> str:
    rows, rows2 = [], []
    for g, rs in groups_of(R):
        parts = []
        gaps = []
        for r in rs:
            st = r.dm["rec"]["status"]
            keep = r.X["incl"].to_numpy() & ~st.str.startswith("excluded").to_numpy()
            parts.append(r.X[keep])
            X = r.X
            same = X["m"].to_numpy()[1:] == X["m"].to_numpy()[:-1]
            gaps.append(((X["coll"].to_numpy()[1:] - X["coll"].to_numpy()[:-1]) / DAY)[same])
        Y = pd.concat(parts)
        has = Y["next_coll"] < NEVER
        d = ((Y["next_coll"] - Y["T"]) / DAY).where(has)
        n = len(Y)
        rows.append([g, f_int(n)] + [f_plain_share(int((has & (d <= h)).sum()), n) for h in (365, 395, 425, 455)]
                    + [f_num(d[has].quantile(0.99), 0), f_num(d[has].max(), 0), f_plain_share(int((~has).sum()), n)])
        gg = np.concatenate(gaps)
        rows2.append([g, f_int(len(gg)), f_q(gg, (0.0, 0.01, 0.5, 0.99, 1.0), 0)])
    return ("Index dates after the exclusions (RECOMMENDED): days from T to the next attended check-up's earliest "
            "collection. A share counts index dates whose next check-up falls within that many days, over all index "
            "dates (those with no later check-up included in the denominator).\n\n"
            + md_table(["Seed", "Index dates", "Within 365 days", "395", "425", "455", "p99, days", "max, days",
                        "No later check-up while enrolled"], rows)
            + "\n\nDays between consecutive attended check-ups of a member (collection days): min, p1, median, p99, max.\n\n"
            + md_table(["Seed", "Gaps", "Days"], rows2))


def k_dm_dating_horizon(R) -> str:
    out = []
    for g, rs in groups_of(R):
        base = None
        rows = []
        for dating in ("first", "confirm"):
            for H in (365, 395, 425, 455, 485):
                name = f"{dating}_{H}"
                f = pd.concat([dm_frame(r, name) for r in rs])
                s = sampled(f)
                q = quality_row(s)
                pos = s[s["label"] == 1]
                A = pos[pos["grp"] == "A"]
                delay = (A["onset_t"] - A["true_onset"]) / DAY
                n1 = q["n1"]
                if dating == "first" and H == 395:
                    base = n1
                rows.append([("first event" if dating == "first" else "confirmation"), H,
                             f_int((f["status"] == "labelled").sum()), f_int(len(s)),
                             f_int(sum(sampled(dm_frame(r, name))["m"].nunique() for r in rs)), f_int(n1),
                             f_int(sum(sampled(dm_frame(r, name)).query("label == 1")["m"].nunique() for r in rs)),
                             q["rate"], q["inc_ppv"], q["case_ppv"], q["inc_sens"], q["case_sens"],
                             f_q(delay, (0.5,), 0) + " (" + f_q(delay, (0.25, 0.75), 0) + ")",
                             f_int((f["status"] == "drop:unknown, confirmation cut off").sum()) if dating == "first" else "not used",
                             n1])
        for row in rows:
            row[-1] = f_num(row[-1] / base, 2) if (row[0] == "first event" and base) else "not used"
        out.append(f"Seed {g}:\n\n" + md_table(
            ["Dating", "H, days", "Kept after follow-up", "After sampling", "Members after sampling", "Label 1",
             "Members with a positive", "Label rate", "Incident PPV", "Case PPV", "Incident sensitivity",
             "Case sensitivity", "Days from true onset to labelled onset, group A (median (quartiles))",
             "'Unknown: confirmation cut off' drops", "Positives over positives at 395 (first event)"], rows, tag=g))
    return ("Diabetes dating (D11) and window (D2), every other choice RECOMMENDED. Measures on the final cohort; "
            "definitions in `dm_truth_groups` (group A: true onset in (T, T + H]). Sensitivity is measured within "
            "each row's own final cohort and window, so its denominator (the number after 'of') differs between "
            "rows.\n\n" + "\n\n".join(out))


def _pairs_rule1_all(run: Run) -> np.ndarray:
    fin = run.L[run.L["final"] & run.L["diab"] & (run.L["loinc"] == HBA)][["m", "t"]]
    pr = fin.merge(fin, on="m", suffixes=("", "2"))
    gap = (pr["t2"] - pr["t"]).to_numpy()
    return gap[gap >= 14 * DAY] / DAY


def k_dm_pair_gaps(R) -> str:
    rows, rows2 = [], []
    for g, rs in groups_of(R):
        for name, label in (("rec", "RECOMMENDED"), ("draft", "DRAFT")):
            pos = pd.concat([sampled(dm_frame(r, name)).query("label == 1") for r in rs])
            for rule in (1, 2, 3, 4):
                p_ = pos[pos["rule"] == rule]
                gap = (p_["conf_t"] - p_["onset_t"]) / DAY
                rows.append([g, label, rule, f_int(len(p_)), f_q(gap, (0.5, 0.9, 1.0), 0)])
        gaps = np.concatenate([_pairs_rule1_all(r.run) for r in rs])
        rows2.append([g, f_int(len(gaps)), f_q(gaps, (0.0, 0.25, 0.5, 0.75, 0.9, 1.0), 0)])
    return ("Positives in the final cohort by the rule that set onset: count and days from onset_time to "
            "confirmed_time (median, p90, max).\n\n"
            + md_table(["Seed", "Rule set", "Rule", "Positives", "Days onset to confirmation"], rows)
            + "\n\nEvery pair of HbA1c results of 6.5% or more at least 14 days apart (final versions visible by the "
              "extract, no upper limit, no in-between clause): gap in days, min, q1, median, q3, p90, max.\n\n"
            + md_table(["Seed", "Pairs", "Gap, days"], rows2))


def k_dm_gap_options(R) -> str:
    opts = [("rec", "rule 1 at 90 days (recommended)"), ("g1_180", "rule 1 at 180 days (L = 455)"),
            ("g1_455", "rule 1 at 455 days (L = 455)"), ("g1_None", "rule 1 no limit (L = 455)"),
            ("g4_180", "rule 4 at 30 to 180 days"), ("g4_None", "rule 4 no upper limit")]
    rows = []
    for g, rs in groups_of(R):
        for name, label in opts:
            f = pd.concat([dm_frame(r, name) for r in rs])
            pos = sampled(f).query("label == 1")
            rows.append([g, label] + [f_int((pos["rule"] == k).sum()) for k in (1, 2, 3, 4)] + [f_int(len(pos)),
                        f_int((f["status"] == "drop:onset before the index, reported after it").sum()),
                        f_int((f["status"] == "drop:unknown, confirmation cut off").sum())])
    out = ("(a) Positives in the final cohort by onset rule under each maximum gap (every other choice "
           "RECOMMENDED; L = max(455, gap)). Straddling pairs (first event before T, confirmation after) are "
           "the 'onset before the index' drops.\n\n"
           + md_table(["Seed", "Option", "Rule 1", "Rule 2", "Rule 3", "Rule 4", "Total",
                       "'Onset before the index, reported after it' drops", "'Unknown: confirmation cut off' drops"], rows))
    bands = [(14, 90, "14 to 90"), (91, 180, "91 to 180"), (181, 455, "181 to 455"), (456, 10**6, "over 455")]
    rows = []
    for g, rs in groups_of(R):
        pos = pd.concat([sampled(dm_frame(r, "g1_None")).query("label == 1 and rule == 1") for r in rs])
        gap = ((pos["conf_t"] - pos["onset_t"]) / DAY).to_numpy()
        early = (pos["true_onset"] < NEVER) & ((pos["true_onset"] - pos["onset_t"]) > 180 * DAY)
        for lo, hi, name in bands:
            b = (gap >= lo) & (gap < hi + 1)
            sub = pos[b]
            rows.append([g, name, f_int(b.sum()), f_plain_share(int((sub["grp"] == "D").sum()), int(b.sum())),
                         f_plain_share(int(early[b].sum()), int(b.sum()))]
                        + [f_int((sub["grp"] == k).sum()) for k in "ABCD"])
    out += ("\n\n(b) Rule-1 pairs that set a positive's onset, under rule 1 with no limit, by gap band (days).\n\n"
            + md_table(["Seed", "Gap band", "Positives", "Share never truly diabetic",
                        "Share with labelled onset over 180 days before true onset", "A", "B", "C", "D"], rows))
    rows = []
    for g, rs in groups_of(R):
        n_pairs = 0
        removed = removed_s = 0
        for r in rs:
            L = r.run.L
            fin = L[L["final"] & (L["loinc"] == HBA)][["m", "t", "diab"]]
            ab = fin[fin["diab"]]
            pr = ab.merge(ab, on="m", suffixes=("", "2"))
            pr = pr[(pr["t2"] - pr["t"] >= 14 * DAY) & (pr["t2"] - pr["t"] <= 90 * DAY)]
            nor = fin[~fin["diab"]]
            x = pr.reset_index().merge(nor[["m", "t"]].rename(columns={"t": "tn"}), on="m")
            x = x[(x["tn"] > x["t"]) & (x["tn"] < x["t2"])]
            n_pairs += x["index"].nunique()
            a, b = r.dm["no_between"], r.dm["rec"]
            removed += int(((a["label"] == 1) & (b["label"] != 1)).sum())
            removed_s += int((sampled(a)["label"] == 1).sum() - (sampled(b)["label"] == 1).sum())
        rows.append([g, f_int(n_pairs), f_int(removed), f_int(removed_s)])
    out += ("\n\n(c) Rule-1 pairs 14 to 90 days apart with an HbA1c below 6.5% collected strictly between them, and "
            "the positives the in-between clause removes (index dates labelled 1 without the clause but not with it, "
            "before sampling; and the change in final-cohort positives).\n\n"
            + md_table(["Seed", "Pairs with a lower HbA1c between", "Positives removed (before sampling)",
                        "Change in final-cohort positives"], rows))
    rows = []
    for g, rs in groups_of(R):
        alone = total = 0
        for r in rs:
            f = dm_frame(r, "rec")
            pos = sampled(f).query("label == 1")
            st = member_starts(r.run, DM_REC)
            st = st[st["rule"] <= 3].sort_values(["g", "first_t"])
            j = next_at_or_after(pos["m"].to_numpy(), pos["T"].to_numpy() + 1, st["g"].to_numpy(), st["first_t"].to_numpy())
            has = (j >= 0) & (st["first_t"].to_numpy()[np.maximum(j, 0)] <= pos["T"].to_numpy() + pos["H"].to_numpy())
            alone += int((~has).sum())
            total += len(pos)
        rows.append([g, f_int(total), f_int(alone)])
    out += ("\n\n(d) Positives in the final cohort resting on rule 4 alone (no rule 1 to 3 pair has its first event "
            "in the window).\n\n" + md_table(["Seed", "Positives", "Resting on rule 4 alone"], rows))
    rows = []
    for g, rs in groups_of(R):
        a = sum(int((sampled(r.dm["r4_draft"])["label"] == 1).sum()) for r in rs)
        b = sum(int((sampled(r.dm["rec"])["label"] == 1).sum()) for r in rs)
        diff = sum(int(((r.dm["r4_draft"]["label"] >= 0) & (r.dm["rec"]["label"] >= 0)
                        & (r.dm["r4_draft"]["label"] != r.dm["rec"]["label"])).sum()) for r in rs)
        rows.append([g, f_int(a), f_int(b), f_int(diff)])
    out += ("\n\n(e) Drafted rule 4 (any A10 pair with at least one line not metformin) against the D6 list "
            "(expected identical).\n\n"
            + md_table(["Seed", "Final-cohort positives, drafted rule 4", "with the D6 list",
                        "Index dates labelled under both whose label differs"], rows))
    return out


def late_kind(run: Run, eid: int, T: int) -> str:
    """Why a qualifying event collected at or before T could not be seen at T."""
    if eid < 10_000_000:
        L = run.L
        sample = L["sample"].to_numpy()[eid]
        v = L[L["sample"] == sample]
        vis = v[v["a"] <= T]
        if not len(vis):
            return "month-held glucose" if bool(v["held"].iloc[0]) else "late first report"
        return "amendment of an earlier sample" if not bool(vis["diab"].iloc[-1]) else "other"
    if eid < 20_000_000:
        row = run.D[run.D["eid"] == eid]
        return "late first report (note closed after T)" if int(row["a"].iloc[0]) > T else "other"
    return "other"


def k_dm_member_onset_check(R) -> str:
    rows, listing, rows2 = [], [], []
    for g, rs in groups_of(R):
        n_draft = n_draft_s = n_rec = 0
        kinds = {}
        joins = 0
        for r in rs:
            ph = phenotype(member_starts(r.run, DM_DRAFT), r.run.n, "first")
            f = dm_frame(r, "draft")
            lab = f["status"] == "labelled"
            early = lab & (ph["onset_t"][f["m"].to_numpy()] <= f["T"].to_numpy())
            n_draft += int(early.sum())
            n_draft_s += int((early & f["sampled"]).sum())
            if len(rs) == 1:
                for i in np.flatnonzero((early & f["sampled"]).to_numpy()):
                    mm = int(f["m"].iloc[i])
                    listing.append([r.seed, f["member_id"].iloc[i], ist_date_text(f["T"].iloc[i]),
                                    ist_date_text(ph["onset_t"][mm]), int(ph["rule"][mm]),
                                    f_num((ph["conf_t"][mm] - ph["pair_first_t"][mm]) / DAY, 0),
                                    int(f["label"].iloc[i])])
            fr = dm_frame(r, "rec")
            n_rec += int(((fr["status"] == "labelled") & (fr["onset_t"] <= fr["T"])).sum())
            dr = fr[fr["status"] == "drop:onset before the index, reported after it"]
            for eid, T in zip(dr["first_eid"], dr["T"]):
                k = late_kind(r.run, int(eid), int(T))
                kinds[k] = kinds.get(k, 0) + 1
            joins += int((fr["status"] == "drop:known diabetic at joining, found later").sum())
        rows.append([g, f_int(n_draft), f_int(n_draft_s), f_int(n_rec)])
        rows2.append([g, joins] + [kinds.get(k, 0) for k in ("late first report", "late first report (note closed after T)",
                                                             "month-held glucose", "amendment of an earlier sample", "other")])
    out = ("Labelled index dates whose member-level onset_time (phenotype from every row visible by the extract) "
           "is at or before T (leakage test 1). The DRAFT member phenotype uses the draft's pair rules.\n\n"
           + md_table(["Seed", "DRAFT, before sampling", "DRAFT, final cohort", "RECOMMENDED (must be 0)"], rows))
    if listing:
        out += ("\n\nEach DRAFT case in the final cohort (member-level pair: rule and days between its two events).\n\n"
                + md_table(["Seed", "Member", "Index date (Indian)", "Member onset (Indian date)", "Rule",
                            "Gap, days", "Draft label"], listing))
    out += ("\n\nRECOMMENDED label-step drops of step 1, with the kind of late row behind each 'onset before the "
            "index, reported after it' drop (the onset pair's first event).\n\n"
            + md_table(["Seed", "Known diabetic at joining, found later", "Late first report (lab)",
                        "Late first report (diagnosis note)", "Month-held glucose", "Amendment of an earlier sample",
                        "Other"], rows2))
    return out


def k_dm_confirmation_cutoff(R) -> str:
    rows, rows2, rows3, rows4 = [], [], [], []
    for g, rs in groups_of(R):
        f = pd.concat([dm_frame(r, "rec") for r in rs])
        c = f[f["status"] == "drop:unknown, confirmation cut off"]
        for y in sorted(f["year"].unique()):
            cy = c[c["year"] == y]
            if not len(cy):
                continue
            kinds = "; ".join(f"{k} {v}" for k, v in cy["cut_kind"].value_counts().sort_index().items())
            rows.append([g, y, f_int(len(cy)), f_int((cy["cut_cause"] == "extract").sum()),
                         f_int((cy["cut_cause"] == "leaving").sum()), kinds, f_int((cy["grp"] == "A").sum())])
        lab = f[f["status"] == "labelled"]
        cover = lab["T"] + lab["H"] + 90 * DAY
        extra = lab[(cover > EXTRACT) | (lab["left"] < cover)]
        for y in sorted(f["year"].unique()):
            e = extra[extra["year"] == y]
            if len(e):
                rows2.append([g, y, f_int(len(e)), f_int((e["label"] == 1).sum()), f_int((e["label"] == 0).sum()),
                              f_int((e["grp"] == "A").sum())])
        rows3.append([g, f_int(((lab["label"] == 1) & (lab["T"] + lab["H"] > EXTRACT)).sum()),
                      f_int(lab["leaver_pos"].sum()), f_int((lab["leaver_pos"] & lab["sampled"]).sum())])
        n0 = n0a = n0s = n0sa = 0
        for r in rs:
            fd = dm_frame(r, "draft")
            z = fd[(fd["status"] == "labelled") & (fd["label"] == 0)]
            fin = r.run.L[r.run.L["final"] & r.run.L["diab"]]
            q, rr = in_range(z["m"].to_numpy(), z["T"].to_numpy() + 1, z["T"].to_numpy() + z["H"].to_numpy(),
                             fin["m"].to_numpy(), fin["t"].to_numpy())
            limit = np.minimum(r.run.M["left"].to_numpy()[z["m"].to_numpy()], EXTRACT)
            near = fin["t"].to_numpy()[rr] + 90 * DAY > limit[q]
            hit = np.zeros(len(z), bool)
            hit[q[near]] = True
            n0 += int(hit.sum())
            n0a += int((hit & (z["grp"].to_numpy() == "A")).sum())
            n0s += int((hit & z["sampled"].to_numpy()).sum())
            n0sa += int((hit & z["sampled"].to_numpy() & (z["grp"].to_numpy() == "A")).sum())
        rows4.append([g, f_int(n0), f_int(n0a), f_int(n0s), f_int(n0sa)])
    return ("RECOMMENDED: 'unknown: confirmation cut off' drops by Indian index year, by cause (the extract or "
            "leaving, whichever ends follow-up first) and by the kind of the latest-ending starter, with how many had "
            "a true onset in the window (group A).\n\n"
            + md_table(["Seed", "Index year", "Drops", "Cause: extract", "Cause: leaving", "Starter kinds",
                        "True onset in window"], rows)
            + "\n\nThe uniform alternative (enrolment and extract coverage through T + H + 90 days for every index "
              "date): index dates labelled under the RECOMMENDED rule that it would also drop, by Indian index year.\n\n"
            + md_table(["Seed", "Index year", "Extra drops", "of which label 1", "of which label 0",
                        "True onset in window"], rows2)
            + "\n\nPositives kept (before sampling) whose window ends after the extract (must be 0), and positives kept "
              "among leavers (left before T + H; onset and confirmation came before leaving).\n\n"
            + md_table(["Seed", "Positives with window past the extract", "Leaver positives, before sampling",
                        "Leaver positives, final cohort"], rows3)
            + "\n\nDRAFT: label-0 index dates whose window holds a diabetic-range result within 90 days of the "
              "extract or of leaving (so its confirmation was cut off), and how many had a true onset in the window.\n\n"
            + md_table(["Seed", "Label 0 with a cut-off result, before sampling", "with true onset in window",
                        "final cohort", "final cohort with true onset in window"], rows4))


def k_dm_prev_checkup_lookback(R) -> str:
    rows = []
    for g, rs in groups_of(R):
        parts = []
        for r in rs:
            o = r.dm["rec"]
            keep = r.X["incl"].to_numpy() & ~(o["r1"] | o["r2"] | o["r3"] | o["r5"]).to_numpy()
            parts.append(r.X[keep])
        Y = pd.concat(parts)
        has = Y["prev_coll"] < NEVER
        d = ((Y["T"] - Y["prev_coll"]) / DAY).where(has)
        n = len(Y)
        rows.append([g, f_int(n)] + [f_plain_share(int((has & (d <= h)).sum()), n) for h in (365, 425, 455)]
                    + [f_num(d[has].quantile(0.99), 0), f_num(d[has].max(), 0), f_plain_share(int((~has).sum()), n)])
    return ("Index dates after exclusions 1, 2, 3 and 5 (D3 not applied): where the previous attended check-up's "
            "earliest collection lies before T. Shares are over all these index dates.\n\n"
            + md_table(["Seed", "Index dates", "Previous check-up within 365 days", "425", "455", "p99, days",
                        "max, days", "No previous check-up"], rows))


def k_dm_d3_extra_exclusions(R) -> str:
    rows, rows2 = [], []
    for g, rs in groups_of(R):
        for L_name, L in (("L_425", 425), ("rec", 455)):
            n = tdm = denom = lab = pos = 0
            for r in rs:
                a, b = r.dm[L_name], r.dm["L_365"]
                ok_other = r.X["incl"].to_numpy() & ~(b["r1"] | b["r2"] | b["r3"] | b["r5"]).to_numpy()
                extra = (a["status"] == "excluded:4").to_numpy() & ~b["status"].str.startswith("excluded").to_numpy() & ok_other
                diab = r.X["true_onset"].to_numpy() <= r.X["T"].to_numpy()
                n += int(extra.sum())
                tdm += int((extra & diab).sum())
                denom += int(ok_other.sum())
                labelled = extra & (b["status"] == "labelled").to_numpy()
                lab += int(labelled.sum())
                pos += int((labelled & (b["label"] == 1).to_numpy()).sum())
            rows.append([g, L, f_int(n), f_share(tdm, n), f_plain_share(tdm, denom, 4), f_int(lab), f_int(pos),
                         f_share(pos, lab)])
        f = pd.concat([dm_frame(r, "L_e") for r in rs])
        s = sampled(f)
        rows2.append([g, f_int((f["status"] == "labelled").sum()), f_int(len(s)), f_int((s["label"] == 1).sum()),
                      f_int((f["status"] == "drop:onset before the index, reported after it").sum()),
                      f_share(int((s["grp"] == "B").sum()), len(s))])
    return ("Index dates excluded by D3 at L = 425 or 455 days but not at 365 (all other exclusions identical). "
            "'Truly diabetic at T' means dm_onset_at at or before T. The last three columns label these index dates "
            "as if they were kept (the label they get with L = 365), before sampling.\n\n"
            + md_table(["Seed", "L, days", "Extra exclusions", "Share truly diabetic at T",
                        "Truly diabetic extra exclusions over all index dates after the other exclusions",
                        "Labelled if kept", "Positives if kept", "Label rate if kept"], rows)
            + "\n\nOption (e), the index check-up only.\n\n"
            + md_table(["Seed", "Kept after the label steps", "Final cohort", "Positives (final cohort)",
                        "'Onset before the index, reported after it' drops", "Share truly diabetic at T (final cohort)"],
                       rows2))


def k_dm_truth_groups(R) -> str:
    out = []
    rows = []
    for g, rs in groups_of(R):
        for name, label in (("rec", "RECOMMENDED"), ("draft", "DRAFT")):
            s = pd.concat([sampled(dm_frame(r, name)) for r in rs])
            q = quality_row(s)
            pos = s[s["label"] == 1]
            by_onset = int((pos["true_onset"] <= pos["onset_t"]).sum())
            rows.append([g, label, f_int(q["n"]), f_int(q["n1"]), q["A"], q["B1"], q["B2"], q["B3"], q["C_near"],
                         q["C_later"], q["D"], q["inc_ppv"], q["inc_ppv_lag"], q["case_ppv"], f_share(by_onset, q["n1"]),
                         q["inc_sens"], q["case_sens"], q["inc_npv"], q["case_npv"]])
    out.append("Truth groups of label-1 index dates in the final cohort: A true onset in (T, T + H]; B dm_onset_at at "
               "or before T, split into B1 (diabetes evidence visible at T in canonical rows: a diabetic-range result, "
               "a diabetes code or text, an A10 row or strip), B2 (not B1, known diabetic at joining) and B3 (the "
               "rest); C true onset after T + H, split into C near (true onset at most "
               f"{C_LAG_DAYS} days after T + H) and C later; D never truly diabetic. Incident PPV = A over label 1 "
               "(the headline, strict). Incident PPV allowing the onset lag = (A + C near) over label 1, shown beside "
               "it because the truth onset is the first month a 3-month trailing average crosses the threshold, so it "
               "lags the measured results the label sees. Case PPV = (A + B) over label 1; incident sensitivity = "
               "label 1 among index dates in group A; case sensitivity = label 1 among groups A and B (each ends with "
               "its denominator); incident NPV = label 0 outside group A; case NPV = label 0 in groups C or D. H is "
               "395 days (RECOMMENDED) or 425 (DRAFT).\n\n"
               + md_table(["Seed", "Rule set", "Index dates", "Label 1", "A", "B1", "B2", "B3", "C near", "C later",
                           "D", "Incident PPV", "Incident PPV allowing the onset lag", "Case PPV",
                           "Truly diabetic by the labelled onset", "Incident sensitivity", "Case sensitivity",
                           "Incident NPV", "Case NPV"], rows))
    rows = []
    for H in (365, 395, 425):
        s = pd.concat([sampled(dm_frame(r, f"first_{H}")) for r in R])
        pos = s[s["label"] == 1]
        for rule in (1, 2, 3, 4):
            p_ = pos[pos["rule"] == rule]
            q = quality_row(p_)
            rows.append([H, rule, f_int(len(p_)), q["A"], q["B1"], q["B2"], q["B3"], q["C_near"], q["C_later"], q["D"],
                         q["inc_ppv"], q["inc_ppv_lag"]])
    out.append(f"By the rule that set onset and by H (pooled over seeds {seeds_text(R)}; RECOMMENDED otherwise).\n\n"
               + md_table(["H, days", "Rule", "Label 1", "A", "B1", "B2", "B3", "C near", "C later", "D", "Incident PPV",
                           "Incident PPV allowing the onset lag"], rows))
    listing = []
    for r in R:
        s = sampled(dm_frame(r, "rec"))
        b1 = s[(s["label"] == 1) & (s["sub"] == "B1")]
        X = r.X.loc[b1.index]
        for i, x in X.iterrows():
            kinds = []
            if x["last_diab_t"] >= 0:
                kinds.append(f"diabetic-range {'HbA1c' if x['last_diab_loinc'] == HBA else 'fasting glucose'}, "
                             f"collected {f_num((x['T'] - x['last_diab_t']) / DAY, 0)} days before T")
            if x["e_dmany"] <= x["T"]:
                kinds.append(f"diabetes code or text, {f_num((x['T'] - x['e_dmany']) / DAY, 0)} days before T")
            if x["e2"] <= x["T"]:
                kinds.append(f"A10 row or strip, {f_num((x['T'] - x['e2']) / DAY, 0)} days before T")
            listing.append([r.seed, x["member_id"], ist_date_text(x["T"]), "; ".join(kinds)])
    out.append("Every B1 case among RECOMMENDED label-1 index dates (final cohort): the evidence visible at T "
               "(latest diabetic-range result; earliest code, text, A10 row or strip).\n\n"
               + (md_table(["Seed", "Member", "Index date (Indian)", "Evidence"], listing) if listing else "None."))
    rows = []
    for g, rs in groups_of(R):
        s = pd.concat([sampled(dm_frame(r, "rec")) for r in rs])
        for lab in (1, 0):
            b = s[(s["label"] == lab) & (s["grp"] == "B")]
            d = (b["T"] - b["true_onset"]) / DAY
            rows.append([g, lab, f_int(len(s[s["label"] == lab])), f_int(len(b)),
                         f_share(len(b), int((s["label"] == lab).sum())), f_q(d, (0.5,), 0) + " (" + f_q(d, (0.25, 0.75), 0) + ")"])
    out.append("Group B (truly diabetic at T) among all index dates of the final cohort (RECOMMENDED), by label, with "
               "days from dm_onset_at to T (median (quartiles)).\n\n"
               + md_table(["Seed", "Label", "Index dates", "Group B", "Share", "Days from true onset to T"], rows))
    rows = []
    for g, rs in groups_of(R):
        for H in (365, 395, 425, 455):
            s = pd.concat([sampled(dm_frame(r, f"first_{H}")) for r in rs])
            q = quality_row(s)
            rows.append([g, H, f_int(q["n"]), f_int(q["n1"]), q["inc_sens"], q["case_sens"], q["inc_npv"], q["case_npv"]])
    out.append("Sensitivity and NPV for each D2 option (RECOMMENDED otherwise; final cohorts).\n\n"
               + md_table(["Seed", "H, days", "Index dates", "Label 1", "Incident sensitivity", "Case sensitivity",
                           "Incident NPV", "Case NPV"], rows))
    rows = []
    for g, rs in groups_of(R):
        s = pd.concat([sampled(dm_frame(r, "rec")) for r in rs])
        pos = s[s["label"] == 1]
        same = (pos["true_onset"] < NEVER) & (ist_month(pos["true_onset"].to_numpy()) == ist_month(pos["T"].to_numpy()))
        rows.append([g, f_int(len(pos)), f_int(same.sum())])
    out.append("Label-1 index dates (RECOMMENDED, final cohort) whose true onset month (a month start) is the Indian "
               "month containing T, so it counts as before the index.\n\n"
               + md_table(["Seed", "Label 1", "True onset in T's month"], rows))
    rows = []
    for g, rs in groups_of(R):
        s = pd.concat([sampled(dm_frame(r, "rec")) for r in rs])
        s = s.assign(band=age_band(s["age"].to_numpy()))
        subsets = [("all", s), ("men", s[s["sex"] == "M"]), ("women", s[s["sex"] == "F"])]
        subsets += [(name, s[s["band"] == name]) for _, _, name in AGE_BANDS]
        for sg, sub in subsets:
            q = quality_row(sub)
            rows.append([g, sg, f_int(q["n"]), f_int(q["n1"]), q["A"], q["B1"], q["B2"], q["B3"], q["C"], q["D"],
                         q["inc_ppv"], q["case_ppv"], q["inc_sens"], q["case_sens"], q["inc_npv"], q["case_npv"]])
    out.append("By sex and age band at T (RECOMMENDED, final cohort).\n\n"
               + md_table(["Seed", "Subgroup", "Index dates", "Label 1", "A", "B1", "B2", "B3", "C", "D",
                           "Incident PPV", "Case PPV", "Incident sensitivity", "Case sensitivity", "Incident NPV",
                           "Case NPV"], rows))
    rows = []
    variants = [("rec", "D13 (a), H 395")] + [(f"d13_{k}", f"D13 ({k}), H 395") for k in "bcde"] + \
               [(f"first_{H}", f"D13 (a), H {H}") for H in (365, 425, 455)]
    for name, label in variants:
        s = pd.concat([sampled(dm_frame(r, name)) for r in R])
        pos = s[s["label"] == 1]
        rows.append([label, f_int(len(pos)), f_int((pos["grp"] == "A").sum()),
                     f_int(((pos["grp"] == "B") & ~pos["known"]).sum()), f_int(((pos["grp"] == "B") & pos["known"]).sum()),
                     f_int(pos["grp"].isin(["C", "D"]).sum())])
    out.append(f"Rough-label comparison (pooled over seeds {seeds_text(R)}, final cohorts): label-1 index dates by "
               "whether the true onset is in the window, before the index for a member not known diabetic at joining, "
               "before the index for a member known diabetic at joining, or absent by the window's end.\n\n"
               + md_table(["Option", "Label 1", "In window", "Before index, not known at joining",
                           "Known at joining", "No true onset by window end"], rows))
    return "\n\n".join(out)


def k_dm_noise_band(R) -> str:
    from akosmd_risk.synth.config import load_config
    care = load_config()["measurement"]["care"]
    cv = {HBA: care["hba1c_cv"], FPG: care["fpg_cv"]}
    thr = {HBA: HBA_DM, FPG: FPG_DM}
    rows, listing = [], []
    for g, rs in groups_of(R):
        n = inband = nolab = 0
        for r in rs:
            s = sampled(dm_frame(r, "rec"))
            cd = s[(s["label"] == 1) & s["grp"].isin(["C", "D"])]
            L = r.run.L
            for _, x in cd.iterrows():
                eids = [e for e in (int(x["first_eid"]), int(x["conf_eid"])) if 0 <= e < 10_000_000]
                if not eids:
                    nolab += 1
                    continue
                lab = L.loc[min(eids, key=lambda e: L.at[e, "t"])]
                mi = int(ist_month(np.array([lab["t"]]))[0])
                true = float(r.run.monthly["glyc" if lab["loinc"] == HBA else "fpg"][int(x["m"]), mi])
                ok = true >= thr[lab["loinc"]] * (1 - 2 * cv[lab["loinc"]])
                n += 1
                inband += int(ok)
                if not ok and len(rs) == 1:
                    listing.append([r.seed, x["member_id"], ist_date_text(x["T"]),
                                    "HbA1c" if lab["loinc"] == HBA else "fasting glucose", f_num(lab["value"], 1),
                                    f_num(true, 2), int(x["rule"])])
        rows.append([g, f_int(n + nolab), f_int(n), f_share(inband, n), f_int(nolab)])
    lines = ", ".join(f"{'HbA1c' if k == HBA else 'fasting glucose'} {thr[k]} x (1 - 2 x {cv[k]}) = "
                      f"{thr[k] * (1 - 2 * cv[k]):.2f}" for k in (HBA, FPG))
    return ("Label-1 index dates in groups C and D (RECOMMENDED, final cohort): the onset pair's first abnormal lab "
            "result against its true value (monthly.parquet, Indian month of collection). Noise-band floors: "
            f"{lines}.\n\n"
            + md_table(["Seed", "C or D positives", "with a lab result", "Share within the noise band",
                        "Pair has no lab result"], rows)
            + "\n\nOutside the band:\n\n"
            + (md_table(["Seed", "Member", "Index date (Indian)", "Test", "Measured", "True", "Rule"], listing)
               if listing else "None."))


def k_dm_glucose_tested(R) -> str:
    rows = []
    for g, rs in groups_of(R):
        parts = []
        for r in rs:
            s = sampled(dm_frame(r, "rec")).copy()
            L = r.run.L
            gl = L[(L["a"] <= EXTRACT) & L["loinc"].isin(GLUCOSE_LOINC)].sort_values(["m", "t"])
            q, _ = in_range(s["m"].to_numpy(), s["T"].to_numpy() + 1, s["T"].to_numpy() + s["H"].to_numpy(),
                            gl["m"].to_numpy(), gl["t"].to_numpy())
            tested = np.zeros(len(s), bool)
            tested[q] = True
            s["tested"] = tested
            parts.append(s)
        s = pd.concat(parts)
        for flag, name in ((True, "tested"), (False, "not tested")):
            sub = s[s["tested"] == flag]
            y = sub["label"] == 1
            z = sub[~y]
            rows.append([g, name, f_int(len(sub)), f_plain_share(len(sub), len(s)), f_int(y.sum()),
                         f_share(int(y.sum()), len(sub)), f_int((z["grp"] == "A").sum()),
                         f_share(int((z["grp"] == "A").sum()), len(z)),
                         f_share(int((y & (sub["grp"] == "A")).sum()), int(y.sum())),
                         f_share(int((y & (sub["grp"] == "A")).sum()), int((sub["grp"] == "A").sum()))])
    return ("glucose_tested_in_window: any HbA1c or fasting glucose collected in (T, T + H] and visible by the "
            "extract (RECOMMENDED, final cohort).\n\n"
            + md_table(["Seed", "Status", "Index dates", "Share of index dates", "Positives", "Label rate",
                        "Label 0 with true onset in window", "Share of label 0", "Incident PPV",
                        "Incident sensitivity"], rows))


def k_dm_joining_options(R) -> str:
    rows = []
    names = [("rec", "(a) onset dated at joining"), ("d13_b", "(b) 90 days of history"), ("d13_c", "(c) 180 days"),
             ("d13_d", "(d) an earlier check-up"), ("d13_e", "(e) no rule")]
    for g, rs in groups_of(R):
        for name, label in names:
            s = pd.concat([sampled(dm_frame(r, name)) for r in rs])
            y = s["label"] == 1
            A = int((y & (s["grp"] == "A")).sum())
            rows.append([g, label, f_int(len(s)), f_int(y.sum()), f_int(A), f_int((y & (s["grp"] == "B")).sum()),
                         f_share(A, int(y.sum())), f_share(A, int((s["grp"] == "A").sum()))])
    out = ("D13 options (RECOMMENDED otherwise; final cohorts).\n\n"
           + md_table(["Seed", "Option", "Index dates", "Label 1", "True onsets caught (A, label 1)",
                       "Prevalent positives left (B)", "Incident PPV", "Incident sensitivity"], rows))
    rows = []
    for g, rs in groups_of(R):
        jd = known = lost = flagged = 0
        for r in rs:
            j = r.run.extra["join_dated"]
            jd += int(j.sum())
            known += int((j & r.run.T["dm_known_at_join"]).sum())
            f = dm_frame(r, "rec")
            lost += int(((f["status"] == "drop:known diabetic at joining, found later") & (f["grp"] == "A")).sum())
            flagged += int((f["flagged"] & f["sampled"]).sum())
        rows.append([g, f_int(jd), f_int(known), f_int(lost), f_int(flagged)])
    out += ("\n\nOption (a) in detail.\n\n"
            + md_table(["Seed", "Members dated at joining", "of whom known diabetic at joining (truth)",
                        "Index dates with a true onset in the window it drops (expected 0)",
                        "Flagged labels (final cohort)"], rows))
    rows = []
    for g, rs in groups_of(R):
        d_m, d_c, d_a = [], [], []
        for r in rs:
            km = np.flatnonzero(r.run.T["dm_known_at_join"])
            enr = r.run.M["enrolled"].to_numpy()
            D = r.run.D
            kt = D[D["dm_known_text"] & (D["a"] <= EXTRACT)].drop_duplicates("m").set_index("m")["t"]
            ck = r.X.drop_duplicates("m").set_index("m")["coll"]
            a10 = r.run.R[r.run.R["a10"]].drop_duplicates("m").set_index("m")["t"]
            for ser, acc in ((kt, d_m), (ck, d_c), (a10, d_a)):
                v = ser.reindex(km).to_numpy()
                ok = ~np.isnan(v)
                acc.extend(((v[ok] - enr[km][ok]) / DAY).tolist())
        rows.append([g] + [f"{f_int(len(v))}: {f_q(v, (0, 0.25, 0.5, 0.75, 1.0), 0)}" for v in (d_m, d_c, d_a)])
    out += ("\n\nMembers known diabetic at joining (truth): days from joining to the first known-case mention, the "
            "first attended check-up and the first A10 order (members with one: min, q1, median, q3, max).\n\n"
            + md_table(["Seed", "First known-case mention", "First attended check-up", "First A10 order"], rows))
    return out


def k_dm_pregnancy_gap(R) -> str:
    rows = []
    for g, rs in groups_of(R):
        n = w = mem = wm = 0
        for r in rs:
            s = sampled(dm_frame(r, "rec"))
            women = (s["sex"] == "F") & (s["age"] >= 21) & (s["age"] < 46)
            n += len(s)
            w += int(women.sum())
            mem += s["m"].nunique()
            wm += s.loc[women, "m"].nunique()
        rows.append([g, f_int(n), f_int(w), f_plain_share(w, n), f_int(mem), f_int(wm), f_plain_share(wm, mem)])
    return ("Diabetes index dates (RECOMMENDED, final cohort) of women aged 21 to 45 at T.\n\n"
            + md_table(["Seed", "Index dates", "Women 21 to 45", "Share", "Members", "Women 21 to 45 (members)",
                        "Share"], rows))


def k_lists_codes_texts_drugs(R) -> str:
    out = []
    groups = list(groups_of(R))
    allD = {g: pd.concat([r.run.D for r in rs]) for g, rs in groups}
    pref = sorted(set(allD["pooled"]["c3"]))
    rows = [[p_ or "(no code)"] + [f_int((allD[g]["c3"] == p_).sum()) for g, _ in groups] for p_ in pref]
    out.append("Canonical diagnoses by 3-character ICD-10 prefix.\n\n" + md_table(["Prefix"] + [g for g, _ in groups], rows))
    codes = sorted(set(allD["pooled"]["icd_s"]))
    rows = [[c or "(no code)"] + [f_int((allD[g]["icd_s"] == c).sum()) for g, _ in groups] for c in codes]
    out.append("By full code.\n\n" + md_table(["Code"] + [g for g, _ in groups], rows))
    D = allD["pooled"]
    tg = {}
    for r in R:
        tg.update(r.run.text_groups)
    rows = []
    for txt, sub in D.groupby("text"):
        matched, blocked = tg[txt]
        grp = ", ".join(sorted(matched)) if matched else ("blocked (" + ", ".join(sorted(blocked)) + ")" if blocked else "none")
        codes_ = "; ".join(f"{c or 'none'} {'inferred' if inf else 'entered'} {f_int(n)}"
                           for (c, inf), n in sub.groupby(["icd_s", "inferred"]).size().sort_index().items())
        rows.append([txt, f_int(len(sub)), grp, codes_])
    rows.sort(key=lambda x: -int(x[1].replace(",", "")))
    out.append(f"Each distinct dx_text (pooled over seeds {seeds_text(R)}): the 2.1 group the prototype patterns give "
               "it, and the adapter's icd10 with its entered or inferred flag.\n\n"
               + md_table(["dx_text", "Rows", "2.1 group", "Adapter code: entered or inferred, rows"], rows))
    rows = []
    for disease, (grps, must, must_not) in MUST.items():
        for txt in must:
            ok = bool(text_groups(txt)[0] & set(grps))
            rows.append([disease, "must match", txt, "pass" if ok else "FAIL"])
        for txt in must_not:
            ok = not (text_groups(txt)[0] & set(grps))
            rows.append([disease, "must not match", txt, "pass" if ok else "FAIL"])
    out.append("The 2.1 test texts under the prototype patterns.\n\n" + md_table(["Disease", "Test", "Text", "Result"], rows))
    rows = []
    for g, rs in groups:
        px = pd.concat([r.run.extra["rx_rows"] for r in rs])
        px = px[px["source"] == "pharmacy_order"]
        fill = pd.Series(np.where(px["supply"], "diabetes supply (no ATC)", "unmapped or no class"), index=px.index)
        cls = px.assign(c=px["cls"].where(px["cls"].notna(), fill))
        counts = cls.drop_duplicates(["line", "c"]).groupby("c")["line"].nunique()
        rows.append((g, counts))
    names = sorted(set().union(*[set(c.index) for _, c in rows]))
    table = [[n_] + [f_int(c.get(n_, 0)) for _, c in rows] for n_ in names]
    out.append("Dispensings (distinct pharmacy order lines) by ATC class (atc_classes.csv); a combination line counts "
               "once under each component's class.\n\n" + md_table(["Class"] + [g for g, _ in groups], table))
    rows = []
    for g, rs in groups:
        for name, label in (("lists_draft", "draft lists (E11 and I10 only)"), ("rec", "2.1 lists")):
            ex = sum(int(r.dm[name]["status"].str.startswith("excluded").sum()) for r in rs)
            pos = sum(int((sampled(r.dm[name])["label"] == 1).sum()) for r in rs)
            rows.append([g, label, f_int(ex), f_int(pos)])
    out.append("Diabetes: index dates excluded at T and final-cohort positives under the draft lists and the 2.1 lists "
               "(expected identical).\n\n" + md_table(["Seed", "Lists", "Excluded index dates", "Label 1"], rows))
    rows = []
    for g, rs in groups:
        for name, label in (("rec", "D4c no"), ("d4c_yes", "D4c yes")):
            counts = {}
            for r in rs:
                o, C = r.ht[name], r.C
                atrisk = o["status"].isin(["labelled", "drop:window ends after the extract",
                                           "drop:left before the window ended, no outcome"]).to_numpy()
                T = C["T"].to_numpy()
                code_ = C["code_t"].to_numpy() <= T
                text_ = ~code_ & (C["text_t"].to_numpy() <= T)
                core_ = ~code_ & ~text_ & (C["core_t"].to_numpy() <= T)
                multi_ = ~code_ & ~text_ & ~core_ & (C["multi_t"].to_numpy() <= T)
                for rn, mask in (("code", code_), ("text only", text_), ("two core-class dispensings only", core_),
                                 ("multi-use classes only", multi_)):
                    sel = atrisk & mask
                    a, b = counts.get(rn, (0, 0))
                    counts[rn] = (a + int(sel.sum()), b + len(np.unique(C["m"].to_numpy()[sel])))
            rows.append([g, label] + [_cell(counts[k]) for k in ("code", "text only", "two core-class dispensings only",
                                                                  "multi-use classes only")])
    out.append("Hypertension at-risk index dates (members) by diagnosis route at T (RECOMMENDED otherwise; before "
               "the follow-up step and sampling).\n\n"
               + md_table(["Seed", "D4c", "Code", "Text only", "Two core-class dispensings only",
                           "Multi-use classes only"], rows))
    return "\n\n".join(out)


def k_dm_other_dm_texts(R) -> str:
    rows = []
    for g, rs in groups_of(R):
        D = pd.concat([r.run.D for r in rs])
        c = D["icd_s"].astype(str)
        exa = sum(int(r.dm["rec"]["r5"].sum()) for r in rs)
        exb = sum(int(r.dm["d14_b"]["r5"].sum()) for r in rs)
        rows.append([g, f_int(D["type1_text"].sum()), f_int(D["gest_text"].sum()), f_int(D["steroid_text"].sum()),
                     f_int(D["preg_text"].sum()), f_int((D["c3"] == "E10").sum()), f_int((D["c3"] == "E12").sum()),
                     f_int((D["c3"] == "E13").sum()), f_int((D["c3"] == "O24").sum()),
                     f_int((c.str.startswith("O") & (D["c3"] != "O24")).sum()), f_int(exa), f_int(exb)])
    return ("Diagnosis rows in the other diabetes and pregnancy groups (text groups of the prototype patterns; "
            "codes by prefix), and index dates excluded by D14 (item 5 applies, any position).\n\n"
            + md_table(["Seed", "Type 1 text", "Gestational text", "Steroid-induced text", "Pregnancy text", "E10",
                        "E12", "E13", "O24", "Other O codes", "Excluded by D14 (a)", "Excluded by D14 (b)"], rows))


def _truth_treat(r: Result, m, T):
    """Truth treatment split at T (design 7.4): PCOS metformin only, truly diabetes-treated, neither."""
    pc = r.run.T["pcos_metformin"][m]
    treated = (r.run.T["dm_treat_at"][m] <= T) | (pc & (r.run.T["dm_dx_at"][m] <= T))
    return np.where(treated, "truly diabetes-treated", np.where(pc, "PCOS metformin only", "neither"))


def k_dm_metformin_only(R) -> str:
    rows = []
    for g, rs in groups_of(R):
        acc = {k: [0, 0, 0, 0, 0, 0, 0] for k in ("all", "PCOS or prediabetes consult first")}
        for r in rs:
            o, X = r.dm["rec"], r.X
            T = X["T"].to_numpy()
            only = (o["r2"] & (o["n_reasons"] == 1)).to_numpy() & (X["e2_nonmet"].to_numpy() > T)
            D = r.run.D
            pr = D[D["icd_s"].astype(str).str.startswith("E28.2") | (D["c3"] == "R73")]   # E28.2 (PCOS) or R73 (3.2)
            first_pr = group_min(pr["m"].to_numpy(), r.run.n, pr["a"].to_numpy())[X["m"].to_numpy()]
            consult = (first_pr <= T) & (X["e_dmany"].to_numpy() > T) & (X["last_diab_t"].to_numpy() < 0)
            m = X["m"].to_numpy()
            tt = _truth_treat(r, m, T)
            for k, mask in (("all", only), ("PCOS or prediabetes consult first", only & consult)):
                a = acc[k]
                a[0] += int(mask.sum())
                a[1] += len(np.unique(m[mask]))
                a[2] += int((mask & r.run.T["pcos_metformin"][m]).sum())
                a[3] += int((mask & (X["true_onset"].to_numpy() <= T)).sum())
                for j, name in enumerate(("PCOS metformin only", "truly diabetes-treated", "neither")):
                    a[4 + j] += int((mask & (tt == name)).sum())
        for k, a in acc.items():
            rows.append([g, k] + [f_int(x) for x in a])
    return ("Index dates excluded only by metformin (3.2 item 2 fires only through A10BA rows and no other item "
            "applies; RECOMMENDED), and those whose member had an E28.2 or R73 consult before T with no diabetes "
            "code, text or diabetic-range result visible at T. Truth columns count index dates.\n\n"
            + md_table(["Seed", "Group", "Index dates", "Members", "Truth pcos_metformin", "Truly diabetic at T",
                        "Truth at T: PCOS metformin only", "truly diabetes-treated", "neither"], rows))


def k_dm_exclusions_by_class(R) -> str:
    rows, combos = [], []
    order = ["biguanide", "sulfonylurea", "dpp4_inhibitor", "other A10 class", "diabetes supply"]
    for g, rs in groups_of(R):
        for scope in ("item 2 applies (any position)", "item 2 is the first reason"):
            counts = dict.fromkeys(order, 0)
            for r in rs:
                o, X = r.dm["rec"], r.X
                mask = o["r2"].to_numpy() if scope.startswith("item 2 applies") else (o["status"] == "excluded:2").to_numpy()
                for cls in X.loc[mask, "e2_class"].fillna(""):
                    for c in cls.split(";"):
                        key_ = c if c in counts else ("other A10 class" if c else "diabetes supply")
                        counts[key_] += 1
            rows.append([g, scope] + [f_int(counts[k]) for k in order])
        cb = pd.concat([r.X.loc[r.dm["rec"]["r2"].to_numpy() & r.X["e2_combination"].to_numpy(), "e2_brand"] for r in rs])
        combos.append([g, "; ".join(f"{b} {f_int(n)}" for b, n in cb.value_counts().sort_index().items()) or "none"])
    return ("Index dates excluded by 3.2 item 2 (RECOMMENDED), by the class of the member's earliest excluding row; "
            "a combination line counts under each component.\n\n"
            + md_table(["Seed", "Scope", "Biguanide", "Sulfonylurea", "DPP-4 inhibitor", "Other A10 class",
                        "Diabetes supply"], rows)
            + "\n\nCombination lines among those earliest rows (item 2 applies), by brand.\n\n"
            + md_table(["Seed", "Combination lines"], combos))


def k_dm_strips(R) -> str:
    rows = []
    for g, rs in groups_of(R):
        n = mem = first = strip_members = 0
        for r in rs:
            o, X = r.dm["rec"], r.X
            T = X["T"].to_numpy()
            alone = (o["r2"] & (o["n_reasons"] == 1)).to_numpy() & (X["e2_strip"].to_numpy() <= T) & (X["e2_a10"].to_numpy() > T)
            n += int(alone.sum())
            mem += len(np.unique(X["m"].to_numpy()[alone]))
            R_, D, L = r.run.R, r.run.D, r.run.L
            strip = group_min(R_.loc[R_["supply"], "m"].to_numpy(), r.run.n, R_.loc[R_["supply"], "t"].to_numpy())
            a10 = group_min(R_.loc[R_["a10"], "m"].to_numpy(), r.run.n, R_.loc[R_["a10"], "t"].to_numpy())
            dd = D[D["dm_code_any"] | D["dm_anygroup_text"]]
            dmx = group_min(dd["m"].to_numpy(), r.run.n, dd["t"].to_numpy())
            dl = L[L["diab"]]
            lab = group_min(dl["m"].to_numpy(), r.run.n, dl["t"].to_numpy())
            has = strip < NEVER
            strip_members += int(has.sum())
            first += int((has & (strip < a10) & (strip < dmx) & (strip < lab)).sum())
        rows.append([g, f_int(n), f_int(mem), f_int(strip_members), f_int(first)])
    return ("Strips (RECOMMENDED): index dates excluded by strips alone (item 2 fires only through a diabetes supply "
            "and no other item applies), and members whose first strip order comes before any A10 order, any "
            "diabetes code or text and any diabetic-range result (by event time).\n\n"
            + md_table(["Seed", "Index dates excluded by strips alone", "Members", "Members with a strip order",
                        "Members whose first strip comes first"], rows))


def k_dm_rule3_inferred(R) -> str:
    rules = reference.load_dx_rules()
    out = []
    rows = []
    for g, rs in groups_of(R):
        D = pd.concat([r.run.D for r in rs])
        inf = D[D["inferred"] & D["c3"].isin(["E11", "I10"])]
        counts = {}
        for txt, c3 in zip(inf["text"], inf["c3"]):
            low = txt.lower()
            k = next((f"{o}: {mean}" for o, pat, mean in zip(rules["order"], rules["pattern"], rules["meaning"])
                      if re.search(pat, low)), "none")
            counts[(c3, k)] = counts.get((c3, k), 0) + 1
        for (c3, k), v in sorted(counts.items()):
            rows.append([g, c3, k, f_int(v)])
    out.append("Inferred E11 and I10 codes by the adapter pattern that produced them (`dx_text_icd.csv` order).\n\n"
               + md_table(["Seed", "Code", "Pattern (order: meaning)", "Rows"], rows))
    rows, rows_kind = [], []
    for g, rs in groups_of(R):
        acc = {}
        for r in rs:
            s = sampled(dm_frame(r, "rec"))
            p3 = s[(s["label"] == 1) & (s["rule"] == 3)]
            D = r.run.D.set_index("eid")
            L = r.run.L
            # any qualifying lab result (final version) or A10 dispensing visible by the extract, of any
            # pair or none, collected or delivered at or up to 90 days after the pair's consult
            QL = L[L["final"] & L["diab"] & L["loinc"].isin(GLUCOSE_LOINC)]
            QR = r.run.R[r.run.R["a10"] & (r.run.R["a"] <= EXTRACT)]
            for _, x in p3.iterrows():
                e1, e2 = int(x["first_eid"]), int(x["conf_eid"])
                dx_e = e1 if 10_000_000 <= e1 < 20_000_000 else e2
                other = e2 if dx_e == e1 else e1
                code_kind = "inferred" if bool(D.at[dx_e, "inferred"]) else "entered"
                if other < 10_000_000:
                    rel = L.at[other, "t"] - D.at[dx_e, "t"]
                    when = "lab before the consult" if rel < 0 else ("lab at the consult" if rel == 0 else "lab after the consult")
                else:
                    when = "dispensing, no lab"
                dt = D.at[dx_e, "t"]
                for name_, Q_ in (("any lab after", QL), ("any dispensing after", QR)):
                    hit_ = ((Q_["m"] == x["m"]) & (Q_["t"] >= dt) & (Q_["t"] <= dt + 90 * DAY)).any()
                    acc[(name_, "after")] = acc.get((name_, "after"), 0) + int(hit_)
                for key_ in ((code_kind, "code"), (x["grp"], "truth group"), (when, "lab timing"),
                             ((code_kind, x["grp"]), "code and truth group")):
                    acc[key_] = acc.get(key_, 0) + 1
        total = sum(v for (k, kind), v in acc.items() if kind == "code")
        rows.append([g, f_int(total)] + [f_int(acc.get((k, "code"), 0)) for k in ("entered", "inferred")]
                    + [f_int(acc.get((k, "truth group"), 0)) for k in "ABCD"]
                    + [f_int(acc.get((k, "lab timing"), 0)) for k in ("lab before the consult", "lab at the consult",
                                                                      "lab after the consult", "dispensing, no lab")]
                    + [f_int(acc.get((k, "after"), 0)) for k in ("any lab after", "any dispensing after")])
        for kind in ("entered", "inferred"):
            rows_kind.append([g, kind, f_int(acc.get((kind, "code"), 0))]
                             + [f_int(acc.get(((kind, k), "code and truth group"), 0)) for k in "ABCD"])
    out.append("Rule-3 positives (RECOMMENDED, final cohort) by the code of the pair's diagnosis, by truth group and "
               "by when the pair's qualifying lab result was collected (the lab-timing columns describe only the "
               "partner in the pair that sets onset, the earliest one under first-event dating). The last two "
               "columns count positives with any qualifying lab result, or any A10 dispensing, collected or "
               "delivered at or up to 90 days after the pair's consult, whether or not it is in that pair.\n\n"
               + md_table(["Seed", "Rule-3 positives", "Entered code", "Inferred code", "A", "B", "C", "D",
                           "Lab before the consult", "Lab at the consult", "Lab after the consult",
                           "Dispensing, no lab", "Any qualifying lab at or up to 90 days after the consult",
                           "Any A10 dispensing at or up to 90 days after the consult"], rows)
               + "\n\nThe same rule-3 positives, truth groups split by whether the diagnosis code was entered by the "
                 "doctor or inferred from text (D5).\n\n"
               + md_table(["Seed", "Code", "Rule-3 positives", "A", "B", "C", "D"], rows_kind))
    rows = []
    for g, rs in groups_of(R):
        for name, label in (("rec", "as written: lab result or dispensing within 90 days before or after the consult"),
                            ("r3_after", "lab result or dispensing at or up to 90 days after the consult")):
            s = pd.concat([sampled(dm_frame(r, name)) for r in rs])
            q = quality_row(s)
            p3 = s[(s["label"] == 1) & (s["rule"] == 3)]
            rows.append([g, label, f_int(q["n"]), f_int(q["n1"]), f_int(len(p3)), f_int(q["A"]),
                         f_int(q["B1"] + q["B2"] + q["B3"]), f_int(q["C"]), f_int(q["D"]), q["inc_ppv"], q["case_ppv"],
                         q["inc_sens"]])
    out.append("Rule 3's confirmation (D12 option): the final cohort under rule 3 as written and with the confirming "
               "lab result or dispensing required at or after the consult (every other choice RECOMMENDED). Truth "
               "groups and PPVs are over all positives, whichever rule set onset.\n\n"
               + md_table(["Seed", "Rule 3", "Index dates", "Label 1", "of which rule 3", "A", "B", "C", "D",
                           "Incident PPV", "Case PPV", "Incident sensitivity"], rows))
    rows = []
    for g, rs in groups_of(R):
        n = yes = 0
        for r in rs:
            D = r.run.D
            inf = D[D["inferred"] & D["e11"]].drop_duplicates("m")
            n += len(inf)
            yes += int((r.run.T["dm_onset_at"][inf["m"].to_numpy()] <= inf["t"].to_numpy()).sum())
        pos_a = sum(int((sampled(r.dm["rec"])["label"] == 1).sum()) for r in rs)
        sd = pd.concat([sampled(dm_frame(r, "d5_no")) for r in rs])
        q = quality_row(sd)
        rows.append([g, f_int(n), f_share(yes, n), f_int(pos_a), f_int(q["n1"]), q["inc_ppv"]])
    out.append("Members with an inferred E11 (first such consult): share truly diabetic at the consult; and the "
               "final-cohort positives if D5 allowed only doctor-entered codes.\n\n"
               + md_table(["Seed", "Members with an inferred E11", "Truly diabetic at the consult",
                           "Positives, D5 yes", "Positives, D5 entered only", "Incident PPV, D5 entered only"], rows))
    D = pd.concat([r.run.D for r in R])
    unc = D[D["icd"].isna()]["text"].value_counts().head(20)
    out.append(f"The 20 most frequent texts the adapter left uncoded (pooled over seeds {seeds_text(R)}).\n\n"
               + (md_table(["dx_text", "Rows"], [[t, f_int(v)] for t, v in unc.items()]) if len(unc)
                  else f"None: every synthetic diagnosis row has a code ({f_int(len(D))} rows, none with an "
                       "empty icd10)."))
    return "\n\n".join(out)


def k_adapter_glucose_rules(R) -> str:
    names = reference.load_test_names()
    rows, rows2 = [], []
    for g, rs in groups_of(R):
        assumed = stated = amb = held = pos_conv = d3_conv = 0
        max_delay = 0.0
        over = [0, 0, 0]
        for r in rs:
            L = r.run.L
            log = r.run.extra["lab_lines_log"]
            raw = r.run.extra["raw_lab"]
            fpg_raw = raw["test_name"].str.strip().str.lower().map(names) == FPG
            assumed += int((L["assumed_mmol"]).sum())
            stated += int((L["stated_mmol"]).sum())
            amb += int((log["reason"] == "ambiguous_unit").sum())
            h = L[L["held"]]
            held += len(h)
            if len(h):
                max_delay = max(max_delay, float(((h["a"] - h["release"]) / DAY).max()))
            conv = set(L.loc[L["assumed_mmol"] | L["stated_mmol"], "eid"])
            s = sampled(dm_frame(r, "rec"))
            p_ = s[s["label"] == 1]
            pos_conv += int((p_["first_eid"].isin(conv) | p_["conf_eid"].isin(conv)).sum())
            X, o = r.X, r.dm["rec"]
            d3 = (o["status"] == "excluded:4").to_numpy() & (X["last_diab_t_nonconv"].to_numpy() < X["T"].to_numpy() - DM_REC["L"] * DAY)
            d3_conv += int(d3.sum())
            v = pd.to_numeric(raw["result"].str.strip().str.replace(r"\s+[HL]$", "", regex=True), errors="coerce")
            mm = fpg_raw & (raw["unit"].str.strip() == "mmol/L")
            for i, thr in enumerate((30, 40, 50)):
                over[i] += int((mm & (v > thr)).sum())
        rows.append([g, f_int(assumed), f_int(stated), f_int(amb), f_int(held), f_num(max_delay, 1), f_int(pos_conv),
                     f_int(d3_conv)] + [f_int(x) for x in over])
    return ("Glucose rules of the adapter (row log, raw report and canonical rows linked line by line). A month-held "
            "glucose is a canonical row whose available time is later than its report's own release time. Converted "
            "means read as mmol/L by the lab-month rule (`assumed_mmol`) or stated in mmol/L on the report.\n\n"
            + md_table(["Seed", "Glucose rows converted by the lab-month rule", "Stated mmol/L, converted",
                        "Dropped as ambiguous_unit", "Delayed by the lab-month rule", "Largest delay, days",
                        "Positives whose onset pair uses a converted value", "D3 exclusions resting only on a converted value",
                        "Raw stated mmol/L glucose above 30", "above 40", "above 50"], rows))


def k_adapter_swapped_bp(R) -> str:
    rows, rows2 = [], []
    for g, rs in groups_of(R):
        acc = np.zeros(10, np.int64)
        lab_change = chk_change = new_c = pos_a = pos_b = 0
        for r in rs:
            sw = r.run.extra["swapped"]
            ks, hs = sw["kiosk"], sw["home"]
            acc += [len(ks), int(ks["repairable"].sum()), int(ks["line"].isin(sw["kiosk_key_lines"]).sum()),
                    len(sw["kiosk_key_lines"]), len(r.run.extra["repaired"]["kiosk"]),
                    len(hs), int(hs["repairable"].sum()), int(hs["line"].isin(sw["home_key_lines"]).sum()),
                    len(sw["home_key_lines"]), int((hs["entry_mode"].str.strip() == "manual").sum())]
            a = r.C[["m", "T"]].assign(st=r.ht["rec"]["status"].to_numpy(), lab=r.ht["rec"]["label"].to_numpy(),
                                       pool=r.C["pool"].to_numpy())
            b = r.C2[["m", "T"]].assign(st2=r.ht2["rec"]["status"].to_numpy(), lab2=r.ht2["rec"]["label"].to_numpy())
            j = a.merge(b, on=["m", "T"], how="outer", indicator=True)
            both = j[j["_merge"] == "both"]
            lab_change += int(((both["lab"] >= 0) & (both["lab2"] >= 0) & (both["lab"] != both["lab2"])).sum())
            ctrl = list(HTN_REASONS.values())
            d1 = both["st"].isin(ctrl)
            d2 = both["st2"].isin(ctrl)
            reach = both["pool"].fillna(False).astype(bool)
            chk_change += int((reach & (d1 != d2)).sum())
            new_c += int((j["_merge"] == "right_only").sum())
            pos_a += int((sampled(r.ht["rec"])["label"] == 1).sum())
            pos_b += int((sampled(r.ht2["rec"])["label"] == 1).sum())
        rows.append([g] + [f_int(x) for x in acc])
        rows2.append([g, f_int(new_c), f_int(chk_change), f_int(lab_change), f_int(pos_a), f_int(pos_b)])
    return ("BP readings lost because systolic was not above diastolic (row log `implausible_bp` drops and "
            "`bp_removed` notes whose raw systolic is at or below diastolic), with the answer key's swapped mess as a "
            "cross-check. Repairable: swapping back gives a plausible reading.\n\n"
            + md_table(["Seed", "Kiosk lost", "Kiosk repairable", "Kiosk with key mess cuff_swapped",
                        "Key cuff_swapped lines", "Kiosk readings added by repair", "Home lost", "Home repairable",
                        "Home with key mess manual_swapped", "Key manual_swapped lines", "Home lost that are manual entries"],
                       rows)
            + "\n\nEffect of repairing them (RECOMMENDED hypertension rules; home repairs are manual entries, which D8 "
              "leaves out). Index dates are matched on member and index time.\n\n"
            + md_table(["Seed", "New candidate index dates (repaired kiosk readings)",
                        "Index dates whose control-check decision changes", "Labels that change (labelled in both)",
                        "Final-cohort positives, as is", "with repair"], rows2))


def k_events_member_count(R) -> str:
    rows = []
    for H in (365, 395, 425, 455):
        for d20 in "abc":
            name = f"d20{d20}_{H}"
            cells = []
            for r in R:
                e = int((sampled(r.dm[name])["label"] == 1).sum())
                cells.append(f"{f_int(e)} ({f_int(500 / e * N_MEMBERS) if e else 'none'})")
            ev = events_by_member(R, [dm_frame(r, name) for r in R])
            est, lo, hi = per20k(ev, len(R))
            mem = int((ev > 0).sum())
            p_, l_, h_ = wilson(mem, len(ev))
            rows.append([H, d20] + cells + [f"{f_num(est, 1)} ({f_num(lo, 1)} to {f_num(hi, 1)})",
                                            f"{f_num(p_ * N_MEMBERS, 1)} ({f_num(l_ * N_MEMBERS, 1)} to {f_num(h_ * N_MEMBERS, 1)})",
                                            f_int(500 / est * N_MEMBERS) if est else "none"])
    out = ("Diabetes label events (label 1 in the final cohort). Per seed: events (members needed for 500 events = "
           "500 / events x 20,000). Pooled: events per 20,000 members with a 95% interval from the spread between "
           "members (members are independent), members with at least one event per 20,000 (Wilson), and members "
           "needed for 500 events.\n\n"
           + md_table(["D2 H, days", "D20"] + [f"Seed {r.seed}" for r in R]
                      + ["Pooled events per 20,000", "Pooled members with an event per 20,000",
                         "Members needed for 500 events"], rows))
    rows = []
    for con in CONSTRUCT_CHECKS:
        for d20 in "abc":
            name = f"{con}_{d20}"
            cells = []
            for r in R:
                s = sampled(r.ht[name])
                e = int((s["label"] == 1).sum())
                mem = r.C.loc[s.index[s["label"] == 1], "m"].nunique()
                cells.append(f"{f_int(e)}; {f_int(mem)}")
            frames = [r.ht[name].assign(m=r.C["m"].to_numpy()) for r in R]
            ev = events_by_member(R, frames)
            est, lo, hi = per20k(ev, len(R))
            mem = int((ev > 0).sum())
            p_, l_, h_ = wilson(mem, len(ev))
            rows.append([CONSTRUCT_NAMES[con], d20] + cells
                        + [f"{f_num(est, 1)} ({f_num(lo, 1)} to {f_num(hi, 1)})",
                           f"{f_num(p_ * N_MEMBERS, 1)} ({f_num(l_ * N_MEMBERS, 1)} to {f_num(h_ * N_MEMBERS, 1)})",
                           f_int(500 / est * N_MEMBERS) if est else "none",
                           f_int(500 / (p_ * N_MEMBERS) * N_MEMBERS) if mem else "none"])
    out += ("\n\nHypertension label events (final cohort). Per seed: index-date events; members with an event.\n\n"
            + md_table(["D16 option", "D20"] + [f"Seed {r.seed}" for r in R]
                       + ["Pooled index-date events per 20,000", "Pooled members with an event per 20,000",
                          "Members needed for 500 index-date events", "Members needed for 500 members with an event"],
                       rows))
    return out


def _period_rates(frames, period_col):
    out = {}
    for f in frames:
        s = sampled(f)
        for p_, sub in s.groupby(period_col):
            a, b = out.get(p_, (0, 0))
            out[p_] = (a + int((sub["label"] == 1).sum()), b + len(sub))
    return out


def _compare_rows(task, frames, run_of, fam_col):
    rows = []
    groups = {"kept (labelled)": [], "dropped: window ends after the extract": [],
              "dropped: left before the window ended, no outcome": []}
    for f, r in zip(frames, run_of):
        for k in groups:
            st = "labelled" if k.startswith("kept") else k.replace("dropped: ", "drop:")
            sub = f[f["status"] == st]
            m, T = sub["m"].to_numpy(), sub["T"].to_numpy()
            groups[k].append(pd.DataFrame({
                "age": sub["age"].to_numpy(), "female": r.run.M["sex"].to_numpy()[m] == "F",
                "fam": r.run.M[fam_col].to_numpy()[m], "bmi": bmi_at(r.run, m, T), "pre": prediabetic_at(r.run, m, T)}))
    for k, parts in groups.items():
        d = pd.concat(parts)
        rows.append([task, k, f_int(len(d)), f_num(d["age"].mean(), 1), f_plain_share(int(d["female"].sum()), len(d)),
                     f_plain_share(int((d["fam"] == 1).sum()), int(d["fam"].notna().sum())),
                     f_num(d["bmi"].mean(), 1) + f" ({f_int(d['bmi'].notna().sum())})",
                     f_plain_share(int(d["pre"].sum()), len(d))])
    return rows


def k_censoring(R) -> str:
    out = []
    rows = []
    for g, rs in groups_of(R):
        dm_a = [r.dm["d20a_395"] for r in rs]
        dm_b = [r.dm["d20b_395"] for r in rs]
        ht_a = [r.ht["B_a"] for r in rs]
        ht_b = [r.ht["B_b"] for r in rs]
        rows.append([g, "diabetes", f_int(sum(int(f["leaver_pos"].sum()) for f in dm_a)),
                     f_int(sum(int((f["leaver_pos"] & f["sampled"]).sum()) for f in dm_a)),
                     f_int(sum(int(f["past_extract_pos"].sum()) for f in dm_b)),
                     f_int(sum(int((f["past_extract_pos"] & f["sampled"]).sum()) for f in dm_b))])
        rows.append([g, "hypertension", f_int(sum(int(f["leaver_pos"].sum()) for f in ht_a)),
                     f_int(sum(int((f["leaver_pos"] & f["sampled"]).sum()) for f in ht_a)),
                     f_int(sum(int(f["past_extract_pos"].sum()) for f in ht_b)),
                     f_int(sum(int((f["past_extract_pos"] & f["sampled"]).sum()) for f in ht_b))])
    out.append("Positives kept only by the leaver rule (option a: left before the window ended, outcome before "
               "leaving) and positives kept only by keeping windows past the extract (option b).\n\n"
               + md_table(["Seed", "Task", "Leaver positives, before sampling", "final cohort",
                           "Past-extract positives under (b), before sampling", "final cohort"], rows))
    rows = []
    for g, rs in groups_of(R):
        for task, names, pcol in (("diabetes", ("d20a_395", "d20b_395", "d20c_395"), "year"),
                                  ("hypertension", ("B_a", "B_b", "B_c"), "half")):
            rates = []
            for nm in names:
                if task == "diabetes":
                    frames = [dm_frame(r, nm) for r in rs]
                else:
                    frames = [r.ht[nm].assign(half=r.C["half"].to_numpy()) for r in rs]
                rates.append(_period_rates(frames, pcol))
            periods = sorted(set().union(*[set(x) for x in rates]))
            tot = [(sum(a for a, _ in x.values()), sum(b for _, b in x.values())) for x in rates]
            rows.append([g, task, "all"] + [f"{f_share(a, b)} [{f_int(a)} of {f_int(b)}]" for a, b in tot])
            if g == "pooled":
                for p_ in periods:
                    label = (f"{int(p_)}" if task == "diabetes" else f"{int(p_)} {'H2' if p_ % 1 else 'H1'}")
                    rows.append([g, task, label] + [f"{f_share(*x.get(p_, (0, 0)))} [{f_int(x.get(p_, (0, 0))[0])} of "
                                                    f"{f_int(x.get(p_, (0, 0))[1])}]" for x in rates])
    out.append("Label rate (final cohort) under D20 options (a) as recommended, (b) positives kept past the extract "
               "and for leavers, (c) full follow-up only; overall per seed, and pooled by Indian index year "
               "(diabetes) or half-year (hypertension). Cells: rate (interval) [positives of index dates].\n\n"
               + md_table(["Seed", "Task", "Period", "(a)", "(b)", "(c)"], rows))
    rows = []
    rows += _compare_rows("diabetes", [dm_frame(r, "rec") for r in R], R, "fam_dm")
    rows += _compare_rows("hypertension", [r.ht["rec"].assign(m=r.C["m"].to_numpy(), T=r.C["T"].to_numpy(),
                                                                 age=r.C["age"].to_numpy()) for r in R], R, "fam_htn")
    out.append(f"Dropped against kept index dates at the follow-up step (option a; pooled over seeds {seeds_text(R)}; "
               "before sampling). Family history is the share recorded yes among those recorded (diabetes or "
               "hypertension history for each task); BMI from the latest kiosk weight and height visible at T (index "
               "dates with both); prediabetic range: the most recently released HbA1c (5.7 to 6.4%) or fasting "
               "glucose (100 to 125 mg/dL) at T.\n\n"
               + md_table(["Task", "Group", "Index dates", "Mean age", "Share women", "Share with family history",
                           "Mean BMI (index dates with BMI)", "Share prediabetic at T"], rows))
    rows = []
    for g, rs in groups_of(R):
        for task in ("diabetes", "hypertension"):
            for opt in "abc":
                lost = ev_lost = 0
                Ts = []
                for r in rs:
                    if task == "diabetes":
                        f = dm_frame(r, f"d20{opt}_395")
                        pos = (f["onset_t"] > f["T"]) & (f["onset_t"] <= f["T"] + f["H"])
                    else:
                        f = r.ht[f"B_{opt}"].assign(T=r.C["T"].to_numpy())
                        pos = f["comp_t"] < NEVER
                    dropped = f["status"].isin(["drop:window ends after the extract",
                                                "drop:left before the window ended, no outcome"])
                    lost += int(dropped.sum())
                    ev_lost += int((dropped & pos).sum())
                    Ts.append(f.loc[f["sampled"], "T"].to_numpy())
                Ts = np.concatenate(Ts)
                rows.append([g, task, opt, f_int(lost), f_int(ev_lost),
                             ist_date_text(Ts.min()) if len(Ts) else "none", ist_date_text(Ts.max()) if len(Ts) else "none"])
    out.append("Index dates dropped at the follow-up step under each D20 option, events lost among them (outcome seen "
               "in the window), and the first and last index dates of the final cohort (Indian dates).\n\n"
               + md_table(["Seed", "Task", "D20", "Index dates dropped", "Events lost", "First kept index date",
                           "Last kept index date"], rows))
    return "\n\n".join(out)


def _window_8_readings(r: Result) -> tuple[int, int]:
    """14-day windows (ending at a reading) inside label windows that reach 8 device readings but not 8
    sessions, over RECOMMENDED labelled index dates: (windows, index dates with one)."""
    o, C = r.ht["rec"], r.C
    lab = np.flatnonzero((o["status"] == "labelled").to_numpy())
    m, T = C["m"].to_numpy()[lab], C["T"].to_numpy()[lab]
    Hm = r.run.HB
    q, rr = in_range(m, T + 1, T + 182 * DAY, Hm["m"].to_numpy(), Hm["t"].to_numpy())
    keep = (Hm["a"].to_numpy()[rr] <= EXTRACT) & ~Hm["manual"].to_numpy()[rr]
    q, rr = q[keep], rr[keep]
    t = Hm["t"].to_numpy()[rr]
    sid = session_ids(q, t)
    last = np.r_[np.flatnonzero(np.diff(sid)), len(sid) - 1] if len(sid) else np.zeros(0, np.int64)
    sq, st = q[last], t[last]
    c_read = comp(q, t)
    n_read = np.arange(len(t)) - np.searchsorted(c_read, comp(q, t - 14 * DAY + 1), "left") + 1
    c_s = comp(sq, st)
    n_sess = np.searchsorted(c_s, comp(q, t), "right") - np.searchsorted(c_s, comp(q, t - 14 * DAY + 1), "left")
    hit = (n_read >= 8) & (n_sess < 8)
    return int(hit.sum()), len(np.unique(q[hit]))


def k_htn_sessions(R) -> str:
    rows, rows2 = [], []
    for g, rs in groups_of(R):
        n_read = n_anch = n_chain = multi_dev = 0
        dist = np.zeros(4, np.int64)
        w_hit = idx_hit = diff = diff_s = 0
        for r in rs:
            Hm = r.run.HB
            m, t = Hm["m"].to_numpy(), Hm["t"].to_numpy()
            a = session_ids(m, t, anchored=True)
            c = session_ids(m, t, anchored=False)
            n_read += len(t)
            n_anch += int(a[-1] + 1) if len(a) else 0
            n_chain += int(c[-1] + 1) if len(c) else 0
            sizes = np.bincount(a)
            dist += [int((sizes == 1).sum()), int((sizes == 2).sum()), int((sizes == 3).sum()), int((sizes >= 4).sum())]
            multi_dev += int((r.run.extra["home_devices"] > 1).sum())
            w, i = _window_8_readings(r)
            w_hit += w
            idx_hit += i
            x, y = r.ht["rec"], r.ht["readings"]
            diff += int(((x["label"] >= 0) & (y["label"] >= 0) & (x["label"] != y["label"])).sum())
            diff_s += int((sampled(y)["label"] == 1).sum() - (sampled(x)["label"] == 1).sum())
        rows.append([g, f_int(n_read), f_int(n_anch), f_int(n_chain)] + [f_int(v) for v in dist] + [f_int(multi_dev)])
        rows2.append([g, f_int(w_hit), f_int(idx_hit), f_int(diff), f_int(diff_s)])
    return ("Home BP readings and sessions (all canonical home readings, grouped per member).\n\n"
            + md_table(["Seed", "Home readings", "Anchored sessions", "Chained sessions", "Sessions of 1 reading", "2",
                        "3", "4 or more", "Members with more than one device_id (raw export; expected 0)"], rows)
            + "\n\nInside the label windows of RECOMMENDED labelled index dates (device readings): 14-day windows "
              "ending at a reading that reach 8 readings but not 8 sessions; and hypertension index dates whose label "
              "differs between the sessions rule and the readings rule.\n\n"
            + md_table(["Seed", "Windows with 8 readings but under 8 sessions", "Index dates with such a window",
                        "Labels that differ (labelled under both, before sampling)",
                        "Change in final-cohort positives, readings minus sessions"], rows2))


def _truth_measures(s: pd.DataFrame, C: pd.DataFrame, window: str = "") -> list:
    """Label rate, then PPV and sensitivity against true loss of control and against any uncontrolled
    window month, for one sampled hypertension cohort (s: htn_run rows; C: the candidate facts).
    Sensitivity is within this cohort and ends with its denominator. window "_inner" uses only the
    window months lying fully inside (T, T + 182 days]."""
    y = s["label"].to_numpy() == 1
    loss = C.loc[s.index, "true_loss" + window].to_numpy()
    anyw = C.loc[s.index, "true_any_unc_window" + window].to_numpy()
    return [f_int(len(s)), f_int(y.sum()), f_share(int(y.sum()), len(s)), f_share(int((y & loss).sum()), int(y.sum())),
            f_sens(int((y & loss).sum()), int(loss.sum())), f_share(int((y & anyw).sum()), int(y.sum())),
            f_sens(int((y & anyw).sum()), int(anyw.sum()))]


def _cat_ht(rs, name, which="C"):
    s = pd.concat([sampled(r.ht[name]).set_index(r.ht[name].index[r.ht[name]["sampled"]] + 10**8 * k)
                   for k, r in enumerate(rs)])
    C = pd.concat([r.C.set_index(r.C.index + 10**8 * k) for k, r in enumerate(rs)])
    return s, C


def k_htn_manual(R) -> str:
    rows, rows2 = [], []
    for g, rs in groups_of(R):
        n = man = owners = owners_man = change = lab_both = 0
        pos_in = pos_ex = 0
        multi = 0
        for r in rs:
            Hm = r.run.HB
            n += len(Hm)
            man += int(Hm["manual"].sum())
            per = Hm.groupby("m")["manual"].any()
            owners += len(per)
            owners_man += int(per.sum())
            x, y = r.ht["rec"], r.ht["manual_in"]
            both = (x["label"] >= 0) & (y["label"] >= 0)
            lab_both += int(both.sum())
            change += int((both & (x["label"] != y["label"])).sum())
            pos_ex += int((sampled(x)["label"] == 1).sum())
            pos_in += int((sampled(y)["label"] == 1).sum())
            multi += int((Hm.groupby("m")["device_id"].nunique() > 1).sum())
        rows.append([g, f_plain_share(man, n), f_plain_share(owners_man, owners), f_int(change),
                     f_share(change, lab_both), f_int(pos_ex), f_int(pos_in), f_int(multi)])
        for name, label in (("rec", "manual left out (D8)"), ("manual_in", "manual included")):
            s, C = _cat_ht(rs, name)
            man_m = set()
            for k, r in enumerate(rs):
                man_m |= {(k, int(mm)) for mm in r.run.HB.loc[r.run.HB["manual"], "m"].unique()}
            ks = (s.index // 10**8).to_numpy()
            sel = np.array([(int(a), int(b)) in man_m for a, b in zip(ks, C.loc[s.index, "m"].to_numpy())], bool)
            rows2.append([g, label] + _truth_measures(s[sel], C))
    return ("Manual home entries, with entry_mode joined from the raw home file on member and reading time.\n\n"
            + md_table(["Seed", "Share of home readings that are manual", "Share of cuff owners with a manual reading",
                        "Index dates whose label changes when manual readings are left out",
                        "Share of index dates labelled under both", "Final-cohort positives, manual left out",
                        "manual included", "Cuff owners with more than one device_id (canonical, expected 0)"], rows)
            + "\n\nIndex dates of members with any manual reading (final cohorts): PPV and sensitivity against true "
              "loss of control (i) and against any truly uncontrolled window month (ii).\n\n"
            + md_table(["Seed", "Home readings", "Index dates", "Label 1", "Label rate", "PPV (i)", "Sensitivity (i)",
                        "PPV (ii)", "Sensitivity (ii)"], rows2))


def k_htn_construct_options(R) -> str:
    rows, rows2, rows3 = [], [], []
    for g, rs in groups_of(R):
        for con in CONSTRUCT_CHECKS:
            name = f"{con}_a"
            s, C = _cat_ht(rs, name)
            cand = sum(int(r.C["incl"].sum()) for r in rs)
            atrisk = sum(int(r.ht[name]["status"].isin(["labelled", "drop:window ends after the extract",
                                                        "drop:left before the window ended, no outcome"]).sum()) for r in rs)
            y = s["label"].to_numpy() == 1
            mem = sum(r.C.loc[sampled(r.ht[name]).index[sampled(r.ht[name])["label"] == 1], "m"].nunique() for r in rs)
            unc = C.loc[s.index, "true_unc_index"].to_numpy()
            au = auroc(C.loc[s.index, "sbp"].to_numpy(), y)
            rows.append([g, CONSTRUCT_NAMES[con], f_int(cand), f_int(atrisk)] + _truth_measures(s, C)[:3]
                        + [f_int(mem)] + _truth_measures(s, C)[3:]
                        + [f_plain_share(int(unc.sum()), len(s)), f_plain_share(int((unc & y).sum()), int(y.sum())),
                           f_plain_share(int((unc & ~y).sum()), int((~y).sum())), f_num(au, 3)])
            if g == "pooled":
                hi = C.loc[s.index, "high"].to_numpy()
                cuff = C.loc[s.index, "cuff_before"].to_numpy()
                reach = hit = reach_c = hit_c = 0
                for r in rs:
                    o = r.ht[name]
                    if "reached_c" in o:
                        rc = o["reached_c"].to_numpy()
                        h_ = o["status"].isin([HTN_REASONS["c"], HTN_REASONS["ck"]]).to_numpy()
                        cb = r.C["cuff_before"].to_numpy()
                        reach += int((rc & cb).sum())
                        hit += int((rc & cb & h_).sum())
                        reach_c += int((rc & ~cb).sum())
                        hit_c += int((rc & ~cb & h_).sum())
                rows2.append([CONSTRUCT_NAMES[con], f_share(int((y & hi).sum()), int(hi.sum())),
                              f_share(int((y & ~hi).sum()), int((~hi).sum())),
                              f_share(hit, reach) if reach else "no 90-day check", f_share(hit_c, reach_c) if reach_c else "no 90-day check"])
                for flag, lab in ((True, "cuff before T"), (False, "no cuff before T")):
                    sel = cuff == flag
                    rows3.append([CONSTRUCT_NAMES[con], lab] + _truth_measures(s[sel], C))
    return ("Hypertension at-risk constructs (D16, with D7 and every other choice RECOMMENDED; D20 a). PPV and "
            "sensitivity against (i) true loss of control (controlled in the index month, uncontrolled in a window "
            "month) and (ii) any truly uncontrolled window month (section 7.3). 'Truly uncontrolled' = monthly true "
            "systolic 140 or more or diastolic 90 or more, Indian months. AUROC: the index systolic reading alone "
            "against the label. Sensitivity is measured within each option's own final cohort, and the options "
            "have different at-risk sets, so each sensitivity ends with its denominator (the index dates with a "
            "true event in that cohort) and is not directly comparable across options.\n\n"
            + md_table(["Seed", "Option", "Included kiosk readings (after step 3)", "At-risk index dates", "Final cohort", "Label 1",
                        "Label rate", "Members with a positive", "PPV (i)", "Sensitivity (i)", "PPV (ii)",
                        "Sensitivity (ii)", "Truly uncontrolled in the index month: all", "among positives",
                        "among negatives", "AUROC of index systolic"], rows)
            + f"\n\nPooled over seeds {seeds_text(R)}: label rate when the index reading is high (140/90 or more) or "
              "not (only possible where the construct allows a high index reading), and the share of index dates "
              "reaching the 90-day check that it excludes, by cuff ownership before T (any home reading available by T).\n\n"
            + md_table(["Option", "Label rate, index reading high", "index reading not high",
                        "90-day check excludes: cuff before T", "no cuff before T"], rows2)
            + f"\n\nBy cuff ownership before T (pooled, final cohorts).\n\n"
            + md_table(["Option", "Cuff", "Index dates", "Label 1", "Label rate", "PPV (i)", "Sensitivity (i)",
                        "PPV (ii)", "Sensitivity (ii)"], rows3))


def k_htn_index_timing(R) -> str:
    rows, rows2 = [], []
    for g, rs in groups_of(R):
        n_days = with_k = 0
        delays, gaps = [], []
        per_half = []
        per_half_r = []
        ch = both_s = ch_s = pos_x = pos_y = 0
        for r in rs:
            days = r.run.extra["days"]
            three = days[days["n_tests"] >= 3]
            K = r.run.KB
            kd = pd.DataFrame({"m": K["m"], "day": ist_day(K["t"].to_numpy()), "a": K["a"]}).groupby(["m", "day"])["a"].min()
            j = three.join(kd, on=["m", "day"])
            n_days += len(three)
            with_k += int(j["a"].notna().sum())
            delays.append((K["a"] - K["t"]).to_numpy() / 60)
            d1 = j[j["d1"] & j["a"].notna()]
            gaps.append(((d1["T_all"] - d1["a"]) / 3600).to_numpy())
            C = r.C[r.C["incl"]]
            per_half.append(C.groupby(["m", "half"]).size().to_numpy())
            st = r.ht["rec"]["status"]
            at = st.isin(["labelled", "drop:window ends after the extract", "drop:left before the window ended, no outcome"])
            per_half_r.append(r.C[at.to_numpy()].groupby(["m", "half"]).size().to_numpy())
            x, y = r.ht["rec"], r.ht["ext"]
            ch += int(((x["label"] >= 0) & (y["label"] >= 0) & (x["label"] != y["label"])).sum())
            # final cohorts: the two sampled cohorts can hold different index dates, so they are matched on the
            # candidate row (one member's kiosk reading, so the same member and index time) before labels are compared
            sx, sy = sampled(x)["label"], sampled(y)["label"]
            common = sx.index.intersection(sy.index)
            both_s += len(common)
            ch_s += int((sx.loc[common] != sy.loc[common]).sum())
            pos_x += int((sx == 1).sum())
            pos_y += int((sy == 1).sum())
        dl, gp = np.concatenate(delays), np.concatenate(gaps)
        ph, phr = np.concatenate(per_half), np.concatenate(per_half_r)
        rows.append([g, f_int(n_days), f_share(with_k, n_days), f_q(dl, (0.5, 0.9, 0.99, 1.0), 0),
                     f_q(gp, (0.0, 0.5, 0.9, 1.0), 1), f_int(ch), f_int(both_s), f_int(ch_s), f_int(pos_x), f_int(pos_y)])
        rows2.append([g] + [f_int((ph == k).sum()) for k in (1, 2, 3)] + [f_int((ph >= 4).sum())]
                     + [f_int((phr == k).sum()) for k in (1, 2, 3)] + [f_int((phr >= 4).sum())])
    return ("Kiosk index timing (D9) and the hypertension dating convention (D11). The last five columns compare the "
            "label as written (the whole rule after T) with a variant in which readings at or before T may help "
            "complete it, bounded as D11's alternative needs: a high kiosk reading at most "
            f"{EXT_KIOSK_GAP_DAYS} days before T may pair with a high kiosk reading after T (in the window) at "
            f"least 7 and at most {EXT_KIOSK_GAP_DAYS} days later (an assumed maximum gap, evidence only; pairs "
            "wholly after T are as written), and a home 14-day window may start before T but must end after it. "
            "One-per-half-year sampling runs separately on each, so the two final cohorts are matched on "
            "member and index time (the same candidate kiosk reading) and only index dates in both are compared; "
            "the positives of each final cohort are given beside them.\n\n"
            + md_table(["Seed", "Check-up days (3 or more tests)", "with a same-day kiosk reading",
                        "Kiosk sync delay, minutes (p50, p90, p99, max)",
                        "Hours from the same-day kiosk sync to the check-up's diabetes index time (min, median, p90, max)",
                        "At-risk index dates whose label changes if readings at or before T may help (labelled under both)",
                        "Final-cohort index dates in both sampled cohorts (matched on member and index time)",
                        "of these, labels that change", "Final-cohort positives, as written",
                        "if readings at or before T may help"], rows)
            + "\n\nCandidate kiosk readings per member per Indian half-year: member-half-years with 1, 2, 3, or 4 or "
              "more candidates (included members), then the same for at-risk index dates (RECOMMENDED).\n\n"
            + md_table(["Seed", "1", "2", "3", "4 or more", "At risk: 1", "2", "3", "4 or more"], rows2))


def k_htn_label_quality(R) -> str:
    out = []
    groups = list(groups_of(R))
    steps = []

    def row(name, f):
        vals = [_cnt(rs, f) for _, rs in groups]
        steps.append([name] + [_cell(v) for v in vals])

    st = lambda name: (lambda r: (r.ht["rec"]["status"].to_numpy() == name, r.C["m"].to_numpy()))  # noqa: E731
    row("2. Candidate kiosk BP readings visible by the extract", lambda r: (np.ones(len(r.C), bool), r.C["m"].to_numpy()))
    row("3. Dropped: not aged 21 or over, or not enrolled, at T", st("not_included"))
    row("After step 3 (included)", lambda r: (r.C["incl"].to_numpy(), r.C["m"].to_numpy()))
    for reason in ("at-risk: not diagnosed", "at-risk: no BP dispensing in the 180 days before T",
                   HTN_REASONS["a"], HTN_REASONS["b"], HTN_REASONS["c"]):
        row(f"Excluded, {reason.replace('at-risk: ', '')}", st(reason))
    row("At risk (step 4)", lambda r: (r.ht["rec"]["status"].isin(["labelled", "drop:window ends after the extract",
                                                                   "drop:left before the window ended, no outcome"]).to_numpy(),
                                       r.C["m"].to_numpy()))
    row("Dropped: window ends after the extract", st("drop:window ends after the extract"))
    row("Dropped: left before the window ended, no outcome", st("drop:left before the window ended, no outcome"))
    row("Labelled (step 5)", st("labelled"))
    row("After one-per-half-year sampling", lambda r: (r.ht["rec"]["sampled"].to_numpy(), r.C["m"].to_numpy()))
    row("Label 1", lambda r: (r.ht["rec"]["sampled"].to_numpy() & (r.ht["rec"]["label"].to_numpy() == 1), r.C["m"].to_numpy()))
    row("Label 0", lambda r: (r.ht["rec"]["sampled"].to_numpy() & (r.ht["rec"]["label"].to_numpy() == 0), r.C["m"].to_numpy()))
    cuff = []
    for g, rs in groups:
        s, C = _cat_ht(rs, "rec")
        cuff.append(f_plain_share(int(C.loc[s.index, "cuff_before"].sum()), len(s)))
    steps.append(["Share of final index dates whose member had a home cuff before T"] + cuff)
    out.append("Hypertension cohort flow, RECOMMENDED set. Cells: index dates (members), members counted per run and "
               "added. Section 5 step numbers where a row has one (step 1, members with a record, is in `dm_flow`); "
               "inclusion (step 3) is checked at each candidate's T.\n\n" + md_table(["Step"] + [g for g, _ in groups], steps))
    rows = []
    for g, rs in groups:
        s, C = _cat_ht(rs, "rec")
        p_ = s[s["label"] == 1]
        c = C.loc[p_.index]
        loss = c["true_loss"].to_numpy()
        unc = c["true_unc_index"].to_numpy()
        anyw = c["true_any_unc_window"].to_numpy()
        none_ = ~unc & ~anyw
        other = ~loss & ~unc & ~none_
        rows.append([g, f_int(len(p_)), f_int(loss.sum()), f_int((unc & anyw).sum()), f_int((unc & ~anyw).sum()),
                     f_int(none_.sum()), f_int(other.sum()), f_int((~anyw).sum())])
    out.append("Label-1 index dates of the final cohort by truth group (Indian months; 'uncontrolled' = true systolic "
               "140 or more or diastolic 90 or more). The groups are exclusive and add up to Label 1; the last column "
               "adds the two groups with no truly uncontrolled window month, so Label 1 minus it is the numerator "
               "of PPV (ii) below.\n\n"
               + md_table(["Seed", "Label 1", "True loss of control",
                           "Truly uncontrolled in the index month, and in a window month",
                           "Truly uncontrolled in the index month, in no window month",
                           "Index month not uncontrolled, no truly uncontrolled window month",
                           "Other (index month missing)", "All with no truly uncontrolled window month"], rows))
    rows = []
    for name, label in (("rec", "full label"), ("kiosk_only", "kiosk-only label")):
        for g, rs in groups:
            s, C = _cat_ht(rs, name)
            subsets = [("all", np.ones(len(s), bool))]
            if g == "pooled":
                sex = np.concatenate([r.run.M["sex"].to_numpy()[r.C.loc[sampled(r.ht[name]).index, "m"].to_numpy()] for r in rs])
                band = age_band(C.loc[s.index, "age"].to_numpy())
                cuff = C.loc[s.index, "cuff_before"].to_numpy()
                subsets += [("men", sex == "M"), ("women", sex == "F")]
                subsets += [(nm, band == nm) for _, _, nm in AGE_BANDS]
                subsets += [("cuff before T", cuff), ("no cuff before T", ~cuff)]
            for sg, sel in subsets:
                rows.append([label, g, sg] + _truth_measures(s[sel], C))
    out.append("Label rate, PPV and sensitivity against true loss of control (i, the chosen construct) and against "
               "any truly uncontrolled window month (ii), for the full label and the kiosk-only label (final cohorts; "
               "subgroups pooled; each sensitivity ends with its denominator).\n\n"
               + md_table(["Label", "Seed", "Subgroup", "Index dates", "Label 1", "Label rate", "PPV (i)",
                           "Sensitivity (i)", "PPV (ii)", "Sensitivity (ii)"], rows))
    rows = []
    for g, rs in groups:
        s, C = _cat_ht(rs, "rec")
        for window, label in (("", "months after T's month up to the month containing T + 182 days (as above)"),
                              ("_inner", "only months fully inside (T, T + 182 days]")):
            rows.append([g, label] + _truth_measures(s, C, window)[3:])
    out.append("Truth window check (full label, RECOMMENDED, final cohorts). The truth uses whole Indian months, so "
               "its window differs from the label window (T, T + 182 days]: it leaves out the rest of T's own month "
               "and includes all of the month containing T + 182 days, up to about 30 days past the label window. "
               "Truth events in those extra days are counted as hits for labels that cannot see them, so the first "
               "row's PPV is biased up; the second row drops the last, partial month (so it misses up to a month "
               "of the label window instead, biasing PPV down). The two rows bracket the effect.\n\n"
               + md_table(["Seed", "Truth window", "PPV (i)", "Sensitivity (i)", "PPV (ii)", "Sensitivity (ii)"], rows))
    return "\n\n".join(out)


def k_truth_treatment(R) -> str:
    rows = []
    for g, rs in groups_of(R):
        n = tr = mo = 0
        nd = 0
        split = {"PCOS metformin only": 0, "truly diabetes-treated": 0, "neither": 0}
        pcos_no = 0
        for r in rs:
            o, C = r.ht["rec"], r.C
            at = o["status"].isin(["labelled", "drop:window ends after the extract",
                                   "drop:left before the window ended, no outcome"]).to_numpy()
            n += int(at.sum())
            tr += int((at & C["true_bp_treated"].to_numpy()).sum())
            mo += int((at & C["monthly_on_treatment"].to_numpy()).sum())
            od, X = r.dm["rec"], r.X
            T = X["T"].to_numpy()
            only = (od["r2"] & (od["n_reasons"] == 1)).to_numpy() & (X["e2_a10"].to_numpy() <= T)
            nd += int(only.sum())
            tt = _truth_treat(r, X["m"].to_numpy(), T)
            for k in split:
                split[k] += int((only & (tt == k)).sum())
            TT = r.run.T
            pcos_no += int((TT["pcos_metformin"] & (TT["dm_dx_at"] < NEVER) & (TT["dm_treat_at"] >= NEVER)).sum())
        rows.append([g, f_int(n), f_share(tr, n), f_share(mo, n), f_int(nd)] + [f_int(split[k]) for k in split]
                    + [f_int(pcos_no)])
    return ("Truth treatment (design 7.4). Hypertension at-risk index dates (RECOMMENDED, before the follow-up step): "
            "truly on BP treatment (htn_treat_at at or before T) against monthly on_treatment in the index month. "
            "Diabetes index dates excluded only by a glucose-lowering dispensing (item 2 through an A10 row, no other "
            "item), by the truth treatment at T. Last column: PCOS-metformin members later diagnosed with diabetes "
            "who have no dm_treat_at.\n\n"
            + md_table(["Seed", "Hypertension at-risk index dates", "Truly on BP treatment", "Monthly on_treatment",
                        "Diabetes index dates excluded only by a dispensing", "PCOS metformin only",
                        "Truly diabetes-treated", "Neither", "PCOS members diagnosed later without dm_treat_at"], rows))


# ------------------------------------------------------------------ the generated block

KEYS = [
    ("runs", "all", k_runs),
    ("dm_flow", "D1 to D20 (diabetes)", k_dm_flow),
    ("dm_checkup_days", "D1", k_dm_checkup_days),
    ("dm_index_time", "D1", k_dm_index_time),
    ("dm_next_checkup_gap", "D2", k_dm_next_checkup_gap),
    ("dm_dating_horizon", "D11, D2", k_dm_dating_horizon),
    ("dm_pair_gaps", "D12, D11", k_dm_pair_gaps),
    ("dm_gap_options", "D12, D6", k_dm_gap_options),
    ("dm_member_onset_check", "D11, D12, D3 (leakage test 1)", k_dm_member_onset_check),
    ("dm_confirmation_cutoff", "D11, D20", k_dm_confirmation_cutoff),
    ("dm_prev_checkup_lookback", "D3", k_dm_prev_checkup_lookback),
    ("dm_d3_extra_exclusions", "D3", k_dm_d3_extra_exclusions),
    ("dm_truth_groups", "D17, D13, D2", k_dm_truth_groups),
    ("dm_noise_band", "D17", k_dm_noise_band),
    ("dm_glucose_tested", "section 7.6 (guide 12.6)", k_dm_glucose_tested),
    ("dm_joining_options", "D13", k_dm_joining_options),
    ("dm_pregnancy_gap", "section 3.2 pregnancy gap", k_dm_pregnancy_gap),
    ("lists_codes_texts_drugs", "D4, D4a, D4b, D4c", k_lists_codes_texts_drugs),
    ("dm_other_dm_texts", "D14", k_dm_other_dm_texts),
    ("dm_metformin_only", "D6, section 3.2, inputs item 10", k_dm_metformin_only),
    ("dm_exclusions_by_class", "D6", k_dm_exclusions_by_class),
    ("dm_strips", "section 3.2 item 2", k_dm_strips),
    ("dm_rule3_inferred", "D5, D12, D18", k_dm_rule3_inferred),
    ("adapter_glucose_rules", "D19a, D19c", k_adapter_glucose_rules),
    ("adapter_swapped_bp", "D19b", k_adapter_swapped_bp),
    ("events_member_count", "D2, D16, D20, inputs item 13", k_events_member_count),
    ("censoring", "D20, section 6", k_censoring),
    ("htn_sessions", "D15", k_htn_sessions),
    ("htn_manual", "D8", k_htn_manual),
    ("htn_construct_options", "D16", k_htn_construct_options),
    ("htn_index_timing", "D9, D11", k_htn_index_timing),
    ("htn_label_quality", "D16, D17, section 4.4, section 5", k_htn_label_quality),
    ("truth_treatment", "inputs item 10 (section 7.4)", k_truth_treatment),
]


def build_block(R: list, main_seed: int) -> str:
    n_mem = sum(r.run.n for r in R)
    head = (f"Generated by `scripts/label_options_evidence.py`, an evidence prototype (not the step 4b code); do not "
            f"edit by hand. Data: {len(R)} synthetic exports of {N_MEMBERS:,d} members each, seed {main_seed} (the "
            f"project's standard seed), seeds {', '.join(str(s) for s in REVIEWER_SEEDS)} (the reviewers' seeds) and "
            f"seed {FRESH_SEED} (fresh); 'pooled' adds counts over the {len(R)} runs ({n_mem:,d} members). Extract date "
            f"30 September 2026, 23:59:59 Indian time. Keys are in the order of the evidence list; each names the "
            f"decisions it informs. Every sensitivity is measured within its own row's final cohort, so where options "
            f"change the cohort the denominators differ; each sensitivity cell ends with its denominator ('of N', "
            f"the index dates with a true event).")
    parts = [head]
    TABLE_LOG.clear()
    for key, decision, fn in KEYS:
        t0 = time.time()
        CURRENT_KEY[0] = key
        body = fn(R, main_seed) if key == "runs" else fn(R)
        CURRENT_KEY[0] = None
        parts.append(f"#### `{key}` ({decision})\n\n{body}")
        print(f"  {key}: {time.time() - t0:.1f}s", flush=True)
    text = "\n\n".join(parts)
    check_dashes(text)
    return text


def check_dashes(text: str) -> None:
    """The project's prose rule: no em dash, en dash or double hyphen (table rules excepted)."""
    bad = [line for line in text.splitlines()
           if "—" in line or "–" in line or "--" in line.replace("|---", "|")]
    if bad:
        raise RuntimeError("generated text contains an em dash, an en dash or a double hyphen, in:\n"
                           + "\n".join(bad[:5]))


# ------------------------------------------------------------------ the short summary for the design
# The design's block is a summary of the full evidence: for each decision of section 11.1 that names
# evidence keys, one small table of pooled headline figures for the recommended option and the other
# options, quoted cell for cell from the tables of the full evidence (TABLE_LOG), never recomputed.

STUDY_REL = "docs/study/label_options_4a.md"
REC = " (recommended)"
NOT_MEASURED = "not measured"


class Ev:
    """Looks up cells of the full evidence's tables by key, column names and row values."""

    def __init__(self, log: dict):
        self.log = log

    def table(self, key: str, cols: list, tag=None):
        found = [(h, b) for h, b, t in self.log.get(key, [])
                 if all(c in h for c in cols) and (tag is None or t == tag)]
        if len(found) != 1:
            raise RuntimeError(f"summary: key {key} has {len(found)} tables with columns {cols} (tag {tag})")
        return found[0]

    def get(self, key: str, col: str, w: dict | None = None, tag=None) -> str:
        """The one cell in column col of the row whose cells match w ({column: value}); the table is the
        key's only table holding col and every column of w (and, if given, the tag)."""
        w = w or {}
        h, b = self.table(key, [col, *w], tag)
        rows = [r for r in b if all(r[h.index(c)] == v for c, v in w.items())]
        if len(rows) != 1:
            raise RuntimeError(f"summary: key {key}, column {col}, rows {w}: {len(rows)} rows match")
        return rows[0][h.index(col)]


def _p(**w):
    """A row filter: Seed = pooled plus the given columns."""
    return {"Seed": "pooled", **w}


def s_d1(e: Ev):
    k = "dm_index_time"
    n = e.get(k, "Check-ups", w=_p())
    rows = [["latest release of every version visible by the extract" + REC, n,
             e.get(k, "T minus collection, hours (i)", w=_p()), e.get(k, "Own final diabetic-range value hidden at T (i)", w=_p())],
            ["latest release of first versions only", n, e.get(k, "(ii)", w=_p()), e.get(k, "hidden at T (ii)", w=_p())]]
    c = "dm_checkup_days"
    notes = [f"The check-up rule finds {e.get(c, 'Share identified by D1', w=_p())} of the "
             f"{e.get(c, 'True check-up days with a visible row', w=_p())} true check-up days with a visible row; "
             f"repeat or confirmation days taken as check-ups: "
             f"{e.get(c, 'Repeat or confirmation days identified as check-ups', w=_p())}."]
    return (["Index time", "Check-ups", "Hours from collection to T (median, p90, p99, max)",
             "Own final diabetic-range value hidden at T"], rows, notes)


def _horizon(e: Ev, dating: str, H: str, col: str) -> str:
    return e.get("dm_dating_horizon", col, tag="pooled", w={"Dating": dating, "H, days": H})


def s_d2(e: Ev):
    rows = []
    for H in ("395", "365", "425", "455"):
        rows.append([H + (REC if H == "395" else "")]
                    + [_horizon(e, "first event", H, c) for c in ("After sampling", "Label 1", "Label rate",
                                                                  "Incident PPV", "Incident sensitivity")]
                    + [e.get("events_member_count", "Members needed for 500 events", w={"D2 H, days": H, "D20": "a"})])
    k = "dm_next_checkup_gap"
    notes = [f"Index dates whose next attended check-up falls within 395 days of T: {e.get(k, '395', w=_p())}; with "
             f"no later check-up while enrolled: {e.get(k, 'No later check-up while enrolled', w=_p())}."]
    return (["H, days (first-event dating)", "Index dates", "Label 1", "Label rate", "Incident PPV",
             "Incident sensitivity", "Members needed for 500 events"], rows, notes)


def s_d3(e: Ev):
    k = "dm_d3_extra_exclusions"
    rows = [[L + (REC if L == "455" else "")]
            + [e.get(k, c, w=_p(**{"L, days": L})) for c in ("Extra exclusions", "Share truly diabetic at T",
                                                             "Labelled if kept", "Positives if kept")]
            for L in ("455", "425")]
    p = "dm_prev_checkup_lookback"
    notes = [f"Option (e), the index check-up only: final cohort {e.get(k, 'Final cohort', w=_p())}, positives "
             f"{e.get(k, 'Positives (final cohort)', w=_p())}, share truly diabetic at T "
             f"{e.get(k, 'Share truly diabetic at T (final cohort)', w=_p())}; recommended: final cohort "
             f"{_horizon(e, 'first event', '395', 'After sampling')}, positives {_horizon(e, 'first event', '395', 'Label 1')}.",
             f"Index dates with the previous attended check-up within 455 days before T: {e.get(p, '455', w=_p())}; "
             f"with no previous check-up: {e.get(p, 'No previous check-up', w=_p())}."]
    return (["Lookback L, days", "Index dates excluded beyond L = 365", "Share of those truly diabetic at T",
             "Labelled if kept", "Positives if kept"], rows, notes)


def s_d4(e: Ev):
    k = "lists_codes_texts_drugs"
    routes = ("Code", "Text only", "Two core-class dispensings only", "Multi-use classes only")

    def dm(lists):
        return [e.get(k, c, w=_p(Lists=lists)) for c in ("Excluded index dates", "Label 1")]

    def htn(d4c):
        return [e.get(k, c, w=_p(D4c=d4c)) for c in routes]
    rows = [["2.1 lists, D4a yes, D4b no, D4c no" + REC] + dm("2.1 lists") + htn("D4c no"),
            ["draft lists (E11 and I10 only)"] + dm("draft lists (E11 and I10 only)") + [NOT_MEASURED] * 4,
            ["2.1 lists, D4c yes", "as above", "as above"] + htn("D4c yes")]
    h, b = e.table(k, ["Prefix", "pooled"])
    present = {r[0]: r[h.index("pooled")] for r in b}
    counts = {p_: present.get(p_, "0") for p_ in ("E14", "I15")}
    note = f"Diagnosis rows with prefix E14: {counts['E14']}; I15: {counts['I15']}"
    note += (" (none in the synthetic data, so D4a and D4b change no figure here)." if set(counts.values()) == {"0"}
             else ".")
    return (["Lists", "Diabetes: excluded index dates", "Diabetes: label 1",
             "Hypertension at risk by code, index dates (members)", "text only", "two core-class dispensings only",
             "multi-use classes only"], rows, [note])


def s_d5(e: Ev):
    k = "dm_rule3_inferred"
    rows = [["inferred codes may start rule 3" + REC, e.get(k, "Positives, D5 yes", w=_p()),
             e.get("dm_truth_groups", "Incident PPV", w=_p(**{"Rule set": "RECOMMENDED"}))],
            ["only doctor-entered codes", e.get(k, "Positives, D5 entered only", w=_p()),
             e.get(k, "Incident PPV, D5 entered only", w=_p())]]
    parts = []
    for code in ("entered", "inferred"):
        g = {c: e.get(k, c, w=_p(Code=code)) for c in ("Rule-3 positives", "A", "B", "C", "D")}
        parts.append(f"{code} code {g['Rule-3 positives']} (A {g['A']}, B {g['B']}, C {g['C']}, D {g['D']})")
    return (["Option", "Final-cohort positives", "Incident PPV"], rows,
            ["Rule-3 positives by truth group: " + "; ".join(parts) + "."])


def s_d6(e: Ev):
    k = "dm_gap_options"
    rows = [["D6 list" + REC, e.get(k, "with the D6 list", w=_p())],
            ["as drafted (any A10 pair, at least one line not metformin)",
             e.get(k, "Final-cohort positives, drafted rule 4", w=_p())]]
    m = "dm_metformin_only"
    notes = [f"Positives resting on rule 4 alone (lost if rule 4 is dropped): "
             f"{e.get(k, 'Resting on rule 4 alone', w=_p())}.",
             f"Index dates excluded only by metformin: {e.get(m, 'Index dates', w=_p(Group='all'))}, of which the "
             f"truth has PCOS metformin only at T: {e.get(m, 'Truth at T: PCOS metformin only', w=_p(Group='all'))}."]
    return (["Rule 4 drug list", "Final-cohort positives"], rows, notes)


def s_d8(e: Ev):
    k = "htn_manual"
    cols = ("Index dates", "Label 1", "Label rate", "PPV (i)", "Sensitivity (i)")
    rows = [[lab + (REC if lab.startswith("manual left out") else "")]
            + [e.get(k, c, w=_p(**{"Home readings": lab})) for c in cols]
            for lab in ("manual left out (D8)", "manual included")]
    notes = [f"Share of home readings that are manual: {e.get(k, 'Share of home readings that are manual', w=_p())}; "
             f"final-cohort positives, manual left out {e.get(k, 'Final-cohort positives, manual left out', w=_p())}, "
             f"included {e.get(k, 'manual included', w=_p())}."]
    return (["Home readings (members with any manual reading)", *cols], rows, notes)


def s_d9(e: Ev):
    k = "htn_index_timing"
    h, b = e.table(k, ["At risk: 1", "4 or more"])
    r = [x for x in b if x[0] == "pooled"]
    if len(r) != 1:
        raise RuntimeError("summary: htn_index_timing has no single pooled row")
    r = r[0]
    i = h.index("At risk: 1")
    rows = [["member-half-years of included members", *r[1:i]], ["the same, at-risk index dates", *r[i:]]]
    notes = [f"Check-up days with a same-day kiosk reading: "
             f"{e.get(k, 'with a same-day kiosk reading', w=_p())}. The one-per-year and every-visit options are "
             f"not measured separately."]
    return (["Candidate kiosk readings per member per Indian half-year", "1", "2", "3", "4 or more"], rows, notes)


def s_d11(e: Ev):
    rows = []
    for dating, H in (("first event", "395"), ("confirmation", "395"), ("confirmation", "455"),
                      ("confirmation", "485")):
        rows.append([dating + (REC if (dating, H) == ("first event", "395") else ""), H]
                    + [_horizon(e, dating, H, c) for c in ("After sampling", "Label 1", "Incident PPV",
                                                           "Incident sensitivity",
                                                           "'Unknown: confirmation cut off' drops")])
    k = "dm_member_onset_check"
    t = "htn_index_timing"
    notes = [f"Leakage test 1 (labelled index dates with member onset at or before T), final cohort: DRAFT "
             f"{e.get(k, 'DRAFT, final cohort', w=_p())}, RECOMMENDED {e.get(k, 'RECOMMENDED (must be 0)', w=_p())}.",
             f"Hypertension final-cohort positives dated at completion{REC}: "
             f"{e.get(t, 'Final-cohort positives, as written', w=_p())}; if readings at or before T may help: "
             f"{e.get(t, 'if readings at or before T may help', w=_p())}."]
    return (["Diabetes dating", "H, days", "Index dates", "Label 1", "Incident PPV", "Incident sensitivity",
             "Cut-off drops"], rows, notes)


def s_d12(e: Ev):
    k, q = "dm_gap_options", "dm_rule3_inferred"
    cut = "'Unknown: confirmation cut off' drops"
    as_written = {"Rule 3": "as written: lab result or dispensing within 90 days before or after the consult"}
    after = {"Rule 3": "lab result or dispensing at or up to 90 days after the consult"}
    rows = [["every gap 90 days" + REC, e.get(k, "Total", w=_p(Option="rule 1 at 90 days (recommended)")),
             e.get(q, "Incident PPV", w=_p(**as_written)), e.get(q, "Incident sensitivity", w=_p(**as_written)),
             e.get(k, cut, w=_p(Option="rule 1 at 90 days (recommended)"))]]
    for opt in ("rule 1 at 180 days (L = 455)", "rule 1 at 455 days (L = 455)", "rule 1 no limit (L = 455)",
                "rule 4 at 30 to 180 days"):
        rows.append([opt, e.get(k, "Total", w=_p(Option=opt)), NOT_MEASURED, NOT_MEASURED,
                     e.get(k, cut, w=_p(Option=opt))])
    rows.append(["rule 3 confirmed at or up to 90 days after the consult", e.get(q, "Label 1", w=_p(**after)),
                 e.get(q, "Incident PPV", w=_p(**after)), e.get(q, "Incident sensitivity", w=_p(**after)),
                 NOT_MEASURED])
    return (["Option", "Final-cohort positives", "Incident PPV", "Incident sensitivity", "Cut-off drops"], rows, [])


def s_d13(e: Ev):
    k = "dm_joining_options"
    cols = ("Index dates", "Label 1", "True onsets caught (A, label 1)", "Prevalent positives left (B)",
            "Incident PPV", "Incident sensitivity")
    h, b = e.table(k, ["Option", "Prevalent positives left (B)"])
    opts = [r[h.index("Option")] for r in b if r[0] == "pooled"]
    rows = [[o + (REC if o.startswith("(a)") else "")] + [e.get(k, c, w=_p(Option=o)) for c in cols] for o in opts]
    return (["Option", *cols], rows, [])


def s_d14(e: Ev):
    k = "dm_other_dm_texts"
    rows = [["(a) a mention in the 365 days before T" + REC, e.get(k, "Excluded by D14 (a)", w=_p())],
            ["(b) any mention at any time", e.get(k, "Excluded by D14 (b)", w=_p())]]
    texts = "; ".join(f"{c.lower()} {e.get(k, c, w=_p())}" for c in ("Type 1 text", "Gestational text",
                                                                     "Steroid-induced text", "Pregnancy text"))
    return (["Option", "Index dates excluded"], rows, [f"Diagnosis rows by text group: {texts}."])


def s_d15(e: Ev):
    k = "htn_sessions"
    cols = ("Windows with 8 readings but under 8 sessions", "Labels that differ (labelled under both, before sampling)",
            "Change in final-cohort positives, readings minus sessions")
    return (["Pooled", *cols], [["8 sessions" + REC + " against 8 readings"] + [e.get(k, c, w=_p()) for c in cols]], [])


def s_d16(e: Ev):
    k = "htn_construct_options"
    cols = ("Final cohort", "Label 1", "Label rate", "PPV (i)", "Sensitivity (i)")
    h, b = e.table(k, ["Option", "AUROC of index systolic"])
    opts = [r[h.index("Option")] for r in b if r[0] == "pooled"]
    opts = [o for o in opts if "recommended" in o] + [o for o in opts if "recommended" not in o]
    rows = [[o] + [e.get(k, c, w=_p(Option=o)) for c in cols]
            + [e.get("events_member_count", "Members needed for 500 members with an event", w={"D16 option": o, "D20": "a"})]
            for o in opts]
    return (["Option", *cols, "Members needed for 500 members with an event"], rows,
            ["PPV (i) and sensitivity (i) are against true loss of control."])


def s_d17(e: Ev):
    k = "dm_truth_groups"
    cols = ("Label 1", "A", "B1", "B2", "B3", "C near", "C later", "D", "Incident PPV", "Case PPV")
    rows = [[name] + [e.get(k, c, w=_p(**{"Rule set": rs})) for c in cols]
            for rs, name in (("RECOMMENDED", "recommended rules"), ("DRAFT", "first draft rules"))]
    hq = {"Label": "full label", "Seed": "pooled", "Subgroup": "all"}
    notes = [f"Diabetes C or D positives whose first abnormal result lies within the test noise band: "
             f"{e.get('dm_noise_band', 'Share within the noise band', w=_p())}. Hypertension (variant B): PPV (i) "
             f"{e.get('htn_label_quality', 'PPV (i)', w=hq)}, sensitivity (i) "
             f"{e.get('htn_label_quality', 'Sensitivity (i)', w=hq)}."]
    return (["Diabetes rule set", *cols], rows, notes)


def s_d18(e: Ev):
    k = "dm_rule3_inferred"
    cols = ("Members with an inferred E11", "Truly diabetic at the consult", "Positives, D5 yes",
            "Positives, D5 entered only")
    return (["Pooled", *cols], [["(a) sign off as written" + REC] + [e.get(k, c, w=_p()) for c in cols]],
            ["Option (b) gives the 'D5 entered only' figures."])


def s_d19ac(e: Ev):
    k = "adapter_glucose_rules"
    cols = ("Glucose rows converted by the lab-month rule", "Stated mmol/L, converted", "Dropped as ambiguous_unit",
            "Positives whose onset pair uses a converted value", "D3 exclusions resting only on a converted value")
    above = "; ".join(f"{name} {e.get(k, c, w=_p())}" for name, c in (
        ("above 30", "Raw stated mmol/L glucose above 30"), ("above 40", "above 40"), ("above 50", "above 50")))
    return (["Pooled", *cols], [["lab-month rule as written" + REC] + [e.get(k, c, w=_p()) for c in cols]],
            [f"Raw glucose rows stated in mmol/L: {above}."])


def s_d19b(e: Ev):
    k = "adapter_swapped_bp"
    rows = [["drop" + REC, e.get(k, "Final-cohort positives, as is", w=_p())],
            ["repair by swapping back", e.get(k, "with repair", w=_p())]]
    notes = [f"Readings lost: kiosk {e.get(k, 'Kiosk lost', w=_p())} (repairable {e.get(k, 'Kiosk repairable', w=_p())}), "
             f"home {e.get(k, 'Home lost', w=_p())} (manual entries {e.get(k, 'Home lost that are manual entries', w=_p())}); "
             f"hypertension labels that change with repair: {e.get(k, 'Labels that change (labelled in both)', w=_p())}."]
    return (["Swapped systolic and diastolic", "Hypertension final-cohort positives"], rows, notes)


def s_d20(e: Ev):
    k = "censoring"
    rows = []
    for task in ("diabetes", "hypertension"):
        for opt in "abc":
            rows.append([task, opt + (REC if opt == "a" else ""),
                         e.get(k, f"({opt})", w=_p(Task=task, Period="all"))]
                        + [e.get(k, c, w=_p(Task=task, D20=opt)) for c in ("Index dates dropped", "Events lost",
                                                                           "Last kept index date")])
    need = "; ".join(f"({o}) {e.get('events_member_count', 'Members needed for 500 events', w={'D2 H, days': '395', 'D20': o})}"
                     for o in "abc")
    return (["Task", "D20", "Label rate [positives of index dates]", "Index dates dropped", "Events lost",
             "Last kept index date"], rows, [f"Diabetes members needed for 500 events at H = 395: {need}."])


# (decisions, short title, summary function). Every decision of section 11.1 that names evidence keys
# must appear here exactly once (checked against the design's table when the block is written).
SUMMARY = [
    (("D1",), "diabetes index dates and index time", s_d1),
    (("D2",), "diabetes window H", s_d2),
    (("D3",), "lookback of the diabetic-range exclusion", s_d3),
    (("D4", "D4a", "D4b", "D4c"), "code, text and drug lists", s_d4),
    (("D5",), "inferred codes starting rule 3", s_d5),
    (("D6",), "drugs that may start rule 4", s_d6),
    (("D8",), "manual home BP entries", s_d8),
    (("D9",), "hypertension index dates", s_d9),
    (("D11",), "onset dating", s_d11),
    (("D12",), "maximum gap of a confirming pair", s_d12),
    (("D13",), "members diabetic at joining", s_d13),
    (("D14",), "gestational or steroid-induced diabetes", s_d14),
    (("D15",), "home route: sessions or readings", s_d15),
    (("D16",), "hypertension construct", s_d16),
    (("D17",), "judging labels against the truth", s_d17),
    (("D18",), "the adapter's ICD inference rules", s_d18),
    (("D19a", "D19c"), "glucose unit rules", s_d19ac),
    (("D19b",), "swapped systolic and diastolic", s_d19b),
    (("D20",), "windows past the extract and leavers", s_d20),
]


def decision_keys(design_text: str) -> dict:
    """{decision: [evidence keys]} from the table of section 11.1 of the design."""
    i, j = design_text.find("### 11.1"), design_text.find("### 11.2")
    if i < 0 or j < i:
        raise RuntimeError("the design lacks sections 11.1 and 11.2")
    out = {}
    for line in design_text[i:j].splitlines():
        m = re.match(r"\| (D\d+[a-z]?) \|", line)
        if m:
            cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
            out[m.group(1)] = re.findall(r"`([a-z0-9_]+)`", cells[4])
    return out


def build_summary(design_text: str, main_seed: int, n_runs: int) -> str:
    keys_of = decision_keys(design_text)
    known = {k for k, _, _ in KEYS}
    unknown = sorted({k for ks in keys_of.values() for k in ks} - known)
    if unknown:
        raise RuntimeError(f"section 11.1 names keys the script does not print: {unknown}")
    with_keys = [d for d, ks in keys_of.items() if ks]
    covered = [d for ds, _, _ in SUMMARY for d in ds]
    if sorted(covered) != sorted(with_keys):
        raise RuntimeError(f"summary sections {covered} do not match the decisions with evidence keys {with_keys}")
    e = Ev(TABLE_LOG)
    n_mem = N_MEMBERS * n_runs
    head = (f"Generated by `scripts/label_options_evidence.py`, an evidence prototype (not the step 4b code); do not "
            f"edit by hand. This is a summary: for each decision of 11.1 that names evidence, the pooled figures "
            f"(counts added over the {n_runs} synthetic runs, {n_mem:,d} members; seed {main_seed} and seeds "
            f"{', '.join(str(s) for s in REVIEWER_SEEDS)} and {FRESH_SEED}) for the recommended option and the "
            f"others, copied cell for cell from the full tables. The full evidence, every key with per-seed "
            f"rows and definitions, is in `{STUDY_REL}`, regenerated with this block. Proportions are share "
            f"(Wilson 95% interval); a sensitivity ends with its denominator ('of N'). '{NOT_MEASURED}' marks a "
            f"figure the evidence does not compute for that option.")
    parts = [head]
    for ds, title, fn in SUMMARY:
        header, rows, notes = fn(e)
        if len(rows) > 6:
            raise RuntimeError(f"summary table for {ds} has {len(rows)} rows (at most 6)")
        keys = list(dict.fromkeys(k for d in ds for k in keys_of[d]))
        pointer = ("Full tables: " + ", ".join(f"`{k}`" for k in keys) + f" in `{STUDY_REL}`.")
        parts.append(f"#### {', '.join(ds)}: {title}\n\n" + md_table(header, rows) + "\n\n"
                     + " ".join(notes + [pointer]))
    text = "\n\n".join(parts)
    check_dashes(text)
    return text


def write_block(design: Path, study: Path, block: str, main_seed: int, n_runs: int) -> None:
    text = design.read_text(encoding="utf-8")
    i, j = text.find(BEGIN), text.find(END)
    if i < 0 or j < i:
        raise RuntimeError(f"{design} lacks the {BEGIN} and {END} markers")
    summary = build_summary(text, main_seed, n_runs)
    design.write_text(text[:i + len(BEGIN)] + "\n" + summary + "\n" + text[j:], encoding="utf-8", newline="\n")
    study.parent.mkdir(parents=True, exist_ok=True)
    study.write_text("# Label options evidence (step 4a)\n\nThe full evidence behind the summary in section 11.3 of "
                     "`docs/design/phase4_labels.md`, regenerated with it.\n\n" + block + "\n",
                     encoding="utf-8", newline="\n")


def main(argv=None) -> list:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True, help="raw export folder (with _truth/)")
    parser.add_argument("--canonical", type=Path, required=True, help="the adapter's output for that export")
    parser.add_argument("--seed", type=int, default=MAIN_SEED, help="the seed the --raw export was made with")
    parser.add_argument("--extra-seeds", type=int, nargs="*", default=[*REVIEWER_SEEDS, FRESH_SEED])
    parser.add_argument("--work", type=Path, help="where extra runs and caches live (default: the folder holding --raw)")
    parser.add_argument("--design", type=Path, default=ROOT / "docs" / "design" / "phase4_labels.md")
    parser.add_argument("--study", type=Path, default=ROOT / "docs" / "study" / "label_options_4a.md")
    args = parser.parse_args(argv)
    t0 = time.time()
    work = args.work or args.raw.resolve().parent
    paths = [RunPaths(args.seed, args.raw, args.canonical, work)]
    paths += [RunPaths(s, work / f"seed{s}" / "raw", work / f"seed{s}" / "canonical", work) for s in args.extra_seeds]
    for p in paths:
        ensure_run(p)
    R = [analyse(p) for p in paths]
    block = build_block(R, args.seed)
    write_block(args.design, args.study, block, args.seed, len(R))
    print(f"wrote the evidence summary to {args.design} and the full evidence to {args.study}")
    print(f"runtime {time.time() - t0:.0f}s")
    return R


if __name__ == "__main__":
    main()
