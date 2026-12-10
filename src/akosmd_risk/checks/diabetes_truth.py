"""How good are the diabetes labels against the hidden truth? (design 7.2 and 7.4)

The truth's onset is the first month a hidden 3-month average crosses 6.5% (or fasting glucose 126),
so it is a different thing from the label, which follows clinical criteria on measured results.
These measures look inside the labels; there is no pass mark on synthetic data (D17).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)
IST = "Asia/Kolkata"
C_NEAR_DAYS = 90       # group C "near": true onset at most 90 days after the window (the 3-month average lags)
AGE_BANDS = [(21, 30, "21 to 29"), (30, 40, "30 to 39"), (40, 50, "40 to 49"), (50, 200, "50 and over")]


def load_truth(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """The hidden truth files, keyed by the canonical member_id (the export's mem_ref)."""
    t = Path(raw_dir) / "_truth"
    times = ["dm_onset_at", "dm_dx_at", "dm_treat_at", "htn_treat_at"]
    members = pd.read_csv(t / "members.csv", dtype={"mem_ref": str})
    for c in times:
        members[c] = pd.to_datetime(members[c], utc=True, format="ISO8601")
    members = members.assign(member_id=members["mem_ref"])[["member_id", "sex", *times, "dm_known_at_join", "pcos_metformin"]]
    lapses = pd.read_csv(t / "lapses.csv", dtype={"mem_ref": str}).rename(columns={"mem_ref": "member_id"})
    for c in ("lapse_start", "lapse_end"):
        lapses[c] = pd.to_datetime(lapses[c], utc=True, format="ISO8601")
    monthly = pd.read_parquet(t / "monthly.parquet").rename(columns={"mem_ref": "member_id"})
    return {"members": members, "lapses": lapses[["member_id", "lapse_start", "lapse_end"]], "monthly": monthly}


def treatment_at(truth: dict, member_id: pd.Series, at: pd.Series) -> pd.DataFrame:
    """Design 7.4: true diabetes and BP treatment at each time, and whether the member was taking it.
    PCOS metformin is not diabetes treatment, except that a PCOS member later diagnosed with diabetes
    keeps her metformin, so she counts as treated from her diagnosis. Statins count as neither."""
    m = truth["members"].set_index("member_id")
    get = lambda c: pd.Series(m[c].reindex(member_id.to_numpy()).array, index=member_id.index)   # noqa: E731
    dm_treat, dm_dx = get("dm_treat_at"), get("dm_dx_at")
    pcos = get("pcos_metformin").fillna(False).astype(bool)
    dm = (dm_treat <= at) | (pcos & (dm_dx <= at))
    bp = get("htn_treat_at") <= at
    q = pd.DataFrame({"member_id": member_id, "at": at}).reset_index()
    j = q.merge(truth["lapses"], on="member_id")
    in_lapse = j.loc[(j["lapse_start"] <= j["at"]) & (j["at"] < j["lapse_end"]), "index"].unique()
    lapsed = pd.Series(member_id.index.isin(in_lapse), index=member_id.index)
    return pd.DataFrame({"dm_treated": dm, "bp_treated": bp, "taking": (dm | bp) & ~lapsed}, index=member_id.index)


def truth_groups(X: pd.DataFrame, truth: dict, window_days: int) -> pd.Series:
    """Design 7.2: A (true onset in the window), B (diabetic at the index; B1, B2 and B3 are split by
    evidence_at_index), C near / C later (true onset after the window), D (never diabetic)."""
    m = truth["members"].set_index("member_id")
    onset = pd.Series(m["dm_onset_at"].reindex(X["member_id"].to_numpy()).array, index=X.index)
    T, end = X["index_time"], X["index_time"] + window_days * DAY
    g = pd.Series("D", index=X.index)
    g[onset > end + C_NEAR_DAYS * DAY] = "C later"
    g[(onset > end) & (onset <= end + C_NEAR_DAYS * DAY)] = "C near"
    g[(onset > T) & (onset <= end)] = "A"
    g[onset <= T] = "B"
    return g


def evidence_at_index(X: pd.DataFrame, labs: pd.DataFrame, dx: pd.DataFrame, rx_excluding: pd.DataFrame) -> pd.DataFrame:
    """For B1: diabetes evidence in rows available at T that the exclusions did not act on (a
    diabetic-range result outside the lookback, a diabetes mention, an A10 row or strips), with how
    many days before T the latest such row happened. `labs` are lab versions with `diabetic` and
    `next_available`; `dx` has `dm_any`; `rx_excluding` are the 3.2 item 2 rows."""
    q = X[["member_id", "index_time"]].reset_index()
    found = []
    sources = (("diabetic-range result", labs[labs["diabetic"]], True), ("diabetes code or text", dx[dx["dm_any"]], False),
               ("glucose-lowering drug or supply", rx_excluding, False))
    for name, rows, versioned in sources:
        j = q.merge(rows[["member_id", "event_time", "available_time"] + (["next_available"] if versioned else [])], on="member_id")
        ok = j["available_time"] <= j["index_time"]
        if versioned:
            ok &= ~(j["next_available"] <= j["index_time"])
        j = j[ok]
        last = j.groupby("index")["event_time"].max()
        found.append(pd.DataFrame({"index": last.index, "evidence": name,
                                   "days_before": ((X.loc[last.index, "index_time"].to_numpy() - last.to_numpy()) / DAY)}))
    ev = pd.concat(found).sort_values(["index", "days_before"]).drop_duplicates("index").set_index("index")
    return ev.reindex(X.index)


def noise_band(X: pd.DataFrame, labs: pd.DataFrame, truth: dict, ph: pd.DataFrame, care_cv: dict, s: dict) -> pd.DataFrame:
    """For each positive: the first diabetic-range result (final version) of the pair behind its onset,
    its true value that month, and whether that true value lies within the test noise band (at least
    the threshold times 1 minus 2 CV). A C or D positive outside the band is a bug until explained."""
    d = s["diabetes"]
    p = X[["member_id"]].reset_index().merge(ph[["member_id", "onset_time", "confirmed_time", "rule"]], on="member_id")
    j = p.merge(labs.loc[labs["final"] & labs["diabetic"], ["member_id", "loinc", "value", "event_time"]], on="member_id")
    # Only a lab result that is one of the two events of the pair (rules 1 to 3; rule 4 has none).
    j = j[j["rule"].isin([1, 2, 3]) & ((j["event_time"] == j["onset_time"]) | (j["event_time"] == j["confirmed_time"]))]
    j = j.sort_values(["index", "event_time", "loinc"]).drop_duplicates("index")
    month = j["event_time"].dt.tz_convert(IST).dt.tz_localize(None).dt.to_period("M").dt.to_timestamp().dt.tz_localize(IST).dt.tz_convert("UTC")
    mon = truth["monthly"][["member_id", "month", "true_glycaemia", "true_fpg"]]
    j = j.assign(month=month.astype(mon["month"].dtype)).merge(mon, on=["member_id", "month"], how="left")
    hba = j["loinc"] == d["hba1c_loinc"]
    j["true_value"] = np.where(hba, j["true_glycaemia"], j["true_fpg"])
    threshold = np.where(hba, d["hba1c_diabetic_pct"], d["fpg_diabetic_mg_dl"])
    cv = np.where(hba, care_cv["hba1c_cv"], care_cv["fpg_cv"])
    j["band_floor"] = threshold * (1 - 2 * cv)
    j["within_band"] = j["true_value"] >= j["band_floor"]
    return j.set_index("index")[["loinc", "value", "event_time", "true_value", "band_floor", "within_band"]].reindex(X.index)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The Wilson 95% interval of a share k / n, clipped to [0, 1]."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def share(k: int, n: int) -> str:
    if n == 0:
        return "no cases"
    lo, hi = wilson(k, n)
    return f"{k / n:.3f} ({lo:.3f} to {hi:.3f}; {k:,d} of {n:,d})"


def age_band(age: pd.Series) -> pd.Series:
    out = pd.Series("", index=age.index)
    for lo, hi, name in AGE_BANDS:
        out[(age >= lo) & (age < hi)] = name
    return out


def measures(K: pd.DataFrame) -> list:
    """Incident and case PPV, sensitivity and NPV for kept index dates K with columns label and group."""
    pos, neg = K[K["label"] == 1], K[K["label"] == 0]
    incident, case = K["group"] == "A", K["group"].isin(["A", "B"])
    return [
        ("Incident PPV (A over label 1)", share(int((pos["group"] == "A").sum()), len(pos))),
        ("Incident PPV allowing the onset lag ((A + C near) over label 1)", share(int(pos["group"].isin(["A", "C near"]).sum()), len(pos))),
        ("Case PPV ((A + B) over label 1)", share(int(pos["group"].isin(["A", "B"]).sum()), len(pos))),
        ("Incident sensitivity (label 1 among true onsets in the window)", share(int((K.loc[incident, "label"] == 1).sum()), int(incident.sum()))),
        ("Case sensitivity (label 1 among truly diabetic by the window's end)", share(int((K.loc[case, "label"] == 1).sum()), int(case.sum()))),
        ("Incident NPV (label 0 without a true onset in the window)", share(int((neg["group"] != "A").sum()), len(neg))),
        ("Case NPV (label 0 not truly diabetic by the window's end)", share(int((~neg["group"].isin(["A", "B"])).sum()), len(neg))),
    ]
