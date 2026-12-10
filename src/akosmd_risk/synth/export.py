"""Step 2e: write the clean care tables as AkosMD-shaped raw files, with mess
(design section 7b).

Each builder below turns one clean table into one raw file. Every raw row
carries four hidden columns while it is built, which become the answer key:
where it came from (`_src_table`, `_src_row`), what mess was applied (`_mess`)
and what Phase 3's adapter should do with it (`_expect`: keep, fix:..., drop:...,
or superseded). The hidden columns never reach the raw files.

Random numbers come from `hashrand.RowRandom`, keyed by member and row, so a
row's mess never depends on other members (design 7b).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from akosmd_risk.drugs import drug_dictionary
from akosmd_risk.synth.body import Body, dbp_from_sbp, fpg_from_glycaemia
from akosmd_risk.synth.care import Care, treated_sbp
from akosmd_risk.synth.config import window
from akosmd_risk.synth.hashrand import RowRandom
from akosmd_risk.schema import LAB_TESTS, LOINC

IST = "Asia/Kolkata"
TEST_MEMBER_BASE = 10**9          # member keys for test accounts, far above any real member number
HIDDEN = ["_m", "_r", "_src_table", "_src_row", "_mess", "_expect"]
PRIORITY = {"keep": 0, "fix": 1, "superseded": 2, "drop": 3}     # a row's strongest expectation wins

CITY_VARIANTS = {
    "Bengaluru": ["Bangalore", "BANGALORE", "Bengaluru "],
    "Delhi NCR": ["Gurugram", "Gurgaon", "Noida", "New Delhi", "Delhi"],
    "Mumbai": ["Bombay", "MUMBAI"],
    "Pune": ["PUNE", "Poona"],
    "Hyderabad": ["HYDERABAD", "Secunderabad"],
    "Chennai": ["Madras", "CHENNAI"],
}
# Each partner lab's usual name for a test is the one at its position (wrapping round).
LAB_NAMES = {
    "hba1c": ["HbA1c", "GLYCOSYLATED HB", "Glycated Haemoglobin (HbA1c)", "HBA1C"],
    "fpg": ["Fasting Blood Sugar", "FBS", "Glucose - Fasting", "Plasma Glucose Fasting"],
    "creatinine": ["Serum Creatinine", "CREATININE", "Creatinine, Serum"],
    "total_chol": ["Total Cholesterol", "CHOLESTEROL, TOTAL", "Cholesterol - Total"],
}
REF_RANGE = {   # (test, unit printed) -> (text, low, high); None means no limit on that side
    ("hba1c", "%"): ("4.0-5.6", 4.0, 5.6),
    ("hba1c", "mmol/mol"): ("20-38", 20.0, 38.0),
    ("fpg", "mg/dL"): ("70-100", 70.0, 100.0),
    ("fpg", "mmol/L"): ("3.9-5.6", 3.9, 5.6),
    ("creatinine", "mg/dL"): ("0.6-1.2", 0.6, 1.2),
    ("total_chol", "mg/dL"): ("<200", None, 200.0),
}
GENDER_NOT_RECORDED = ["", "Other", "Not specified", "Prefer not to say"]   # the adapter reads all as sex not recorded
REJECTED_TEXT = ["Hemolysed", "QNS", "Clotted"]
MMOL_PER_MG_GLUCOSE = 1 / 18.016
GLUCOSE_MMOL_L_CEILING = 40      # the Phase 3 adapter setting glucose_mmol_l_ceiling (a test keeps them equal)
HBA1C_MMOL_MOL_FLOOR = 20        # the Phase 3 adapter setting hba1c_mmol_mol_floor (a test keeps them equal)
PRODUCT_FORMS = ["{b} Tablet", "{B} MG TABLET", "{n} {s}mg Tablet 10's", "{B} TAB", "{n} {s} Strip Of 15 Tablets"]
SUPPLY_FORMS = ["{b}", "{B}", "{n} (Box of {s})"]


@dataclass
class Export:
    files: dict            # raw file name -> DataFrame of strings, as written
    key: pd.DataFrame      # the answer key: one row per raw row (hidden truth)
    truth: dict            # hidden truth tables (never a model input)


# ---------------------------------------------------------------- small helpers

def _fmt(ts: pd.Series, pattern: str) -> np.ndarray:
    """Indian-time text for UTC timestamps; blank where missing."""
    out = ts.dt.tz_convert(IST).dt.strftime(pattern)
    return out.fillna("").to_numpy(dtype=object)


def _row_numbers(df: pd.DataFrame) -> np.ndarray:
    """Row number within each member, in the clean table's order (stable for that member)."""
    return df.groupby("member_idx", sort=False).cumcount().to_numpy()


def _add_mess(mess: np.ndarray, mask, kind: str) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    joined = np.where(mess == "", kind, mess.astype(object) + ";" + kind)
    return np.where(mask, joined, mess).astype(object)


def ifcc_below_floor(text: np.ndarray, ifcc: np.ndarray) -> np.ndarray:
    """True for HbA1c results printed in mmol/mol below HBA1C_MMOL_MOL_FLOOR (the adapter drops them as
    ambiguous: such a number could be a percent value in the wrong column)."""
    printed = np.array([float(t) if i else np.nan for t, i in zip(text.tolist(), np.asarray(ifcc).tolist())])
    return np.asarray(ifcc, dtype=bool) & (printed < HBA1C_MMOL_MOL_FLOOR)


def _set_expect(expect: np.ndarray, mask, value: str) -> np.ndarray:
    """Set what the adapter should do, unless the row already needs something stronger."""
    mask = np.asarray(mask, dtype=bool)
    new = PRIORITY[value.split(":")[0]]
    current = np.array([PRIORITY[e.split(":")[0]] for e in expect.tolist()]) if len(expect) else np.array([], int)
    return np.where(mask & (current < new), value, expect).astype(object)


def _blank(n: int) -> np.ndarray:
    return np.full(n, "", dtype=object)


def _num(values, decimals: int) -> np.ndarray:
    """Numbers as a lab or device prints them."""
    v = np.round(np.asarray(values, dtype=float), decimals)
    if decimals == 0:
        return np.array([str(int(x)) for x in v.tolist()], dtype=object)
    return np.array([f"{x:.{decimals}f}" for x in v.tolist()], dtype=object)


def _unique(ids: np.ndarray, what: str) -> None:
    if len(set(ids.tolist())) != len(ids):
        raise RuntimeError(f"{what} IDs collided; lengthen them")


def _finish(name: str, df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shuffle rows (real exports are not sorted), then split off the answer key."""
    order = RowRandom(seed, f"{name}/order", df["_m"], df["_r"]).bits("shuffle")
    df = df.iloc[np.argsort(order, kind="stable")].reset_index(drop=True)
    df = _first_copy_is_kept(df)
    key = pd.DataFrame({
        "file": name, "line": np.arange(1, len(df) + 1),
        "src_table": df["_src_table"].to_numpy(), "src_row": df["_src_row"].to_numpy(dtype=np.int64),
        "mess": df["_mess"].to_numpy(), "expect": df["_expect"].to_numpy(),
    })
    raw = df.drop(columns=HIDDEN).astype(str)
    return raw, key


def _first_copy_is_kept(df: pd.DataFrame) -> pd.DataFrame:
    """Of a row and its duplicate (identical copies), mark the first line in the file
    as the one to keep and the later line as the duplicate, so an adapter that keeps
    the first copy agrees with the key line by line.

    A duplicate's row key is its original's plus one (4r and 4r + 1 for labs, 2r and
    2r + 1 for home BP), so the pair shares (member, row key // 2); an amendment
    (4r + 2) falls in a different pair. Done with a merge, not a loop: fast on
    millions of rows."""
    dup = df["_expect"].to_numpy() == "drop:duplicate"
    if not dup.any():
        return df
    pairs = pd.DataFrame({"m": df["_m"].to_numpy(), "pair": df["_r"].to_numpy() // 2, "pos": np.arange(len(df))})
    both = pairs[dup].merge(pairs[~dup], on=["m", "pair"], suffixes=("_dup", "_orig"))
    if len(both) != dup.sum():
        raise RuntimeError("every duplicate must pair with exactly one original")
    swap = both[both["pos_dup"] < both["pos_orig"]]
    a, b = swap["pos_dup"].to_numpy(), swap["pos_orig"].to_numpy()
    df = df.copy()
    for col in ("_mess", "_expect"):
        values = df[col].to_numpy(dtype=object).copy()
        values[a], values[b] = values[b], values[a].copy()
        df[col] = values
    return df


def _frame(columns: dict, m, r, src_table, src_row, mess, expect) -> pd.DataFrame:
    df = pd.DataFrame({k: np.asarray(v, dtype=object) for k, v in columns.items()})
    n = len(df)
    df["_m"] = np.asarray(m, dtype=np.int64)
    df["_r"] = np.asarray(r, dtype=np.int64)
    df["_src_table"] = np.broadcast_to(np.asarray(src_table, dtype=object), n).copy()
    df["_src_row"] = np.asarray(src_row, dtype=np.int64)
    df["_mess"] = mess
    df["_expect"] = expect
    return df


# ---------------------------------------------------------------- members

def mem_refs(seed: int, members: pd.DataFrame) -> pd.Series:
    """Opaque member references (no member number inside), indexed by member_idx."""
    ids = RowRandom(seed, "members", members["member_idx"], 0).hex_id("mem_ref", 12)
    refs = np.array(["AK" + i for i in ids.tolist()], dtype=object)
    _unique(refs, "member reference")
    return pd.Series(refs, index=members["member_idx"].to_numpy())


def _members(cfg, ex, members, refs) -> pd.DataFrame:
    seed, n = cfg["seed"], len(members)
    idx = members["member_idx"].to_numpy()
    R = RowRandom(seed, "members", idx, 0)
    mess, expect = _blank(n), np.full(n, "keep", dtype=object)
    male = (members["sex"] == "M").to_numpy()
    gender = np.where(male, R.choice("gender_m", ["Male", "M"]), R.choice("gender_f", ["Female", "F"]))
    # Sex not recorded (decided 21 Oct 2026): the adapter keeps the member with a null sex.
    not_recorded = R.chance("gender_not_recorded", ex["gender_not_recorded"])
    gender = np.where(not_recorded, R.choice("gender_unrecorded_text", GENDER_NOT_RECORDED), gender)
    mess = _add_mess(mess, not_recorded, "gender_not_recorded")

    def yes_no(col, purpose):
        blank = R.chance(purpose, ex["fam_hx_blank"])
        return np.where(blank, "", np.where(members[col].to_numpy(), "Y", "N")), blank

    dm, dm_blank = yes_no("fam_hx_diabetes", "fam_dm_blank")
    htn, htn_blank = yes_no("fam_hx_hypertension", "fam_htn_blank")
    mess = _add_mess(mess, dm_blank | htn_blank, "fam_hx_blank")
    city = members["city"].to_numpy(dtype=object).copy()
    variant = R.chance("city_variant", ex["city_variant"])
    u = R.uniform("city_pick")
    for i in np.flatnonzero(variant):
        options = CITY_VARIANTS[city[i]]
        city[i] = options[int(u[i] * len(options))]
    mess = _add_mess(mess, variant, "city_variant")
    expect = _set_expect(expect, variant, "fix:city_name")
    real = _frame({
        "mem_ref": refs.loc[idx].to_numpy(), "dob": members["birth_date"].dt.strftime("%d/%m/%Y").to_numpy(),
        "gender": gender, "corporate_client": members["corporate_client"].to_numpy(), "city": city,
        "fam_hx_dm": dm, "fam_hx_htn": htn, "joined": _fmt(members["joined_at"], "%Y-%m-%d"),
        "exit_date": _fmt(members["left_at"], "%d/%m/%Y"),
    }, idx, 0, "members", idx, mess, expect)
    return pd.concat([real, _test_members(cfg, ex, n)], ignore_index=True)


def n_test_accounts(ex: dict, n_members: int) -> int:
    return max(1, int(round(ex["test_account_share"] * n_members)))


def _test_members(cfg, ex, n_members) -> pd.DataFrame:
    k = n_test_accounts(ex, n_members)
    keys = TEST_MEMBER_BASE + np.arange(k)
    R = RowRandom(cfg["seed"], "test_members", keys, 0)
    start, _ = window(cfg)
    dob = (pd.Timestamp("1990-01-01") + pd.to_timedelta(R.integers("dob", 0, 3650), unit="D")).strftime("%d/%m/%Y")
    return _frame({
        "mem_ref": [f"TEST{j + 1:04d}" for j in range(k)], "dob": dob.to_numpy(),
        "gender": R.choice("gender", ["M", "F"]), "corporate_client": R.choice("client",
                                                                            [c["code"] for c in cfg["corporate_clients"]]),
        "city": R.choice("city", list(cfg["cities"])), "fam_hx_dm": _blank(k), "fam_hx_htn": _blank(k),
        "joined": start.tz_convert(IST).strftime("%Y-%m-%d"), "exit_date": _blank(k),
    }, keys, 0, "", -1, np.full(k, "test_account", dtype=object), np.full(k, "drop:test_account", dtype=object))


# ---------------------------------------------------------------- lab reports

def mislabelled_original_expect(printed: float) -> str:
    """What Phase 3 should do with the wrong first version of an amended report inside the
    mislabelled stretch (glucose really in mmol/L but labelled mg/dL), by the number printed:
    below 30 it is read as mmol/L and waits for its lab-month, by which time its correction is
    usable (never visible); 30 to 45 is either unit (ambiguous); above 45 it is kept as mg/dL,
    an earlier version (adapter settings glucose_mg_dl_floor and glucose_ambiguous_upper_mg_dl)."""
    if printed < 30:
        return "drop:superseded_before_visible"
    if printed <= 45:
        return "drop:ambiguous_unit"
    return "superseded:amended"


def _swap_digits(text: str) -> str | None:
    """A transcription error: swap the first pair of neighbouring digits that differ,
    without creating a leading zero. None if no such pair exists."""
    chars = list(text)
    pos = [i for i, c in enumerate(chars) if c.isdigit()]
    for a, b in zip(pos, pos[1:]):
        if chars[a] != chars[b] and not (a == pos[0] and chars[b] == "0"):
            chars[a], chars[b] = chars[b], chars[a]
            return "".join(chars)
    return None


def _lab_value_text(test: np.ndarray, value: np.ndarray, unit: np.ndarray) -> np.ndarray:
    out = np.empty(len(test), dtype=object)
    rules = [(test == "hba1c") & (unit == "%"), 1], [(test == "hba1c") & (unit == "mmol/mol"), 0], \
        [(test == "fpg") & (unit == "mmol/L"), 1], [test == "creatinine", 2]
    done = np.zeros(len(test), dtype=bool)
    for mask, dec in rules:
        mask = mask & ~done
        out[mask] = _num(value[mask], dec)
        done |= mask
    out[~done] = _num(value[~done], 0)              # glucose in mg/dL and cholesterol: whole numbers
    return out


def _labs(cfg, ex, care: Care, refs) -> pd.DataFrame:
    seed, labs = cfg["seed"], care.labs
    n = len(labs)
    m, r = labs["member_idx"].to_numpy(), _row_numbers(labs)
    R = RowRandom(seed, "labs", m, r)
    test = labs["test"].to_numpy(dtype=object)
    partner = labs["lab_partner"].to_numpy(dtype=object)
    partners = list(cfg["care"]["lab_partners"])
    p_idx = np.array([partners.index(p) for p in partner.tolist()])
    mess, expect = _blank(n), np.full(n, "keep", dtype=object)

    # Test names: each lab's usual name, sometimes another variant.
    usual = np.array([LAB_NAMES[t][i % len(LAB_NAMES[t])] for t, i in zip(test.tolist(), p_idx.tolist())], dtype=object)
    other = R.chance("name_variant", ex["lab_name_variant"])
    u = R.uniform("name_pick")
    name = usual.copy()
    for i in np.flatnonzero(other):
        name[i] = LAB_NAMES[test[i]][int(u[i] * len(LAB_NAMES[test[i]]))]
    mess = _add_mess(mess, other & (name != usual), "name_variant")

    # Units.
    value = labs["value"].to_numpy(dtype=float).copy()
    unit = labs["unit"].to_numpy(dtype=object).copy()
    fpg = test == "fpg"
    mis = ex["fpg_mislabelled"]
    day = labs["collected_at"].dt.tz_convert(IST).dt.tz_localize(None)
    in_window = ((day >= pd.Timestamp(str(mis["from"]))) & (day < pd.Timestamp(str(mis["to"])))).to_numpy()
    mislabelled = fpg & (partner == mis["partner"]) & in_window
    stated_mmol = fpg & ~mislabelled & R.chance("fpg_mmol", ex["fpg_in_mmol"])
    ifcc = (test == "hba1c") & R.chance("hba1c_ifcc", ex["hba1c_ifcc"])
    value[mislabelled | stated_mmol] *= MMOL_PER_MG_GLUCOSE
    unit[stated_mmol] = "mmol/L"
    value[ifcc] = 10.929 * (value[ifcc] - 2.15)
    unit[ifcc] = "mmol/mol"
    true_unit = np.where(mislabelled, "mmol/L", unit)       # the unit the number is really in (sets the rounding)
    text = _lab_value_text(test, value, true_unit)
    mess = _add_mess(mess, stated_mmol, "fpg_mmol")
    mess = _add_mess(mess, mislabelled, "fpg_mmol_mislabelled")
    mess = _add_mess(mess, ifcc, "hba1c_ifcc")
    expect = _set_expect(expect, stated_mmol | mislabelled | ifcc, "fix:convert_unit")
    # A true HbA1c below about 4.0% prints in mmol/mol below the adapter's floor, which Phase 3 drops as
    # ambiguous whatever the cause (found at 170,000 members, 22 Oct 2026: 19 mmol/mol, one row in 4 million).
    ifcc_too_low = ifcc_below_floor(text, ifcc)
    expect = _set_expect(expect, ifcc_too_low, "drop:ambiguous_unit")

    # Reference range from the unit stated on the report.
    ref = np.array([REF_RANGE[(t, un)][0] for t, un in zip(test.tolist(), unit.tolist())], dtype=object)

    def with_flags(txt: np.ndarray, purpose: str) -> tuple[np.ndarray, np.ndarray]:
        out, flagged = txt.copy(), np.zeros(len(txt), dtype=bool)
        show = R.chance(purpose, ex["lab_flag_suffix"])
        for i in range(len(txt)):
            _, lo, hi = REF_RANGE[(test[i], unit[i])]
            x = float(txt[i])
            suffix = " H" if (hi is not None and x > hi) else (" L" if (lo is not None and x < lo) else "")
            if suffix and show[i]:
                out[i], flagged[i] = txt[i] + suffix, True
        return out, flagged

    # Amended reports: a wrong value first, the right one 1 to 10 days later.
    rejected = R.chance("rejected", ex["specimen_rejected"])
    amend = R.chance("amended", ex["lab_amended"]) & ~rejected
    wrong = text.copy()
    for i in np.flatnonzero(amend):
        swapped = _swap_digits(text[i])
        if swapped is None:
            amend[i] = False
        else:
            wrong[i] = swapped
    result, flagged = with_flags(np.where(amend, wrong, text), "flag")
    mess = _add_mess(mess, flagged & ~rejected, "flag_suffix")
    result = np.where(rejected, R.choice("rejected_text", REJECTED_TEXT), result)
    mess = _add_mess(mess, rejected, "specimen_rejected")
    expect = _set_expect(expect, rejected, "drop:specimen_rejected")
    mess = _add_mess(mess, amend, "amended_original")
    expect = _set_expect(expect, amend, "superseded:amended")
    # A swap can make an impossible value (HbA1c 5.1 printed as 1.5). The adapter must drop
    # those (guide 6.5); only plausible wrong values are kept as the earlier version.
    wrong_value = np.array([float(w) if a else np.nan for w, a in zip(wrong.tolist(), amend.tolist())])
    printed_wrong = wrong_value.copy()                    # the number as printed, before any unit conversion
    wrong_value = np.where(ifcc, wrong_value / 10.929 + 2.15, wrong_value)
    wrong_value = np.where(mislabelled | stated_mmol, wrong_value / MMOL_PER_MG_GLUCOSE, wrong_value)
    low = np.array([LAB_TESTS[LOINC[t]].low for t in test.tolist()])
    high = np.array([LAB_TESTS[LOINC[t]].high for t in test.tolist()])
    impossible = amend & ((wrong_value < low) | (wrong_value > high))
    expect = _set_expect(expect, impossible, "drop:implausible_value")
    # A swap can print a high stated mmol/L glucose above the adapter's ceiling (14.2 as 41.2):
    # Phase 3 drops it as ambiguous (step 4a decision D19c).
    expect = _set_expect(expect, amend & stated_mmol & (printed_wrong > GLUCOSE_MMOL_L_CEILING),
                         "drop:ambiguous_unit")
    # Likewise a swap can print an HbA1c in mmol/mol below the adapter's floor (41 as 14): Phase 3
    # drops it as ambiguous (the user's decision of 16 Oct 2026, the mirror of D19c).
    expect = _set_expect(expect, amend & ifcc & (printed_wrong < HBA1C_MMOL_MOL_FLOOR), "drop:ambiguous_unit")
    # A swap can also print a normal glucose as a number below 30 "mg/dL" outside the lab's
    # mislabelled stretch. Phase 3 reads values below 30 as mmol/L only in a lab-month where most
    # glucose values are below 30 (guide 6.3); elsewhere such a value is ambiguous and dropped.
    low_glucose = amend & fpg & ~mislabelled & ~stated_mmol & (wrong_value < 30)
    expect = _set_expect(expect, low_glucose, "drop:ambiguous_unit")
    # Inside the mislabelled stretch, an amended original's fate depends on the number printed
    # (see mislabelled_original_expect): usually below 30, so read as mmol/L, it waits for its
    # lab-month and is never visible before its correction.
    for i in np.flatnonzero(amend & mislabelled):
        expect[i] = (expect[i] if expect[i].startswith("drop:")
                     else mislabelled_original_expect(printed_wrong[i]))
    # Likewise a swapped glucose printed 30 to 45 "mg/dL" elsewhere: kept as mg/dL, but usable only
    # once its lab-month is in (Phase 3 adapter setting glucose_ambiguous_upper_mg_dl), by which time
    # its correction already is.
    mid_glucose = amend & fpg & ~mislabelled & ~stated_mmol & (wrong_value >= 30) & (wrong_value <= 45)
    expect = _set_expect(expect, mid_glucose, "drop:superseded_before_visible")

    report_id = np.array(["LR" + h for h in R.hex_id("report_id", 12).tolist()], dtype=object)
    _unique(report_id, "lab report")
    base = {
        "report_id": report_id, "mem_ref": refs.loc[m].to_numpy(), "lab_partner": partner, "test_name": name,
        "result": result, "unit": unit, "ref_range": ref,
        "collected_at": _fmt(labs["collected_at"], "%d-%m-%Y %H:%M"),
        "reported_at": _fmt(labs["reported_at"], "%d-%m-%Y %H:%M"),
        "report_status": np.full(n, "final", dtype=object),
    }
    rows = np.arange(n)
    # Row keys for hashing: clean row r becomes 4r, its duplicate 4r + 1 and its
    # amendment 4r + 2, so every raw row has its own key (home BP and pharmacy use
    # 2r and 2r + 1 the same way).
    original = _frame(base, m, r * 4, "labs", rows, mess, expect)

    # The amendment rows.
    a = np.flatnonzero(amend)
    lo, hi = ex["amend_delay_days"]
    delay = pd.to_timedelta(R.between("amend_delay", lo, hi)[a], unit="D")
    fixed_text, fixed_flag = with_flags(text, "flag_amended")
    a_mess = np.full(len(a), "amendment", dtype=object)
    for mask, kind in ((other & (name != usual), "name_variant"), (stated_mmol, "fpg_mmol"),
                       (mislabelled, "fpg_mmol_mislabelled"), (ifcc, "hba1c_ifcc"), (fixed_flag, "flag_suffix")):
        a_mess = _add_mess(a_mess, mask[a], kind)
    converted = (stated_mmol | mislabelled | ifcc)[a]
    amended = _frame({**{k: v[a] for k, v in base.items()},
                      "result": fixed_text[a],
                      "reported_at": _fmt(labs["reported_at"].iloc[a] + delay, "%d-%m-%Y %H:%M"),
                      "report_status": np.full(len(a), "amended", dtype=object)},
                     m[a], r[a] * 4 + 2, "labs", a, a_mess,
                     np.where(ifcc_too_low[a], "drop:ambiguous_unit",
                              np.where(converted, "fix:convert_unit", "keep")).astype(object))

    # Duplicates: the same row sent twice.
    d = np.flatnonzero(R.chance("duplicate", ex["lab_duplicate"]))
    dup = original.iloc[d].copy()
    dup["_r"] = r[d] * 4 + 1
    dup["_mess"] = _add_mess(dup["_mess"].to_numpy(dtype=object), np.ones(len(d), bool), "duplicate")
    dup["_expect"] = "drop:duplicate"
    return pd.concat([original, amended, dup], ignore_index=True)


# ---------------------------------------------------------------- kiosk vitals

def kiosk_sites(cfg: dict) -> dict:
    """Kiosk IDs per (employer, city), fixed by the config alone."""
    ex, sites, number = cfg["export"], {}, 1
    lo, hi = ex["kiosks_per_site"]
    clients = [c["code"] for c in cfg["corporate_clients"]]
    for ci, client in enumerate(clients):
        for ti, city in enumerate(cfg["cities"]):
            k = int(RowRandom(cfg["seed"], "kiosk_sites", [ci], [ti]).integers("count", lo, hi + 1)[0])
            sites[(client, city)] = [f"KSK-{number + j:03d}" for j in range(k)]
            number += k
    return sites


def _kiosk(cfg, ex, care: Care, members, refs) -> pd.DataFrame:
    seed, k = cfg["seed"], care.kiosk
    n = len(k)
    m, r = k["member_idx"].to_numpy(), _row_numbers(k)
    R = RowRandom(seed, "kiosk", m, r)
    mem = members.set_index("member_idx")
    sites = kiosk_sites(cfg)
    site_of = {idx: sites[(c, t)] for idx, c, t in zip(mem.index, mem["corporate_client"], mem["city"])}
    usual_pick = RowRandom(seed, "kiosk_usual", mem.index.to_numpy(), 0).uniform("usual")
    usual = {idx: site_of[idx][int(u * len(site_of[idx]))] for idx, u in zip(mem.index, usual_pick)}
    at_usual = R.chance("at_usual", ex["kiosk_usual"])
    u = R.uniform("other_kiosk")
    kiosk_id = np.array([usual[x] if at_usual[i] else site_of[x][int(u[i] * len(site_of[x]))]
                         for i, x in enumerate(m.tolist())], dtype=object)
    mess, expect = _blank(n), np.full(n, "keep", dtype=object)

    sys_ = np.round(k["sbp"].to_numpy(dtype=float)).astype(np.int64)
    dia = np.round(k["dbp"].to_numpy(dtype=float)).astype(np.int64)
    err = R.chance("cuff_error", ex["cuff_error"])
    kind = R.integers("cuff_kind", 0, 3)
    high = R.integers("cuff_high", 281, 321)            # guide 9.3 rejects systolic above 280
    zero, swap, spike = err & (kind == 0), err & (kind == 1), err & (kind == 2)
    sys_, dia = np.where(zero, 0, np.where(swap, dia, np.where(spike, high, sys_))), \
        np.where(zero, 0, np.where(swap, sys_, dia))
    mess = _add_mess(mess, zero, "cuff_zero")
    mess = _add_mess(mess, swap, "cuff_swapped")
    mess = _add_mess(mess, spike, "cuff_spike")
    weight = _num(k["weight_kg"], 1)
    height = _num(k["height_cm"], 0)
    no_h, no_w = R.chance("height_blank", ex["height_blank"]), R.chance("weight_blank", ex["weight_blank"])
    height[no_h], weight[no_w] = "", ""
    mess = _add_mess(mess, no_h, "height_blank")
    mess = _add_mess(mess, no_w, "weight_blank")
    # A cuff error loses the cuff's measures only; weight and height from the scale are kept, unless
    # both are blank and nothing usable is left (decision 14 Oct 2026).
    expect = _set_expect(expect, err & (no_h & no_w), "drop:implausible_bp")
    expect = _set_expect(expect, err & ~(no_h & no_w), "fix:bp_removed")
    iso = "%Y-%m-%dT%H:%M:%S+05:30"
    real = _frame({
        "kiosk_id": kiosk_id, "mem_ref": refs.loc[m].to_numpy(), "sys": sys_.astype(str), "dia": dia.astype(str),
        "pulse": _num(k["pulse"], 0), "weight": weight, "height": height,
        "measured_at": _fmt(k["measured_at"].dt.floor("s"), iso), "synced_at": _fmt(k["synced_at"].dt.floor("s"), iso),
    }, m, r, "kiosk", np.arange(n), mess, expect)
    return pd.concat([real, _test_kiosk(cfg, len(members), sites)], ignore_index=True)


def _test_kiosk(cfg, n_members, sites) -> pd.DataFrame:
    """Three readings for each test account (staff trying the kiosk)."""
    k = n_test_accounts(cfg["export"], n_members)
    keys = np.repeat(TEST_MEMBER_BASE + np.arange(k), 3)
    rows = np.tile(np.arange(3), k)
    R = RowRandom(cfg["seed"], "test_kiosk", keys, rows)
    start, end = window(cfg)
    when = start + pd.to_timedelta(R.uniform("when") * (end - start).total_seconds(), unit="s")
    when = pd.Series(when).dt.floor("s")
    all_kiosks = [x for v in sites.values() for x in v]
    iso = "%Y-%m-%dT%H:%M:%S+05:30"
    t = _fmt(when, iso)
    return _frame({
        "kiosk_id": R.choice("kiosk", all_kiosks), "mem_ref": [f"TEST{j - TEST_MEMBER_BASE + 1:04d}" for j in keys],
        "sys": R.integers("sys", 110, 131).astype(str), "dia": R.integers("dia", 70, 86).astype(str),
        "pulse": R.integers("pulse", 65, 90).astype(str), "weight": _num(R.between("weight", 55, 85), 1),
        "height": R.integers("height", 155, 181).astype(str), "measured_at": t, "synced_at": t,
    }, keys, rows, "", -1, np.full(len(keys), "test_account", dtype=object),
        np.full(len(keys), "drop:test_account", dtype=object))


# ---------------------------------------------------------------- home BP

EPOCH_2000_IST = pd.Timestamp("2000-01-01", tz=IST).tz_convert("UTC")


def _ms(ts: pd.Series) -> np.ndarray:
    return (ts.astype("datetime64[ns, UTC]").astype("int64") // 1_000_000).to_numpy()


def _home(cfg, ex, care: Care, refs) -> pd.DataFrame:
    seed, h = cfg["seed"], care.home_bp
    n = len(h)
    m, r = h["member_idx"].to_numpy(), _row_numbers(h)
    R = RowRandom(seed, "home", m, r)
    owners = np.unique(m)
    O = RowRandom(seed, "home_owner", owners, 0)
    manual_owner = pd.Series(O.chance("manual", ex["home_manual_owner"]), index=owners)
    resets = pd.Series(O.chance("clock_reset", ex["clock_reset_device"]), index=owners)
    device_id = pd.Series(["DV" + x for x in O.hex_id("device", 12).tolist()], index=owners)
    _unique(device_id.to_numpy(), "device")
    manual = manual_owner.loc[m].to_numpy()
    mess, expect = _blank(n), np.full(n, "keep", dtype=object)

    sbp, dbp = h["sbp"].to_numpy(dtype=float), h["dbp"].to_numpy(dtype=float)
    sys_ = np.where(manual, np.round(sbp / 5) * 5, np.round(sbp)).astype(np.int64)
    dia = np.where(manual, np.round(dbp / 5) * 5, np.round(dbp)).astype(np.int64)
    mess = _add_mess(mess, manual, "manual_entry")
    swap = manual & R.chance("manual_swap", ex["manual_swap"])
    sys_, dia = np.where(swap, dia, sys_), np.where(swap, sys_, dia)
    mess = _add_mess(mess, swap, "manual_swapped")
    expect = _set_expect(expect, swap, "drop:implausible_bp")

    # Clock reset: for one stretch, the device counts time from 1 January 2000.
    reading = h["reading_at"]
    reading_ms = _ms(reading)
    first = reading.groupby(m).transform("min")
    last = reading.groupby(m).transform("max")
    lo, hi = ex["clock_reset_days"]
    span_s = (last - first).dt.total_seconds().to_numpy()
    per_owner_u = pd.Series(O.uniform("reset_start"), index=owners).loc[m].to_numpy()
    per_owner_days = pd.Series(O.between("reset_days", lo, hi), index=owners).loc[m].to_numpy()
    t0 = first + pd.to_timedelta(per_owner_u * span_s, unit="s")
    since = (reading - t0).dt.total_seconds().to_numpy()
    reset = resets.loc[m].to_numpy() & (since >= 0) & (since < per_owner_days * 86400)
    epoch_2000_ms = int(EPOCH_2000_IST.value // 1_000_000)
    reading_ms = np.where(reset, epoch_2000_ms + (since * 1000).astype(np.int64), reading_ms)
    mess = _add_mess(mess, reset, "clock_reset")
    expect = _set_expect(expect, reset, "drop:device_clock")

    real = _frame({
        "device_id": device_id.loc[m].to_numpy(), "device_model": h["device"].to_numpy(dtype=object),
        "mem_ref": refs.loc[m].to_numpy(), "systolic": sys_.astype(str), "diastolic": dia.astype(str),
        "pulse": _num(h["pulse"], 0), "entry_mode": np.where(manual, "manual", "device"),
        "reading_ts": reading_ms.astype(str), "uploaded_ts": _ms(h["uploaded_at"]).astype(str),
    }, m, r * 2, "home_bp", np.arange(n), mess, expect)
    d = np.flatnonzero(R.chance("duplicate", ex["home_duplicate"]))
    dup = real.iloc[d].copy()
    dup["_r"] = r[d] * 2 + 1
    dup["_mess"] = _add_mess(dup["_mess"].to_numpy(dtype=object), np.ones(len(d), bool), "duplicate")
    dup["_expect"] = "drop:duplicate"
    return pd.concat([real, dup], ignore_index=True)


# ---------------------------------------------------------------- teleconsults

def _consults(cfg, ex, care: Care, refs) -> pd.DataFrame:
    c = care.consults
    n = len(c)
    m, r = c["member_idx"].to_numpy(), _row_numbers(c)
    R = RowRandom(cfg["seed"], "consults", m, r)
    mess, expect = _blank(n), np.full(n, "keep", dtype=object)
    icd = c["icd10"].fillna("").to_numpy(dtype=object).copy()
    missing = R.chance("icd_missing", ex["icd_missing"]) & (icd != "")
    has_dot = np.char.find(icd.astype(str), ".") >= 0
    no_dot = ~missing & R.chance("icd_no_dot", ex["icd_no_dot"]) & has_dot
    icd[no_dot] = np.char.replace(icd[no_dot].astype(str), ".", "")
    icd[missing] = ""
    mess = _add_mess(mess, missing, "icd_missing")
    mess = _add_mess(mess, no_dot, "icd_no_dot")
    expect = _set_expect(expect, missing, "fix:infer_icd")
    expect = _set_expect(expect, no_dot, "fix:icd_format")
    consult_id = np.array(["TC" + x for x in R.hex_id("consult_id", 12).tolist()], dtype=object)
    _unique(consult_id, "consult")
    return _frame({
        "consult_id": consult_id, "mem_ref": refs.loc[m].to_numpy(),
        "consult_at": _fmt(c["consult_at"], "%Y-%m-%d %H:%M"), "doctor_specialty": c["specialty"].to_numpy(),
        "provisional_dx": c["text"].to_numpy(), "icd_code": icd,
        "note_closed_at": _fmt(c["note_closed_at"], "%Y-%m-%d %H:%M"),
    }, m, r, "consults", np.arange(n), mess, expect)


# ---------------------------------------------------------------- pharmacy orders

def product_name(brand: str, product_type: str, form_u: float) -> str:
    """How an e-pharmacy prints a product, in one of several free-text forms."""
    name, _, strength = brand.rpartition(" ")
    if not name:
        name, strength = brand, ""
    forms = SUPPLY_FORMS if product_type == "diabetes_supply" else PRODUCT_FORMS
    form = forms[int(form_u * len(forms))]
    return form.format(b=brand, B=brand.upper(), n=name, s=strength)


def _pharmacy(cfg, ex, care: Care, members, refs, drug_types: dict) -> pd.DataFrame:
    seed, p = cfg["seed"], care.pharmacy
    n = len(p)
    m, r = p["member_idx"].to_numpy(), _row_numbers(p)
    R = RowRandom(seed, "pharmacy", m, r)
    brand = p["brand"].to_numpy(dtype=object)
    form_u = R.uniform("form")
    names = np.array([product_name(b, drug_types[b], u) for b, u in zip(brand.tolist(), form_u.tolist())],
                     dtype=object)
    ordered = p["ordered_at"].dt.floor("s")
    # Lines ordered at the same moment share an order ID (named after the group's first line).
    group = pd.Series(r).groupby([m, ordered.to_numpy()]).transform("min").to_numpy()
    order_id = np.array(["PO" + x for x in RowRandom(seed, "orders", m, group).hex_id("order_id", 12).tolist()],
                        dtype=object)
    fmt = "%Y/%m/%d %H:%M:%S"
    # Orders are timed at delivery (the dispense date, guide 8.4). An order not yet delivered when
    # the data were extracted (the window's end) is exported as pending: the extract cannot know
    # it will be delivered. One delivered after the member's last working day is outside membership.
    _, end = window(cfg)
    delivered = p["delivered_at"].dt.floor("s")
    pending = (delivered > end).to_numpy()
    left = pd.Series(m).map(members.set_index("member_idx")["left_at"])
    last_day_end = (left.dt.tz_convert(IST).dt.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).dt.tz_convert("UTC")
    after_leaving = ~pending & (delivered.reset_index(drop=True) > last_day_end).fillna(False).to_numpy()
    mess, expect = _blank(n), np.full(n, "keep", dtype=object)
    mess = _add_mess(mess, pending, "pending_at_extract")
    expect = _set_expect(expect, pending, "drop:not_dispensed")
    mess = _add_mess(mess, after_leaving, "delivered_after_leaving")
    expect = _set_expect(expect, after_leaving, "drop:after_leaving")
    real = _frame({
        "order_id": order_id, "mem_ref": refs.loc[m].to_numpy(), "product_name": names,
        "qty": p["qty"].astype(int).astype(str).to_numpy(),
        "order_status": np.where(pending, "pending", "delivered").astype(object),
        "ordered_at": _fmt(ordered, fmt),
        "delivered_at": np.where(pending, "", _fmt(delivered, fmt)).astype(object),
    }, m, r * 2, "pharmacy", np.arange(n), mess, expect)

    # Cancelled orders: an extra line 1 to 3 days before a real one; never before joining.
    lo, hi = ex["cancel_days_before"]
    when = ordered - pd.to_timedelta(R.between("cancel_days", lo, hi), unit="D")
    joined = pd.Series(m).map(members.set_index("member_idx")["joined_at"]).to_numpy()
    c = np.flatnonzero(R.chance("cancelled", ex["order_cancelled"]) & (when.to_numpy() >= joined))
    cid = np.array(["PO" + x for x in RowRandom(seed, "orders_cancelled", m[c], r[c]).hex_id("order_id", 12).tolist()],
                   dtype=object)
    cancel_names = np.array([product_name(b, drug_types[b], u) for b, u in
                             zip(brand[c].tolist(), R.uniform("cancel_form")[c].tolist())], dtype=object)
    cancelled = _frame({
        "order_id": cid, "mem_ref": refs.loc[m[c]].to_numpy(), "product_name": cancel_names,
        "qty": p["qty"].iloc[c].astype(int).astype(str).to_numpy(),
        "order_status": np.full(len(c), "cancelled", dtype=object),
        "ordered_at": _fmt(when.iloc[c], fmt), "delivered_at": _blank(len(c)),
    }, m[c], r[c] * 2 + 1, "", -1, np.full(len(c), "cancelled_order", dtype=object),
        np.full(len(c), "drop:cancelled", dtype=object))
    out = pd.concat([real, cancelled], ignore_index=True)
    if (out.groupby("order_id")[["mem_ref", "ordered_at"]].nunique() > 1).any().any():
        raise RuntimeError("order IDs collided; lengthen them")
    return out


# ---------------------------------------------------------------- hidden truth

def monthly_truth(cfg: dict, members: pd.DataFrame, body: Body, care: Care) -> pd.DataFrame:
    """True values after treatment for every member and month enrolled (design 7b)."""
    n, months = len(members), body.months
    dm_eff = np.zeros((n, len(months)), dtype=np.float64)
    bp_eff = np.zeros_like(dm_eff)
    on = np.zeros_like(dm_eff, dtype=bool)
    taking = np.zeros_like(on)
    t = care.treatment
    if len(t):
        rows = t["member_idx"].to_numpy()
        cols = months.get_indexer(t["month"])
        if (cols < 0).any():
            raise RuntimeError("treatment months must be body months")
        dm_eff[rows, cols] = t["dm_effect"].to_numpy(dtype=float)
        bp_eff[rows, cols] = t["bp_effect"].to_numpy(dtype=float)
        on[rows, cols] = True
        taking[rows, cols] = t["taking"].to_numpy(dtype=bool)
    glyc = body.glycaemia() - dm_eff
    sbp = treated_sbp(body.sbp(), bp_eff, cfg["care"]["min_treated_sbp"])
    dbp = dbp_from_sbp(sbp, body.dbp_offset[:, None], body.bp_cfg)
    fpg = fpg_from_glycaemia(glyc, body.fpg_offset[:, None], body.glycaemia_cfg)
    # Enrolled in a month if membership overlaps it (times as nanoseconds since 1970, UTC).
    _, end = window(cfg)
    ns = lambda t: pd.DatetimeIndex(t).as_unit("ns").asi8         # noqa: E731
    starts = ns(months)
    month_end = np.append(starts[1:], ns([end])[0])
    joined = ns(members["joined_at"])[:, None]
    stop = ns(members["left_at"].fillna(end))[:, None]
    enrolled = (starts[None, :] < stop) & (month_end[None, :] > joined)
    i, j = np.nonzero(enrolled)
    return pd.DataFrame({
        "member_idx": members["member_idx"].to_numpy()[i], "month": months[j],
        "true_glycaemia": glyc[i, j].astype(np.float32), "true_fpg": fpg[i, j].astype(np.float32),
        "true_sbp": sbp[i, j].astype(np.float32), "true_dbp": dbp[i, j].astype(np.float32),
        "on_treatment": on[i, j], "taking": taking[i, j],
    })


def _truth(cfg, members, body, care, refs) -> dict:
    hidden = members.merge(body.members, on="member_idx").merge(care.truth, on="member_idx")
    hidden.insert(0, "mem_ref", refs.loc[hidden["member_idx"]].to_numpy())
    lapses = care.lapses.copy()
    lapses.insert(0, "mem_ref", refs.loc[lapses["member_idx"]].to_numpy())
    monthly = monthly_truth(cfg, members, body, care)
    monthly.insert(0, "mem_ref", refs.loc[monthly["member_idx"]].to_numpy())
    return {"members.csv": hidden, "lapses.csv": lapses, "monthly.parquet": monthly}


# ---------------------------------------------------------------- the whole export

RAW_FILES = ("members.csv", "lab_reports.csv", "vitals_kiosk.csv", "vitals_home_bp.csv",
             "teleconsults.csv", "pharmacy_orders.csv")


def export_raw(cfg: dict, members: pd.DataFrame, body: Body, care: Care) -> Export:
    ex, seed = cfg["export"], cfg["seed"]
    refs = mem_refs(seed, members)
    types = drug_dictionary().drop_duplicates("brand").set_index("brand")["product_type"].to_dict()
    built = {
        "members.csv": _members(cfg, ex, members, refs),
        "lab_reports.csv": _labs(cfg, ex, care, refs),
        "vitals_kiosk.csv": _kiosk(cfg, ex, care, members, refs),
        "vitals_home_bp.csv": _home(cfg, ex, care, refs),
        "teleconsults.csv": _consults(cfg, ex, care, refs),
        "pharmacy_orders.csv": _pharmacy(cfg, ex, care, members, refs, types),
    }
    files, keys = {}, []
    for name in RAW_FILES:
        files[name], key = _finish(name, built[name], seed)
        keys.append(key)
    return Export(files, pd.concat(keys, ignore_index=True), _truth(cfg, members, body, care, refs))


def write_export(export: Export, out_dir: Path) -> dict:
    """Write raw files to out_dir and the hidden truth to out_dir/_truth. Returns row counts."""
    out_dir = Path(out_dir)
    truth_dir = out_dir / "_truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, df in export.files.items():
        df.to_csv(out_dir / name, index=False, lineterminator="\n")
        counts[name] = len(df)
    export.key.to_csv(truth_dir / "export_key.csv", index=False, lineterminator="\n")
    for name, df in export.truth.items():
        if name.endswith(".parquet"):
            df.to_parquet(truth_dir / name, index=False)
        else:
            df.to_csv(truth_dir / name, index=False, lineterminator="\n")
    return counts
