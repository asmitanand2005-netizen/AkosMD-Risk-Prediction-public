"""Step 3c: lab_reports.csv to the canonical lab_results table (design section 3, labs).

Rules run in the design's order (member checks, duplicates, test name, result text,
times, units, plausibility, versions) and the first rule that drops a row names the reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from akosmd_risk.adapters.base import IST, RowLog, local_to_utc, outside_membership
from akosmd_risk.schema import LAB_TESTS, LOINC

TIME_FORMAT = "%d-%m-%Y %H:%M"
MG_DL_PER_MMOL_GLUCOSE = 18.016
FLAG = r"\s+[HL]$"                       # " H" or " L" printed after a result (guide 6.4)
CENSORED = r"^[<>]\s*\d"                 # "<5", "> 600" (guide 6.4)


def ifcc_to_ngsp(mmol_per_mol):
    """HbA1c in mmol/mol (IFCC) to % (NGSP): the master equation, % = IFCC / 10.929 + 2.15."""
    return mmol_per_mol / 10.929 + 2.15


def _later_copies(keys: pd.DataFrame, sample: list, released: pd.Series, impossible: np.ndarray,
                  line: pd.Series) -> np.ndarray:
    """True for every row that re-sends the version just before it (guide 6.7).

    The rows of one sample are taken in release order, with copies whose times are impossible
    (released before collection) after every possible one, so a good copy is never lost to an
    impossible copy of itself. A row is a resend only if the version released just before it,
    in the same sample, has the same content: in final 8.5, amended 5.8, amended 6.2, amended 5.8
    the last 5.8 corrects the 6.2 and is a version of its own, not a resend of the first 5.8."""
    order = np.lexsort((line.to_numpy(), released.fillna(pd.Timestamp.max.tz_localize("UTC")).to_numpy(),
                        np.asarray(impossible, dtype=bool)))
    ranked = keys.iloc[order]
    sample_id = ranked.groupby(sample, sort=False, dropna=False).ngroup().to_numpy()
    content_id = ranked.groupby(list(keys.columns), sort=False, dropna=False).ngroup().to_numpy()
    by_sample = np.argsort(sample_id, kind="stable")          # release order kept within each sample
    s, c = sample_id[by_sample], content_id[by_sample]
    repeat = np.zeros(len(keys), dtype=bool)
    repeat[1:] = (s[1:] == s[:-1]) & (c[1:] == c[:-1])
    later = np.zeros(len(keys), dtype=bool)
    later[order[by_sample]] = repeat
    return later


def _never_visible(v: pd.DataFrame, sample: list) -> np.ndarray:
    """Row labels of versions that a later-released version of the same sample becomes available
    no later than: by the time they could be seen, a newer version already was."""
    several = v[v.duplicated(sample, keep=False)].sort_values(sample + ["released"])
    if several.empty:
        return np.array([], dtype=int)
    later_min = (several.iloc[::-1].groupby(sample, sort=False)["available"].cummin()   # min over this and later
                 .iloc[::-1].groupby([several[c] for c in sample], sort=False).shift(-1))  # later ones only
    return several.index[(later_min <= several["available"]).fillna(False).to_numpy()].to_numpy()


def adapt_labs(raw: pd.DataFrame, settings: dict, test_names: dict, members: pd.DataFrame,
               test_accounts: set) -> tuple[pd.DataFrame, RowLog, dict]:
    """Returns the canonical lab_results table, the row log, and what could not be read, with counts:
    test names, result texts, units (per test) and report statuses."""
    raw = raw.reset_index(drop=True)                 # positions and labels must agree below
    log = RowLog("lab_reports.csv", raw["line"])
    ref = raw["mem_ref"].str.strip()
    name = raw["test_name"].str.strip()
    loinc = name.str.lower().map(test_names)
    text = raw["result"].str.strip()
    value = pd.to_numeric(text.str.replace(FLAG, "", regex=True), errors="coerce").to_numpy(dtype=float)
    unit = raw["unit"].str.strip().to_numpy(dtype=object)
    status = raw["report_status"].str.strip().str.lower()
    collected = local_to_utc(raw["collected_at"].str.strip(), TIME_FORMAT)
    reported = local_to_utc(raw["reported_at"].str.strip(), TIME_FORMAT)

    # 1. Member checks.
    log.drop(ref.isin(test_accounts), "test_account")
    log.drop(~ref.isin(set(members["member_id"])), "unknown_member")

    # 2. Duplicates (guide 6.7): the same member, test, collection time, result, unit and report
    #    status is one report, even if sent again later; the earliest copy whose times are possible is
    #    kept. A copy re-sent after a different version of the same sample is a version of its own.
    same = pd.DataFrame({"ref": ref, "test": loinc.fillna(name.str.lower()), "collected": raw["collected_at"].str.strip(),
                         "result": pd.Series(value).astype(str).where(~np.isnan(value), text), "unit": unit,
                         "status": status})
    impossible = (reported < collected).fillna(False).to_numpy()
    log.drop(_later_copies(same, ["ref", "test", "collected"], reported, impossible, raw["line"]), "duplicate")

    # 3. Test name to LOINC.
    unknown = {"test name": name[loinc.isna() & log.kept].value_counts().to_dict()}
    log.drop(loinc.isna(), "unknown_test")

    # 4. Result text: censored values, rejected specimens (a listed text such as "Hemolysed" or "QNS"),
    #    and any other text that is not a number ("5.8H", "1.23 (H)", "Negative"), which is reported so a
    #    new result format is seen, not hidden under a clinical reason.
    log.drop(text.str.contains(CENSORED, regex=True), "censored_value")
    rejected = text.str.lower().isin({t.lower() for t in settings["specimen_rejected_texts"]}).to_numpy()
    log.drop(np.isnan(value) & rejected, "specimen_rejected")
    unknown["result text"] = text[np.isnan(value) & log.kept].value_counts().to_dict()
    log.drop(np.isnan(value), "unreadable_result")
    log.note(text.str.contains(FLAG, regex=True) & log.kept, "flag_removed")

    # 5. Times: readable, and the report released after the sample was collected.
    log.drop(collected.isna() | reported.isna(), "unparseable_time")
    log.drop((reported < collected).to_numpy(), "time_order")
    # Membership (design section 1): a sample collected after the member left, or before birth. The
    # collection time decides, so a sample taken before leaving but reported after stays usable. Run
    # before the units, so such a row does not vote in its lab-month.
    outside_membership(log, ref, collected, members)

    # 6. Units (guide 6.1, 6.3).
    code = loinc.to_numpy(dtype=object)
    hba1c, fpg = code == LOINC["hba1c"], code == LOINC["fpg"]
    ifcc = hba1c & (unit == "mmol/mol")
    stated_mmol = fpg & (unit == "mmol/L")
    # A glucose stated in mmol/L above the ceiling (40 mmol/L, about 720 mg/dL) is almost surely mg/dL
    # with the wrong unit ("98 mmol/L"); converted it would pass as strong evidence of diabetes.
    mmol_too_high = stated_mmol & (value > settings["glucose_mmol_l_ceiling"])
    # Likewise an HbA1c stated in mmol/mol below the floor (20 mmol/mol, about 4.0%) is almost surely a %
    # value with the wrong unit ("8.0 mmol/mol"); converted it would pass as a normal result (2.9%).
    ifcc_too_low = ifcc & (value < settings["hba1c_mmol_mol_floor"])
    # Glucose "mg/dL" below the floor is mmol/L only if most of that lab's glucose results that
    # (Indian) calendar month are below it, with enough results (guide 6.3: infer a unit from the
    # lab's values, never from one row). The unit is only known once the month's results are in,
    # so a converted value becomes usable then, not at its own release (no look-ahead).
    below = fpg & (unit == "mg/dL") & (value < settings["glucose_mg_dl_floor"])
    local = collected.dt.tz_convert(IST)
    month = local.dt.year * 100 + local.dt.month
    lab = raw["lab_partner"].str.strip()
    lab = lab.where(lab != "")              # a blank partner is an unknown lab (null), never one pooled "lab"
    in_scope = pd.Series(fpg & (unit == "mg/dL") & log.kept)
    groups = pd.Series(below, dtype=float).where(in_scope).groupby([lab, month])
    share_below = groups.transform("mean").fillna(0).to_numpy()
    results = groups.transform("count").to_numpy()            # too few results say nothing about a lab
    mmol_month = (share_below > 0.5) & (results >= settings["glucose_unit_min_results"])
    assumed_mmol = below & mmol_month
    # In a lab-month that reports mmol/L, a value just above the floor is either unit: 38 could be a
    # low reading in mg/dL or 685 mg/dL written in mmol/L. Neither can be trusted.
    either_unit = (fpg & (unit == "mg/dL") & mmol_month & (value >= settings["glucose_mg_dl_floor"])
                   & (value <= settings["glucose_ambiguous_upper_mg_dl"]))
    # Every glucose whose fate depends on the month's verdict (converted, dropped or kept: any "mg/dL"
    # value up to the top of the ambiguous band) becomes usable only once the month's results are in.
    # An unknown lab has no lab-month (its rows form no group): it never shows mmol/L, so a value below
    # the floor is ambiguous and a value from 30 to 45 is kept as mg/dL, usable at its own release.
    month_complete = reported.where(in_scope).groupby([lab, month]).transform("max").fillna(reported)
    waits_for_month = fpg & (unit == "mg/dL") & (value <= settings["glucose_ambiguous_upper_mg_dl"])
    available = reported.where(~waits_for_month, np.maximum(reported, month_complete))
    value = np.where(ifcc, ifcc_to_ngsp(value), value)
    value = np.where(stated_mmol | assumed_mmol, value * MG_DL_PER_MMOL_GLUCOSE, value)
    log.note((ifcc | stated_mmol) & log.kept, "converted_unit")
    log.note(assumed_mmol & log.kept, "assumed_mmol")
    standard = np.array([LAB_TESTS[c].unit if isinstance(c, str) else "" for c in code], dtype=object)
    strange = ~((unit == standard) | ifcc | stated_mmol)
    unknown["unit"] = (name + ": " + raw["unit"].str.strip())[strange & log.kept].value_counts().to_dict()
    log.drop(strange, "unknown_unit")
    log.drop((below & ~assumed_mmol) | either_unit | mmol_too_high | ifcc_too_low, "ambiguous_unit")

    # 7. Plausibility (guide 6.5; the Phase 1 limits).
    low = np.array([LAB_TESTS[c].low if isinstance(c, str) else np.nan for c in code])
    high = np.array([LAB_TESTS[c].high if isinstance(c, str) else np.nan for c in code])
    log.drop((value < low) | (value > high), "implausible_value")

    # 8. Versions (guide 6.7): rows sharing member, LOINC and collection time are versions of one
    #    sample. Their order comes from when each was released. If that order cannot be trusted
    #    (two versions released at the same time, or an amendment released no later than a final
    #    report), every version of the sample is dropped. A version that becomes usable no earlier
    #    than a later-released one (for example while waiting for its lab-month) could never be seen.
    #    Only "amended" is recognised; any other status counts as a final report and is reported. It is
    #    counted before this rule, which it can affect (a "corrected" report read as final may conflict).
    unknown["report status"] = status[~status.isin(["final", "amended"]) & log.kept].value_counts().to_dict()
    sample = ["ref", "code", "collected"]
    v = pd.DataFrame({"ref": ref, "code": code, "collected": collected, "released": reported,
                      "available": available, "amended": (status == "amended").to_numpy()})[log.kept]
    #    The order becomes untrusted at a moment: the first release shared by two versions, or the first
    #    final report released no earlier than an amendment. Versions usable before that moment were
    #    seen and stay (a later conflict must not change what an earlier prediction saw); the rest drop.
    by_sample = [v[c] for c in sample]
    first_amendment = v["released"].where(v["amended"]).groupby(by_sample).transform("min")
    final_after = v["released"].where(~v["amended"] & (v["released"] >= first_amendment))
    same_release = v.groupby(sample + ["released"])["released"].transform("size") > 1
    tie = v["released"].where(same_release)
    conflict_at = pd.concat([final_after.groupby(by_sample).transform("min"),
                             tie.groupby(by_sample).transform("min")], axis=1).min(axis=1)
    conflict = np.zeros(len(raw), dtype=bool)
    conflict[v.index[(v["available"] >= conflict_at).fillna(False).to_numpy()]] = True
    log.drop(conflict, "conflicting_result")
    v = v[~conflict[v.index]]
    hidden = np.zeros(len(raw), dtype=bool)
    hidden[_never_visible(v, sample)] = True
    log.drop(hidden, "superseded_before_visible")

    log.note((status == "amended") & log.kept, "amendment")
    kept = pd.DataFrame({"ref": ref, "code": code, "collected": collected})[log.kept]
    amended_samples = kept[(status == "amended")[log.kept]].drop_duplicates()
    earlier = kept.reset_index().merge(amended_samples, on=sample)["index"].to_numpy()
    is_earlier = np.zeros(len(raw), dtype=bool)
    is_earlier[earlier] = True
    log.note(is_earlier & (status != "amended").to_numpy() & log.kept, "earlier_version")

    keep = log.kept
    out = pd.DataFrame({
        "member_id": ref, "loinc": code, "test": name, "value": value, "unit": standard,
        "event_time": collected, "available_time": available, "lab_partner": lab,
    })[keep].reset_index(drop=True)
    for col in ("member_id", "loinc", "test", "unit", "lab_partner"):
        out[col] = out[col].astype("str")
    out["value"] = out["value"].astype(float)
    return out, log, unknown
