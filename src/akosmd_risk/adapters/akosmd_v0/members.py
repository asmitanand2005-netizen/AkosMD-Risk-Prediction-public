"""Step 3b: members.csv to the canonical members table (design section 3, members).

Rules run in the design's order and the first rule that drops a row names the reason.
"""
from __future__ import annotations

import pandas as pd

from akosmd_risk.adapters.base import RowLog, local_to_utc
from akosmd_risk.schema import EARLIEST_BIRTH

SEX = {"M": "M", "MALE": "M", "F": "F", "FEMALE": "F"}
FAMILY_HISTORY = {"Y": True, "N": False}


def adapt_members(raw: pd.DataFrame, settings: dict, cities: dict) -> tuple[pd.DataFrame, RowLog, dict]:
    """Returns the canonical members table, the row log, and values the reference
    tables could not map ({"city": {...}, "family_history": {...}, "sex": {...}}, with counts)."""
    log = RowLog("members.csv", raw["line"])
    text = {col: raw[col].str.strip() for col in raw.columns if col != "line"}
    ref = text["mem_ref"]
    log.drop(ref.str.match(settings["test_account_pattern"]), "test_account")

    # Required fields (Phase 1): reference, employer, date of birth, joining date. Sex is not required
    # (decided 16 Oct 2026): any value other than M or F, blank included, becomes null and the member
    # is kept, so a member recorded as other or not recorded keeps their history.
    sex = text["gender"].str.upper().map(SEX)
    blank = (ref == "") | (text["corporate_client"] == "") | (text["dob"] == "") | (text["joined"] == "")
    log.drop(blank, "missing_required")

    birth = pd.to_datetime(text["dob"], format="%d/%m/%Y", errors="coerce").dt.tz_localize("UTC")
    enrolled = local_to_utc(text["joined"], "%Y-%m-%d")
    # The last working day: the member left at the end of it, Indian time.
    left = local_to_utc(text["exit_date"], "%d/%m/%Y") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    log.drop(birth.isna() | enrolled.isna() | ((text["exit_date"] != "") & left.isna()), "unparseable_time")
    # The contract's earliest birth date (1900) too: a birth year typed 1890 for 1990 would make a
    # 134-year-old member, and a later corrected row for the same reference should win instead.
    log.drop((birth < EARLIEST_BIRTH) | (birth > enrolled) | (left < enrolled), "bad_dates")

    # One row per member: the first valid row wins, so a broken first row does not cost the
    # member. A later valid row that disagrees with it is noted as a conflict. Rows are matched on
    # the trimmed reference ("AK1" and " AK1 " are one member), the same one used everywhere else.
    # A row with a recorded sex (M or F) is kept ahead of one without, so a blank or "Other" row
    # does not hide a later "F"; among rows alike the first wins.
    valid = pd.Series(log.kept, index=raw.index)
    by_sex = sex.isna().sort_values(kind="stable").index
    repeat = valid & ref.where(valid)[by_sex].duplicated(keep="first").reindex(raw.index)
    content = raw.drop(columns=["line", "mem_ref"])
    first = content[valid & ~repeat].set_axis(ref[valid & ~repeat])
    differs = [repeat[i] and not content.loc[i].equals(first.loc[ref[i]]) for i in raw.index]
    log.note(differs, "conflict")
    log.drop(repeat, "duplicate")

    city = text["city"].str.lower().map(cities)
    unknown_city = text["city"][city.isna() & (text["city"] != "") & log.kept].value_counts().to_dict()
    city = city.fillna(text["city"].where(text["city"] != ""))
    log.note(city.notna() & (city != raw["city"]) & log.kept, "city_name")      # any spelling that changed

    def family(col):
        value = text[col].str.upper()
        return value.map(FAMILY_HISTORY).astype("boolean"), value[~value.isin(["Y", "N", ""]) & log.kept]

    dm, odd_dm = family("fam_hx_dm")
    htn, odd_htn = family("fam_hx_htn")
    unknown = {"city": unknown_city, "family_history": pd.concat([odd_dm, odd_htn]).value_counts().to_dict(),
               "sex": text["gender"][sex.isna() & (text["gender"] != "") & log.kept].value_counts().to_dict()}

    keep = log.kept
    members = pd.DataFrame({
        "member_id": ref, "birth_date": birth, "sex": sex, "corporate_client": text["corporate_client"],
        "city": city, "fam_hx_diabetes": dm, "fam_hx_hypertension": htn, "enrolled_at": enrolled, "left_at": left,
    })[keep].reset_index(drop=True)
    for col in ("member_id", "sex", "corporate_client", "city"):
        members[col] = members[col].astype("str")
    return members, log, unknown
