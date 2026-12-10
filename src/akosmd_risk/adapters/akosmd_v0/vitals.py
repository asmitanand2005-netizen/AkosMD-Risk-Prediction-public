"""Step 3d: kiosk and home BP readings to the canonical vitals table (design section 3, vitals).

Rules run in the design's order (member checks, duplicates, BP plausibility, times, device
clock, membership, conflicting readings) and the first rule that drops a row names the reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from akosmd_risk.adapters.base import RowLog, epoch_ms_to_utc, outside_membership, sort_key
from akosmd_risk.schema import ENTRY_MODES, VITAL_MEASURES

KIOSK_TIME = "%Y-%m-%dT%H:%M:%S%z"


def bp_implausible(sbp: np.ndarray, dbp: np.ndarray) -> np.ndarray:
    """Guide 9.3: reject systolic below 60 or above 280, diastolic below 30 or above 180,
    or systolic not above diastolic (missing values count as implausible)."""
    with np.errstate(invalid="ignore"):
        bad = (sbp < 60) | (sbp > 280) | (dbp < 30) | (dbp > 180) | (sbp <= dbp)
    return bad | np.isnan(sbp) | np.isnan(dbp)


def _number(raw: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(raw[col].str.strip(), errors="coerce").to_numpy(dtype=float)


def _long(member: np.ndarray, device: str, event: pd.Series, available: pd.Series, measures: dict,
          log: RowLog, entry_mode: np.ndarray | None = None) -> pd.DataFrame:
    """One canonical row per measure of each kept reading; a value missing or outside the
    Phase 1 limits gives no row for that measure (noted), the rest of the reading is kept.
    Times stay datetime arrays (`.array`), so even an empty result has the right types."""
    keep = log.kept
    if entry_mode is None:                                   # kiosk readings are never typed in
        entry_mode = np.full(len(member), None, dtype=object)
    parts = []
    for measure, values in measures.items():
        spec = VITAL_MEASURES[measure]
        with np.errstate(invalid="ignore"):
            outside = (values < spec.low) | (values > spec.high)
        log.note(outside & keep, f"{measure}_out_of_range")
        ok = keep & ~np.isnan(values) & ~outside
        parts.append(pd.DataFrame({
            "member_id": member[ok], "measure": measure, "value": values[ok], "unit": spec.unit,
            "device_type": device, "entry_mode": entry_mode[ok],
            "event_time": event.array[ok], "available_time": available.array[ok]}))
    out = pd.concat(parts, ignore_index=True)
    for col in ("member_id", "measure", "unit", "device_type", "entry_mode"):
        out[col] = out[col].astype("str")
    return out


def _members_then_duplicates(raw: pd.DataFrame, log: RowLog, members: pd.DataFrame, test_accounts: set,
                             device: str, event: pd.Series, values: dict, available: pd.Series,
                             impossible: np.ndarray) -> np.ndarray:
    """Member checks, then duplicates (guide 9.3: repeated syncs). The same member, device,
    moment and values is one reading, even if uploaded twice or written differently ("133"
    and "133.0", +05:30 and UTC); the earliest upload whose times are possible is kept, so a good
    copy is never lost to an impossible copy of itself (`impossible`: uploaded before it was taken)."""
    ref = raw["mem_ref"].str.strip()
    log.drop(ref.isin(test_accounts), "test_account")
    log.drop(~ref.isin(set(members["member_id"])), "unknown_member")
    same = pd.DataFrame({"ref": ref, "device": raw[device].str.strip(), "at": sort_key(event), **values})
    order = np.lexsort((raw["line"].to_numpy(), sort_key(available), np.asarray(impossible, dtype=bool)))
    later = np.zeros(len(raw), dtype=bool)
    later[order] = same.iloc[order].duplicated(keep="first").to_numpy()
    # An unreadable time is no moment: two such rows are not copies of one reading, and the time rule
    # below names their real problem.
    log.drop(later & event.notna().to_numpy(), "duplicate")
    return ref.to_numpy(dtype=object)


def _conflicts(log: RowLog, ref: np.ndarray, event: pd.Series, available: pd.Series) -> None:
    """Different readings of one member at the same moment from the same kind of device: nobody can say
    which is right, and the canonical key allows one. The reading that arrived first is kept, because a
    prediction made before the second arrived saw it; every reading from the moment a second one arrives is
    dropped (no look-ahead: the user's decision of 16 Oct 2026, as for lab versions). Readings that arrive
    together are all dropped."""
    at = pd.DataFrame({"ref": ref, "at": sort_key(event), "avail": sort_key(available)})[log.kept]
    several = at[at.duplicated(["ref", "at"], keep=False)]
    groups = several.groupby(["ref", "at"])["avail"]
    first = several["avail"] == groups.transform("min")
    alone_first = first & (first.groupby([several["ref"], several["at"]]).transform("sum") == 1)
    clash = np.zeros(len(ref), dtype=bool)
    clash[several.index[~alone_first.to_numpy()]] = True
    log.drop(clash, "conflicting_reading")


def _in_limits(v: dict, measure: str) -> np.ndarray:
    spec = VITAL_MEASURES[measure]
    with np.errstate(invalid="ignore"):
        return (v[measure] >= spec.low) & (v[measure] <= spec.high)


def adapt_kiosk(raw: pd.DataFrame, members: pd.DataFrame, test_accounts: set) -> tuple[pd.DataFrame, RowLog]:
    raw = raw.reset_index(drop=True)
    log = RowLog("vitals_kiosk.csv", raw["line"])
    measured = pd.to_datetime(raw["measured_at"].str.strip(), format=KIOSK_TIME, errors="coerce", utc=True)
    synced = pd.to_datetime(raw["synced_at"].str.strip(), format=KIOSK_TIME, errors="coerce", utc=True)
    v = {"sbp": _number(raw, "sys"), "dbp": _number(raw, "dia"), "pulse": _number(raw, "pulse"),
         "weight_kg": _number(raw, "weight"), "height_cm": _number(raw, "height")}
    ref = _members_then_duplicates(raw, log, members, test_accounts, "kiosk_id", measured, v, synced,
                                   (synced < measured).to_numpy())
    # A visit where BP was not taken keeps its other measures. An implausible BP (guide 9.3) drops the
    # cuff's measures (systolic, diastolic, pulse) but not weight and height, which come from the scale;
    # a visit with nothing else usable is dropped.
    no_bp = np.isnan(v["sbp"]) & np.isnan(v["dbp"])
    bad_bp = bp_implausible(v["sbp"], v["dbp"]) & ~no_bp
    scale = _in_limits(v, "weight_kg") | _in_limits(v, "height_cm")             # a usable value, not just a filled field
    log.drop(bad_bp & ~scale, "implausible_bp")
    v = {**v, **{m: np.where(bad_bp, np.nan, v[m]) for m in ("sbp", "dbp", "pulse")}}
    # A visit with no usable measure at all (every field blank, or only out-of-range values) would give
    # no canonical row: it is dropped, so no row disappears silently.
    anything = np.logical_or.reduce([_in_limits(v, measure) for measure in v])
    log.drop(~anything, "no_usable_measure")
    log.note(bad_bp & log.kept, "bp_removed")
    log.note(no_bp & log.kept, "bp_not_taken")
    log.drop(measured.isna() | synced.isna(), "unparseable_time")
    log.drop((synced < measured).to_numpy(), "time_order")                # synced before it was measured
    enrolled = pd.Series(ref).map(members.set_index("member_id")["enrolled_at"])
    log.drop((measured < enrolled).fillna(False).to_numpy(), "device_clock")   # e.g. a kiosk clock at 2000-01-01
    outside_membership(log, pd.Series(ref), measured, members)
    # A garbled copy beside a good reading of the same moment is just a bad cuff reading: drop it
    # so the good reading is not lost as a conflict.
    at = pd.DataFrame({"ref": ref, "at": sort_key(measured), "good": ~bad_bp})[log.kept]
    has_good = at.groupby(["ref", "at"])["good"].transform("any").to_numpy()
    garbled = np.zeros(len(raw), dtype=bool)
    garbled[at.index[(~at["good"]).to_numpy() & has_good]] = True
    log.drop(garbled, "implausible_bp")
    _conflicts(log, ref, measured, synced)
    return _long(ref, "kiosk", measured, synced, v, log), log


def adapt_home(raw: pd.DataFrame, settings: dict, members: pd.DataFrame,
               test_accounts: set) -> tuple[pd.DataFrame, RowLog]:
    raw = raw.reset_index(drop=True)
    log = RowLog("vitals_home_bp.csv", raw["line"])
    reading = epoch_ms_to_utc(raw["reading_ts"])
    upload = epoch_ms_to_utc(raw["uploaded_ts"])
    v = {"sbp": _number(raw, "systolic"), "dbp": _number(raw, "diastolic"), "pulse": _number(raw, "pulse")}
    ref = _members_then_duplicates(raw, log, members, test_accounts, "device_id", reading, v, upload,
                                   (reading > upload).to_numpy())
    log.drop(bp_implausible(v["sbp"], v["dbp"]), "implausible_bp")
    log.drop(reading.isna() | upload.isna(), "unparseable_time")
    # Guide 9.2 and 11.6: a device clock that reset (a reading timed after its own upload, or
    # before the member joined) cannot be trusted. Late uploads are real: kept and noted.
    enrolled = pd.Series(ref).map(members.set_index("member_id")["enrolled_at"])
    log.drop(((reading > upload) | (reading < enrolled)).fillna(False).to_numpy(), "device_clock")
    outside_membership(log, pd.Series(ref), reading, members)
    _conflicts(log, ref, reading, upload)
    late = (upload - reading) > pd.Timedelta(hours=settings["late_upload_hours"])
    log.note(late.to_numpy() & log.kept, "late_upload")
    # Guide 9.2: keep entry methods separate. An unrecognised value is kept as unknown (null), not guessed.
    mode = raw["entry_mode"].str.strip().str.lower()
    log.note((mode == "manual").to_numpy() & log.kept, "manual_entry")
    log.note((~mode.isin(ENTRY_MODES)).to_numpy() & log.kept, "unknown_entry_mode")
    entry_mode = mode.where(mode.isin(ENTRY_MODES)).to_numpy(dtype=object)
    return _long(ref, "home_bp", reading, upload, v, log, entry_mode), log
