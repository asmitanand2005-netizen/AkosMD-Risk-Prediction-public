"""Hand-built members for the label tests: each test tells one member's story in canonical rows.

Times are written in Indian time ("2024-03-01 09:00") and stored in UTC, as the canonical tables do.
Every table built here passes validate(), so a test can never pass on data the contract forbids.
"""
from __future__ import annotations

import pandas as pd

from akosmd_risk.schema import TABLES, validate

DTYPES = {"str": "str", "float": "float64", "bool": "bool", "datetime": "datetime64[ns, UTC]"}
IST = "Asia/Kolkata"
DAYS = pd.Timedelta(days=1)


def at(text: str) -> pd.Timestamp:
    """An Indian-time moment as UTC."""
    return pd.Timestamp(text, tz=IST).tz_convert("UTC")


def member(member_id="M1", born="1980-05-01", sex="M", enrolled="2022-01-10 09:00", left=None) -> dict:
    return {"member_id": member_id, "birth_date": pd.Timestamp(born, tz="UTC"), "sex": sex,
            "corporate_client": "CL01", "city": "Pune", "fam_hx_diabetes": False, "fam_hx_hypertension": False,
            "enrolled_at": at(enrolled), "left_at": at(left) if left else pd.NaT}


def lab(loinc: str, value: float, collected, released=None, member_id="M1") -> dict:
    """One lab result; collected and released are Indian-time text or UTC Timestamps."""
    c = at(collected) if isinstance(collected, str) else collected
    r = c + pd.Timedelta(hours=30) if released is None else (at(released) if isinstance(released, str) else released)
    unit = {"4548-4": "%", "1558-6": "mg/dL", "2160-0": "mg/dL", "2093-3": "mg/dL"}[loinc]
    return {"member_id": member_id, "loinc": loinc, "test": loinc, "value": float(value), "unit": unit,
            "event_time": c, "available_time": r, "lab_partner": "LabA"}


def hba1c(value, collected, released=None, member_id="M1") -> dict:
    return lab("4548-4", value, collected, released, member_id)


def fpg(value, collected, released=None, member_id="M1") -> dict:
    return lab("1558-6", value, collected, released, member_id)


def checkup(day: str, hba1c_pct=5.4, fpg_mg_dl=92.0, member_id="M1", released_hours=30) -> list[dict]:
    """An annual check-up: HbA1c, fasting glucose, creatinine and cholesterol collected at 08:30 on `day`."""
    c = at(f"{day} 08:30")
    r = c + pd.Timedelta(hours=released_hours)
    return [lab("4548-4", hba1c_pct, c, r, member_id), lab("1558-6", fpg_mg_dl, c, r, member_id),
            lab("2160-0", 0.9, c, r, member_id), lab("2093-3", 180, c, r, member_id)]


def consult(when: str, icd10, text: str, inferred=False, member_id="M1", closed_hours=2) -> dict:
    t = at(when)
    return {"member_id": member_id, "icd10": icd10, "dx_text": text, "icd_inferred": inferred,
            "event_time": t, "available_time": t + pd.Timedelta(hours=closed_hours)}


def dispensing(delivered: str, atc: str, line_id: str, molecule="glimepiride", member_id="M1",
               product_type="drug") -> dict:
    t = at(delivered)
    return {"member_id": member_id, "rx_source": "pharmacy_order", "rx_line_id": line_id, "brand": "Brand",
            "product_type": product_type, "molecule": molecule if atc else None, "atc": atc or None,
            "strength_mg": 1.0 if atc else None, "quantity": 1.0, "units_per_pack": 30.0,
            "event_time": t, "available_time": t}


def tables(members=None, labs=(), diagnoses=(), prescriptions=(), vitals=()) -> dict[str, pd.DataFrame]:
    """The five canonical tables, checked against the contract."""
    rows = {"members": members or [member()], "lab_results": list(labs), "vitals": list(vitals),
            "prescriptions": list(prescriptions), "diagnoses": list(diagnoses)}
    out = {}
    for name, spec in TABLES.items():
        df = pd.DataFrame(rows[name], columns=[c.name for c in spec.columns])
        for c in spec.columns:
            df[c.name] = (pd.to_datetime(df[c.name], utc=True).astype(DTYPES["datetime"]) if c.dtype == "datetime"
                          else df[c.name].astype(DTYPES[c.dtype]))
        out[name] = df
    problems = validate(out)
    assert problems == [], [str(p) for p in problems]
    return out


def kiosk(when, sbp: float, dbp: float, member_id="M1", synced_minutes=2) -> list[dict]:
    """A kiosk BP reading (systolic and diastolic rows), synced a few minutes later."""
    t = at(when) if isinstance(when, str) else when
    a = t + pd.Timedelta(minutes=synced_minutes)
    return [{"member_id": member_id, "measure": m, "value": float(v), "unit": "mm[Hg]", "device_type": "kiosk",
             "entry_mode": None, "event_time": t, "available_time": a} for m, v in (("sbp", sbp), ("dbp", dbp))]


def home(when, sbp: float, dbp: float, member_id="M1", mode="device", uploaded_minutes=30) -> list[dict]:
    """A home cuff BP reading, sent by the device or typed in (`mode`)."""
    t = at(when) if isinstance(when, str) else when
    a = t + pd.Timedelta(minutes=uploaded_minutes)
    return [{"member_id": member_id, "measure": m, "value": float(v), "unit": "mm[Hg]", "device_type": "home_bp",
             "entry_mode": mode, "event_time": t, "available_time": a} for m, v in (("sbp", sbp), ("dbp", dbp))]


def monthly(atc="C09CA07", molecule="telmisartan", start="2022-03-02", end="2026-09-01", member_id="M1") -> list[dict]:
    """A BP drug delivered on the second day of every month (telmisartan by default)."""
    days = pd.date_range(start, end, freq="MS") + pd.Timedelta(days=1)
    return [dispensing(f"{d:%Y-%m-%d} 18:00", atc, f"L{i}", molecule=molecule, member_id=member_id) for i, d in enumerate(days)]


DX = [consult("2022-03-01 10:00", "I10", "Stage 1 HTN")]      # a hypertension consult on 1 March 2022
