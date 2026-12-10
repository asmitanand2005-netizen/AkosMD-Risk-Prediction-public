# Study notes: step 3d, kiosk and home BP readings

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/adapters/akosmd_v0/vitals.py` | Kiosk and home cuff readings to the canonical vitals table (long format: one row per measure) |
| `tests/adapters/test_vitals.py` | One test per rule, line-by-line agreement with the answer key, values against the clean readings |

## Key ideas
- **Long format.** One kiosk visit becomes up to five rows (systolic, diastolic, pulse, weight, height); a home reading becomes three. A blank field simply gives no row.
- **A bad BP drops the cuff's measures** (guide 9.3): systolic below 60 or above 280, diastolic below 30 or above 180, or systolic not above diastolic. Swapped values are not repaired; guessing would hide a faulty device. Weight and height come from the scale, so they are kept (decided 14 Oct 2026); a visit with nothing else usable is dropped.
- **Device clocks** (guide 9.2, 11.6): a home reading timed after its own upload, or before the member joined, has a broken clock and is dropped. A reading uploaded days late is real: it is kept, and its `available_time` is the upload time, so no model sees it before the programme could.
- **Repeated syncs are one reading:** same member, device, time and values; the earliest upload is kept, so the reading is never visible later than it really was.
- **Device types stay separate** (kiosk vs home cuff) all the way to features, because home readings run lower (guide 9.7). Manual entries are kept, noted and carried in `entry_mode`, so the hypertension label can leave them out (step 4a decision D8) and Phase 5 can judge them.

## Questions to test yourself
1. Why does one implausible BP value drop the pulse from the same reading too, but not the weight?
2. Why is a reading uploaded three days late kept, but one timed after its upload dropped?
3. Why keep the earliest upload of a repeated reading?
4. Why must kiosk and home readings never be mixed in one feature?
