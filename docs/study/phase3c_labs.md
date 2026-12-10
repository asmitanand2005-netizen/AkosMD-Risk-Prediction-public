# Study notes: step 3c, lab results

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/adapters/akosmd_v0/labs.py` | `lab_reports.csv` to the canonical lab_results table |
| `configs/adapter/lab_test_names.csv` | Test-name spellings to LOINC codes |
| `tests/adapters/test_labs.py` | One test per rule, plus line-by-line agreement with the answer key and values against the clean care data |

## Key ideas
- **Rule order matters.** Member checks, then duplicates, then test name, result text, units, plausibility and times. The first rule to drop a row names the reason, so a resent copy of a rejected sample is a duplicate, as the answer key says.
- **Duplicates are the same result, not the same row.** Same member, test, collection time, result and unit is one result even if the lab sent it again days later; the earliest report is kept, so the result is never visible later than it really was.
- **Never guess a unit from one row** (guide 6.3). A fasting glucose below 30 "mg/dL" is read as mmol/L only when most of that lab's results that month are below 30 (and there are at least 5). A single low value elsewhere is more likely a typing error (92 typed as 29); converting it would create a false 522 mg/dL.
- **The band just above 30** (decided 14 Oct 2026): in a lab-month that reports mmol/L, a glucose printed 30 to 45 "mg/dL" could be either unit (38 mg/dL, or 685 mg/dL written in mmol/L), so it is dropped as ambiguous.
- **An upper check on mmol/L** (decided 14 Oct 2026): a glucose stated in mmol/L above 40 (about 720 mg/dL) is really mg/dL with the wrong unit ("98 mmol/L" would become 1,766 mg/dL), so it is dropped as ambiguous.
- **Unit conversions:** HbA1c mmol/mol to % with the IFCC master equation; glucose mmol/L to mg/dL by 18.016.
- **Amended reports keep every version.** Rows sharing member, LOINC and collection time are versions of one sample; as of any time T, use the latest version available by T. Phase 5 must apply this rule; Phase 4's labels use the final version.
- **No look-ahead.** Whether a lab reported mmol/L in a month is only known once the month's results are in, so every glucose whose fate depends on that verdict (any "mg/dL" value up to 45) becomes usable then, not at its own release. Otherwise a prediction early in the month would use information from later in the month.
- **Versions in release order.** A wrong value that only becomes usable when its lab-month is in may by then already have been corrected; such a version could never have been seen, so it is dropped. Kept versions therefore always become available in the order they were released.
- **Untrusted versions are dropped.** If two versions of one result were released together, or an amendment arrived before the report it corrects, nobody can say which value is right, so none is used.
- **Censored values** ("<5") get their own drop reason for now; parsing them needs a flag column, which waits for real samples.

## Questions to test yourself
1. Why must duplicates be checked before the result-text rules?
2. Why keep the earliest copy of a resent result rather than the latest?
3. Why is one glucose of 29 "mg/dL" dropped while a whole month of such values from one lab is converted?
4. What is 48 mmol/mol in %, and why does that number matter?
5. How does the versions rule let a prediction see the original value before an amendment but only the corrected value after it?
6. Why does a converted glucose become usable only once its lab-month's results are in?
