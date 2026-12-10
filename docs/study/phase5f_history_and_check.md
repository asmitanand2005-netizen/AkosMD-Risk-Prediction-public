# Study notes: step 5f, demographics, diagnosis history and the Phase 5 check

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/features/history.py` | 12 features: 5 demographic (`demo_`) and 7 diagnosis (`dx_`) |
| `configs/features.yaml` | Their 12 catalogue entries; a diagnosis entry's `concept` names code lists of `configs/labels.yaml` and text groups of `configs/label_texts.yaml` |
| `tests/features/test_history_features.py` | Hand-built members per feature, and the sex and eGFR missing indicators together |
| `tests/features/test_change_the_future.py` | The Phase 5 check: features at or before a cut time ignore everything released after it |
| `scripts/plant_future_bugs.py` | 12 planted time leaks, all caught by the check |

## The features
| Feature | Tasks | In one line |
|---|---|---|
| `demo_age` | both | Whole years on the Indian calendar day of T |
| `demo_male` | both | 1 for M, 0 for F, missing when sex is not recorded |
| `demo_fam_hx_diabetes`, `demo_fam_hx_hypertension` | one each | 1 or 0 as recorded; missing when not recorded |
| `demo_observable_days` | both | Days from the later of joining and the data start to T |
| `dx_prediabetes` | diabetes | An R73 code in 730 days |
| `dx_hypertension` | diabetes | An I10 to I13 code or hypertension text, any time |
| `dx_pcos` | diabetes | An E28.2 code, any time |
| `dx_gdm_history`, `dx_steroid_dm_history` | diabetes | A gestational or steroid-induced diabetes mention more than 365 days before T |
| `dx_diabetes` | hypertension | A diabetes code or text, any time |
| `dx_consults_n` | both | Distinct teleconsult times in 365 days |

## Key ideas
- **One definition, shared with the labels.** A diagnosis feature names the labels' own code lists and text groups, and reads texts with the labels' reader, so "a hypertension diagnosis" means the same in a feature and in a label. A misspelt name fails loudly.
- **Null is not No.** A family history that was never recorded is missing, with an indicator, not 0 (F4). The adapter writes a nullable boolean; the code maps True to 1, False to 0 and leaves null missing.
- **Why sex has a missing indicator.** `lab_egfr_last` is missing both when there is no creatinine and when sex is not recorded. `demo_male_missing` beside it lets a model tell the two apart; a test builds one member of each kind and checks the pair of indicators.
- **The history flags complement D14.** D14 excludes a gestational or steroid-induced mention in the 365 days before T. The history feature takes exactly the older ones (with no gap), so a mention exactly 365 days before T is an exclusion, not history. A test pins the threshold to the labels' setting. The synthetic data has no such texts, so both flags are always 0 here (`features_report.md`); the hand-built tests exercise them.
- **Ages and spans run to the as-of time.** With a gap, T minus the gap is the as-of time, and age and observable days are measured to it.
- **The change-the-future test.** Pick a cut time C. Build every feature at as-of times at or before C twice: from the full data, and from the data with everything released after C removed. They must be identical, a missing value equal to a missing value. The full data is either the original or a "future" version that writes worst-case values into every row released after C and adds, for every member the check compares, rows that happened before C but were released one second after it: a lab sample and an amendment of every visible sample, a late-synced kiosk visit, a height-only kiosk row, home readings within 2 minutes of the last visible one (device and typed in), a late teleconsult prescription and a pharmacy dispensing just after C for every drug class, and every diagnosis code and text the features read. A leak hides exactly in those late rows: code that filters on `event_time` instead of `available_time` would see them.
- **The gap is tested by moving T, not C.** With a 15-day gap the index times are 15 days after the as-of times, so they fall after C; a calculator that ignored the gap would read rows released after C and fail.
- **Edge times.** As-of times sit exactly at C and one second before, and the late rows are released one second after C, so code that let in rows released even a second late would fail. The other slip, `<` for `<=`, reads less, not more: it changes the full and the cut versions alike, so this check cannot see it. The engine's own test pins it (a row released exactly at T is visible, `tests/features/test_asof.py`).
- **Guards against a vacuous pass.** A test checks that the future data changes every family's features 30 days after C, and another that the late rows reach every member the check compares. Without them, a version that changed nothing would pass.
- **What this check cannot catch.** A bug that changes what a feature reads before C changes the full and the cut versions alike: "last" chosen by release time, A10 kept in a count, lithium counted as an antipsychotic, the window applied to release time. Those are caught by the family tests and planted in `scripts/plant_asof_bugs.py`. A pharmacy dispensing is visible when it is delivered, so filtering dispensings by `event_time` leaks nothing.

## Questions to test yourself
1. Why is a never-recorded family history missing rather than 0? What would a model learn if it were 0?
2. A member with no recorded sex has a creatinine result. What are `lab_egfr_last`, its indicator and `demo_male_missing`? And for a man with no creatinine?
3. A gestational diabetes mention exactly 365 days before T: which of D14's exclusion and `dx_gdm_history` takes it, and why must they never both take it?
4. Why does a diagnosis feature name the labels' code lists and text groups instead of its own patterns?
5. In the change-the-future test, why add rows that happened before C but were released after it? Which bug would the test miss without them?
6. Why does the gap run move the index time after C instead of moving C?
7. Why can the check not catch "last chosen by release time"? Which test does?
8. What do the two guard tests protect against?
