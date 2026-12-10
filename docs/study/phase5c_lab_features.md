# Study notes: step 5c, the lab features

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/features/labs.py` | The 13 lab features of design sections 4 and 5, each a small function registered under its catalogue name |
| `configs/features.yaml` | The 13 catalogue entries: LOINC code, window, minimum points and span, unit, rationale, leakage notes |
| `src/akosmd_risk/features/catalogue.py` | `register_families` imports the family modules. A test or a Phase 7 variant may pass a subset of the catalogue, but a calculator found neither in it nor in `configs/features.yaml` is still refused |
| `scripts/make_features.py` | Computes the features of both final cohorts and writes `docs/study/features_report.md`: the number of features per task and each feature's share missing and range, without reading labels |
| `tests/features/test_lab_features.py` | Hand-built members per feature, eGFR on worked examples, the catalogue against the code and the design, and both cohorts of the adapted export |
| `scripts/plant_asof_bugs.py` | Now also plants 21 lab-feature bugs and one more catalogue bug, 55 in all; every one is caught. The runner always checks the unbugged code first and stops if it fails |

## The features
| Feature | Tasks | In one line |
|---|---|---|
| `lab_hba1c_last`, `lab_fpg_last`, `lab_chol_last` | HbA1c and cholesterol: both; FPG: diabetes | The last sample collected in 730 days |
| `lab_hba1c_max`, `lab_fpg_max` | diabetes | The highest in 730 days |
| `lab_hba1c_slope_year`, `lab_fpg_slope_year` | diabetes | Least-squares slope per year; at least 2 samples 180 days apart |
| `lab_fpg_sd` | diabetes | Standard deviation; at least 3 samples spanning 180 days |
| `lab_prediabetic_last` | diabetes | On the last glucose sampling day (Indian calendar), HbA1c 5.7 up to 6.5 or FPG 100 up to 126 |
| `lab_diabetic_ever` | diabetes | Any visible result ever at or above 6.5% or 126 mg/dL |
| `lab_glucose_tests_n` | diabetes | HbA1c and FPG samples in 730 days |
| `lab_days_between_glucose_tests` | diabetes | Days from the previous glucose sampling day to the index sampling day |
| `lab_egfr_last` | both | CKD-EPI 2021 from the last creatinine, with the age on that sample's day |

## Key ideas
- **A slope is per year, by least squares.** Three HbA1c values 5.5, 5.9 and 6.1, half a year apart, give 0.6% per year: the line that best fits all three, not just first and last.
- **Range bounds come from one place.** The prediabetic range ends where the diabetic range starts, and the diabetic thresholds are read from `configs/labels.yaml`, the same numbers the labels use. A value of 125.9 mg/dL is prediabetic, 126 is diabetic.
- **The index sampling day, not T.** In the diabetes cohort T is when the last result of the check-up was released. Days between tests are counted to the day the blood was taken, so a slow lab does not change the feature.
- **Age at the sample, not at T.** eGFR is a property of the blood sample, so the age in the equation is the age on the day it was taken.
- **Indian days.** "The last sampling day" and "days between" use the Indian calendar. 03:00 and 06:00 on 29 Feb, Indian time, are one Indian day, though in UTC they fall on 28 Feb (21:30) and 29 Feb (00:30): any time before 05:30 Indian time is the previous day in UTC.
- **A known behaviour.** If one check-up's glucose tests are collected on two days, the days between tests is 1, the gap to the first of them. This follows the definition; it does not happen in the synthetic data, where the minimum is 157 days (`features_report.md`), so it is a question for real data.
- **Tests that test themselves.** A test once passed by luck: a result collected at T is released 30 hours later, so it was not visible, and the slope of the other two points happened to equal the expected one. The test now releases it at T. Planted bugs showed more weak spots: tests with one member cannot notice values handed to the wrong member, so one test now runs several members and index times together and compares each with its value computed alone.

## Questions to test yourself
1. Why is `lab_diabetic_ever` almost always about an old result in the diabetes cohort?
2. Why is `lab_glucose_tests_n` never missing, but `lab_hba1c_last` can be?
3. Why use age on the sample's day for eGFR, and what changes if you use age at T?
4. Why must the prediabetic upper bound be "below 126", not "up to 125"?
5. Why are HbA1c, eGFR and cholesterol hypertension features, but not FPG?
6. What does a slope of 0.6 %/year mean for a member at 5.9% today?
