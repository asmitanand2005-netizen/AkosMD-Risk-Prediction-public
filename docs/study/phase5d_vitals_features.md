# Study notes: step 5d, the vitals features

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/features/vitals.py` | The 24 vitals features of design sections 4 and 5: kiosk BP, pulse, visits and anthropometry, and home BP from device sessions |
| `configs/features.yaml` | Their 24 catalogue entries; the home thresholds (135/85) and the morning and evening hours sit in each entry's `thresholds` |
| `src/akosmd_risk/labels/bp.py` | `home_sessions` now also returns `start_time`, the session's first reading, which the morning and evening feature needs; the labels do not read it |
| `tests/features/test_vitals_features.py` | Hand-built members per feature, several members together, and both cohorts of the adapted export |
| `scripts/plant_asof_bugs.py` | 35 more planted bugs, in the vitals features (17 of them added after the independent review: window bounds, the index tie rule, null entry mode, sync order and session timing) |

## The features
| Feature | Tasks | In one line |
|---|---|---|
| `kiosk_sbp_last`, `kiosk_dbp_last` | diabetes | The last kiosk reading in 365 days |
| `kiosk_visits_n` | both | Distinct kiosk visit moments in 365 days (a weight-only visit counts) |
| `kiosk_bmi_last` | both | Last weight in 365 days over the squared median of all visible heights |
| `kiosk_weight_change_365` | both | Last minus first weight, at least 180 days apart |
| `kiosk_sbp_index`, `kiosk_dbp_index` | hypertension | The last reading visible at T by the cohort's tie rule; with no gap, the index reading |
| `kiosk_sbp_mean_90`, `kiosk_dbp_mean_90` | hypertension | Mean of kiosk readings in 90 days |
| `kiosk_sbp_max_365`, `kiosk_sbp_sd_365`, `kiosk_sbp_slope_year` | hypertension | Highest, spread (3 readings) and slope per year (3 readings over 90 days) |
| `kiosk_days_since_prev` | hypertension | Days from the previous visit to the index reading |
| `kiosk_pulse_last` | hypertension | Last kiosk pulse |
| `home_has_data_90` | hypertension | Any device session in 90 days |
| `home_sessions_n_30`, `home_days_measured_30` | hypertension | Device sessions, and Indian days with one, in 30 days |
| `home_sbp_mean_30`, `home_dbp_mean_30`, `home_sbp_sd_30`, `home_share_high_30` | hypertension | From session means, with at least 3 sessions |
| `home_morning_evening_sbp_90` | hypertension | Mean morning minus mean evening systolic, at least 2 sessions of each |
| `home_days_since_last` | hypertension | Days from the last device session to T |
| `home_manual_share_90` | hypertension | Share of home readings typed in |

## Key ideas
- **Kiosk and home are never pooled.** Home readings run lower and have their own thresholds (135/85, not 140/90), so a mean of both would mean nothing (guide 5.4, 9.4).
- **Sessions are built after filtering.** A sitting that straddles T keeps only its visible readings; a session never spans T.
- **Device and manual are kept apart.** Home BP features use device sessions only. Typed-in readings get their own feature, the manual share, because they are less trustworthy (F7).
- **The index reading has one rule.** `kiosk_sbp_index` uses `latest_synced`, the same tie rule as the cohort, so with no gap it equals the cohort's own index reading; the integration test checks exactly that.
- **A session belongs to its first reading.** Its day and its part of the day (morning 04:00 to 10:59, evening 17:00 to 23:59, Indian time) come from when the sitting began, so a session from 10:59:30 to 11:00:20 is a morning session.
- **Height is steadied.** Height is often blank or noisy at kiosks, so BMI divides by the median of every visible height, not the last one.
- **Extreme slopes are expected.** Three readings only 90 days apart make a short span, and short spans magnify both real changes (often the fall after treatment starts, since the cohort is selected as controlled at T) and reading noise, so slopes of more than 100 mmHg per year appear in the seed-42 report. Phase 6 models must cope with them, and Phase 7 checks whether the feature helps.
- **The median slope is negative.** The hypertension cohort is chosen at a moment when the index reading is below 140/90. Earlier readings include the higher ones from before treatment worked, and a member picked on a low reading tends to have higher readings around it by chance (regression to the mean), so most slopes fall towards T.
- **A visit is a moment, not a sitting.** `kiosk_visits_n` counts distinct kiosk event times, as signed off ("distinct kiosk visit times"). The synthetic confirmation visit takes two readings 2 to 10 minutes apart, so it counts as two visits, and `kiosk_days_since_prev` can then be a matter of minutes. Merging readings a short time apart into one visit is an open choice for you.
- **Each entry names its measure.** A kiosk entry's `concept` is the vital measure it reads (sbp, dbp, pulse, weight_kg), and the code takes the measure from the entry. `kiosk_bmi_last` (weight and height), `kiosk_visits_n` and `kiosk_days_since_prev` (visits of any measure) read several, so they have no `concept`.
- **A crash the tests found.** `kiosk_days_since_prev` failed for a member with no kiosk BP reading at all; the several-members test exposed it, and the function now returns a missing value.

## Questions to test yourself
1. Why must kiosk and home readings never be averaged together?
2. Why build home sessions only after removing readings not yet visible at T?
3. Why does `kiosk_sbp_index` use the latest synced reading, while `kiosk_sbp_last` uses the latest taken?
4. Why is `home_has_data_90` a feature at all, and what could a model wrongly learn from it?
5. Why take a session's part of the day from its first reading?
6. Why is BMI built from the median height rather than the last height?
7. Why is the median kiosk systolic slope negative in a cohort selected as controlled at T?
