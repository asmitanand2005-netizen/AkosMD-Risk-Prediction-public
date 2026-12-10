# Phase 5 design: as-of features

**Signed off on 15 Oct 2026 by the user (clinician stand-in): every recommendation of F1 to F14 accepted.**

Step 5a. Written before any code, **for your review**: nothing in steps 5b to 5f is built until you have decided the questions in section 10. It covers the feature list for both tasks, the rules that keep every feature free of future information, and the tests that prove it (the Phase 5 check, CLAUDE.md: "changing any data after the prediction date leaves features identical"). Every rule says where it comes from: the guide (Parts 5, 6, 8, 9, 12, 13), the Phase 4 design (`phase4_labels.md`, cited as "labels design"), the Phase 2 or Phase 3 design, or DECISIONS.md. Revised after an independent review and a second agent's judgement of each finding (DECISIONS.md).

## How to read this design

- A **feature** is one number (or a missing value) per index date, describing the member using only what AkosMD could see at the index time T. The model in Phase 6 learns the label from these numbers.
- **Rule parameters are typed here** (windows in days, thresholds). No number measured on data is typed here; where a statement leans on data or on a generator setting, it names the setting or the report that prints it.
- **Decisions** F1 to F14 are in one table (section 10), each with a recommendation. The lists in sections 4 to 6 are written with the recommended options.

## 1. The rule every feature obeys

1. **Visible at T.** A feature reads only canonical rows with `available_time` at or before T (CLAUDE.md, two-timestamp rule; guide 5.1). The bound is inclusive: the hypertension index kiosk reading, whose `available_time` is T itself, is visible (labels design 4.2).
2. **In the window.** Within the visible rows, a feature with a window of W days reads rows with `event_time` in [T minus W days, T]: at or after the window's start and at or before T (F3). This is the convention of the labels (D7's [T minus 180 days, T], D16's [T minus 90 days, T]) and of guide 5.5.
3. **Lab results at the version visible at T.** Rows sharing member, LOINC and `event_time` are versions of one sample; as of T a feature uses only the version with the latest `available_time` at or before T, and counts the sample once (Phase 3 design, labs rule 8: "Phase 5's as-of engine must apply the versions rule, with its own test"; guide 6.7).
4. **Home sessions from visible readings.** Home BP features use sessions (readings within 2 minutes of a session's first reading), built with the shared helper `src/akosmd_risk/labels/bp.py` from readings visible at T, so no session spans T (labels design 4.3). Sessions are built after the window cut, as the labels' are: a sitting that straddles the window's start keeps only its readings inside and is regrouped from them (stated 21 Oct 2026 after outside review 4; a test pins it).
5. **Canonical tables only.** Never `data/raw/`, the hidden truth or the adapter's row log (labels design section 2). The adapter's notes (late upload, converted unit, assumed mmol) are therefore not features.
6. **From a cohort file, only the allow-list.** The feature engine takes only (`member_id`, `index_time`) pairs; the label is joined afterwards, so scoring a new member uses exactly the same code (guide 19.3; F1; `src/akosmd_risk/labels/banned.py`). Anything with the same meaning as a cohort column (age at T, the index systolic) is computed afresh from canonical tables.
7. **Nothing from `left_at`.** Leaving is future information and is never read. `members` is a snapshot taken at the extract and has no timestamps: sex and family history are assumed known from joining (a question for AkosMD, section 9).
8. **Indian calendar.** Any day, hour or month (days measured, morning or evening, calendar blocks) is taken in Asia/Kolkata (labels design section 2).
9. **A gap, optional.** The engine takes a gap of G days (default 0): features are then computed as of T minus G days. Phase 7 reruns with 30 and 90 days (guide 12.5; labels design section 1).
10. **No labels before the split.** Phase 5's reports and completeness tables never read labels: until step 6a locks the test set, looking at how features relate to the outcome would leak the test set into design choices (guide 12.2). Single-feature checks such as AUROC stay in Phase 7.

## 2. Missing values

- A feature with no qualifying rows, or fewer than its minimum points or minimum span, is **missing** (not zero), and has a companion `_missing` indicator (0 or 1) (guide 13.3, 13.6). Imputation is fitted inside cross-validation in Phase 6, never here.
- Counts (number of tests, visits, dispensings) are 0, not missing, when nothing happened: zero is a real count. A count is shorter for a member observable for less than its window; `demo_observable_days` lets the model see that.
- Family history recorded as null means "not recorded", which is not "No" (DECISIONS.md, Phase 1): it is missing with an indicator (F4).
- Missingness is informative: a member who is never tested looks different from one tested often (guide 9.6, 12.6). The indicators keep that visible, and Phase 7 checks the model does not mostly learn who gets tested.
- Some indicators are mostly a clock (outside review 4, 21 Oct 2026). `lab_days_between_glucose_tests_missing` is 1 whenever a member has no earlier glucose test yet, as at a first check-up: it is missing for about 48% of diabetes index dates at seed 42 (`docs/study/features_report.md`). It largely repeats `demo_observable_days`, and the start of the data truncates it in real data too. Under the member and time split (step 6a) training years will have far more missing values than test years, so 6a and 7c report its missing share per split period.

## 3. Windows and trends

| Family | Window | Why |
|---|---|---|
| Labs, diagnoses | 730 days | Check-ups are yearly; two years catch two results and a trend (guide 3.1, 4.6; labels design section 1 placeholder) |
| Kiosk BP, anthropometry | 365 days, plus a 90-day mean for hypertension | Diabetes: a yearly picture. Hypertension: the at-risk check (D16) uses the same 90 days |
| Home BP | 30 and 90 days | Guide 9.4's windows; 7 days is too short for weekly measurers |
| Prescriptions | 180 and 365 days | 180 is D7's "on treatment"; 365 for exposure counts |
| History flags and days-since | all visible rows | Flags and days-since keep their meaning whatever the history length |

These replace the labels design's placeholders (730 days for diabetes, 365 for hypertension) by a window per family (F2). **Trends** need both enough points and enough time between the first and last (F5): a slope from two results a few days apart (a repeat test) would be extreme. Lab slopes and the FPG standard deviation need a span of at least 180 days, kiosk slopes 90 days, and the weight change 180 days. Every slope is per year. Every window, minimum number of points and minimum span lives in the feature catalogue (section 8), not in code.

## 4. Diabetes features (index date: an annual check-up; T is the release of its last result)

The check-up's own results are visible at T by construction (labels design 3.1), so the "last" lab values are usually that day's values. The cohort has already excluded anyone with a diabetic-range result in the last 455 days (D3), so lab features describe members below the diabetic range: this is intended, and it means the model predicts progression, not detection.

| Feature | Definition | Window | Why (source) |
|---|---|---|---|
| `demo_age` | whole years on the Indian calendar day of T | | Risk rises with age (guide 13.1) |
| `demo_male` | sex; missing when sex is not recorded (21 Oct 2026) | | |
| `demo_fam_hx_diabetes` (+ missing) | from `members` | | Strong risk factor (guide 13.1) |
| `demo_observable_days` | T minus the later of `enrolled_at` and the data start (`configs/labels.yaml`) | | How much history the programme can see; counts are shorter when it is short |
| `lab_hba1c_last` | HbA1c of the last visible sample | 730 | Strongest single predictor (guide 13.2) |
| `lab_hba1c_slope_year` | least-squares slope, % per year; at least 2 samples spanning at least 180 days | 730 | Progression (guide 13.2) |
| `lab_hba1c_max` | highest visible HbA1c | 730 | |
| `lab_fpg_last`, `lab_fpg_slope_year`, `lab_fpg_max` | as for HbA1c, mg/dL | 730 | |
| `lab_fpg_sd` | standard deviation; at least 3 samples spanning at least 180 days | 730 | Glycaemic variability (guide 13.1) |
| `lab_prediabetic_last` | on the last sampling day with a glucose test: HbA1c 5.7 to 6.4 or FPG 100 to 125 (inclusive); either in range counts | 730 | ADA range; the highest-risk group (inputs item 3b) |
| `lab_diabetic_ever` | any visible diabetic-range result at any time (by D3, older than 455 days) | all | An unconfirmed old abnormal result (the B1 cases of step 4b) |
| `lab_glucose_tests_n` | HbA1c and FPG samples collected before the index sampling day (Indian calendar), the same anchor as `lab_days_between_glucose_tests`; 0 when none (revised 22 Oct 2026, C2: the index check-up's own tests mostly measured the lab package, which varies by employer) | 730 | Earlier testing intensity; a suspicion signal (F6) |
| `lab_days_between_glucose_tests` | days from the last HbA1c or FPG sample collected before the index sampling day (Indian calendar) to that day; missing if none | all | Testing pattern (guide 13.4); a suspicion signal (F6). Measured to the sampling day, not to T, because T is that day's reporting time, which reflects the lab, not the member |
| `lab_egfr_last` | CKD-EPI 2021 (no race term) from the last creatinine, with age at that sample's `event_time` and sex; missing when sex is not recorded (21 Oct 2026) | 730 | Kidney function (guide 6.6) |
| `lab_chol_last` | last total cholesterol | 730 | Cardiometabolic profile |
| `kiosk_bmi_last` | last kiosk weight over the median of visible kiosk heights squared | 365 (height: all) | Strong risk factor; the median steadies height, which is often blank and noisy (guide 13.5) |
| `kiosk_weight_change_365` | last weight minus the first in the window; first and last at least 180 days apart | 365 | Weight gain (guide 9.4) |
| `kiosk_sbp_last`, `kiosk_dbp_last` | last kiosk reading (systolic and diastolic sharing one moment) | 365 | Hypertension is a diabetes risk factor |
| `kiosk_visits_n` | kiosk visits: readings within 10 minutes of a visit's first reading are one visit (a recheck), grouped like home sessions (revised 22 Oct 2026; the minutes are in the catalogue's thresholds) | 365 | Engagement |
| `rx_bp_treated` | any dispensing with a C02, C03, C07, C08 or C09 component (D7's list, multi-use classes included) | 180 | Comorbidity |
| `rx_statin` | any dispensing of drug class `statin` | 365 | Cardiometabolic profile |
| `rx_glucose_raising_n` | dispensings of the glucose-raising classes (F12) | 365 | Drugs that raise glucose (guide 8.5); see trap 8 |
| `rx_classes_n` | distinct drug classes dispensed; A10, strips and products with no class removed first | 365 | Polypharmacy |
| `dx_prediabetes` | any R73 code, entered or inferred (the adapter infers R73.9 from "raised sugars" and "prediabetes") | 730 | A pre-diagnosis signal (inputs item 3b); a suspicion signal (F6) |
| `dx_hypertension` | an I10 to I13 code (`hypertension_include`) or hypertension text (`htn_known`) | all | Comorbidity |
| `dx_pcos` | E28.2 | all | Risk factor (guide 13.1) |
| `dx_gdm_history` | gestational diabetes mention (`diabetes_gestational` codes or the `dm_gestational` text group, as fixed under F14) with `event_time` before T minus 365 days | all | D14: a history feature (the exact complement of D14's exclusion) |
| `dx_steroid_dm_history` | steroid-induced mention with `event_time` before T minus 365 days | all | D14 |
| `dx_consults_n` | distinct teleconsult times | 365 | Engagement |

**Banned for diabetes:** every A10 drug and glucometer strips (guide 8.6; labels design 3.2), removed from the prescriptions before any feature is computed, so classes and counts never include them. The cohort excludes members with any of these by T, so they are constant here anyway. A test fails if an A10 or strip feature exists for diabetes (guide 8.6).

## 5. Hypertension features (index date: a kiosk reading of a controlled, treated member; T is its sync time)

The cohort requires BP below 140/90 at T and over the last 90 days (D16), so BP features describe members near or below the threshold: noisy single readings there regress upwards (labels design 4.1). The index reading itself is a feature (F11).

| Feature | Definition | Window | Why (source) |
|---|---|---|---|
| `demo_age`, `demo_male`, `demo_fam_hx_hypertension` (+ missing), `demo_observable_days` | as for diabetes | | |
| `kiosk_sbp_index`, `kiosk_dbp_index` | the last kiosk reading visible at the as-of time (latest `available_time`, then latest `event_time`); with no gap this is the index reading | | How close to 140/90 the member is now; the cohort uses the same tie rule (section 11, step 5b) |
| `kiosk_sbp_mean_90`, `kiosk_dbp_mean_90` | mean of kiosk readings | 90 | The quantity of D16's check (b), as a number |
| `kiosk_sbp_max_365` | highest kiosk systolic | 365 | |
| `kiosk_sbp_sd_365` | standard deviation; at least 3 readings | 365 | Variability predicts loss of control |
| `kiosk_sbp_slope_year` | least-squares slope, mmHg per year, through visit means (a visit as for `kiosk_visits_n`, timed at its first reading); at least 3 visits spanning at least 90 days (revised 22 Oct 2026: a recheck minutes after a high reading no longer swings it) | 365 | Trend |
| `kiosk_visits_n` | kiosk visits, as for diabetes (10 minutes) | 365 | Follow-up intensity; see trap 8 |
| `kiosk_days_since_prev` | days from the previous kiosk visit (timed at its first reading) to the index reading's `event_time`; the index reading's own visit is not a previous visit (revised 22 Oct 2026) | all | Follow-up gap |
| `kiosk_pulse_last` | pulse of the last kiosk reading | 365 | |
| `kiosk_bmi_last`, `kiosk_weight_change_365` | as for diabetes | 365 | |
| `home_has_data_90` | any device home session visible in 90 days | 90 | Separates "no cuff" from "normal home BP" (F8) |
| `home_sessions_n_30`, `home_days_measured_30` | device sessions; Indian calendar days with a session | 30 | Frequency is part of the signal (guide 9.6); see trap 8 |
| `home_sbp_mean_30`, `home_dbp_mean_30` | mean of session means; at least 3 sessions | 30 | Home thresholds are lower (135/85); never pooled with kiosk values (guide 5.4, 9.4) |
| `home_sbp_sd_30` | standard deviation of session means; at least 3 sessions | 30 | |
| `home_share_high_30` | share of sessions at 135/85 or more; at least 3 sessions | 30 | Guide 9.4 |
| `home_morning_evening_sbp_90` | mean morning minus mean evening session systolic; morning 04:00 to 10:59, evening 17:00 to 23:59, Asia/Kolkata, by the session's first reading; at least 2 of each | 90 | Morning surge (guide 9.4); see trap 8 |
| `home_days_since_last` | days from the last device session to T | all | Engagement; see trap 8 |
| `home_manual_share_90` | share of home readings typed in; missing when there are none | 90 | Manual entries are less trustworthy (guide 9.2); kept apart (F7) |
| `rx_bp_classes_180` | distinct BP drug classes dispensed (D7's list) | 180 | Treatment intensity (guide 8.3) |
| `rx_bp_days_since_last` | days from the last BP dispensing to T | all | Refill gaps (design 6.3); a continuity proxy, since days of supply are unknown (F9); see trap 8 |
| `rx_bp_blocks_dispensed_180` | number of the six 30-day blocks before T with a BP dispensing | 180 | Refill regularity (F9) |
| `rx_bp_new_start_180` | no BP dispensing in the 181 to 360 days before T | 360 | Treatment just started; a treatment signal (F6) |
| `rx_bp_class_added_180` | a BP class dispensed in the last 180 days that was not dispensed in the 181 to 360 days before; missing when there was no BP dispensing then | 360 | Treatment just intensified; a treatment signal (F6). Uses only dispensings at or before T (guide 8.6 bans only escalation after T) |
| `rx_statin` | as for diabetes | 365 | |
| `rx_nsaid_n` | dispensings of class `nsaid` | 365 | NSAIDs raise BP (guide 8.5) |
| `rx_glucose_lowering` | any A10 dispensing | 365 | Diabetes as a comorbidity; allowed for this task (guide 8.6 bans A10 only for diabetes) |
| `lab_hba1c_last`, `lab_egfr_last`, `lab_chol_last` | as for diabetes | 730 | Comorbidity; same-day check-up labs are not yet released at T (labels design 4.2) |
| `dx_diabetes` | a diabetes code (`diabetes_any`) or text of any diabetes type (`dm_known`, `dm_mention`, `dm_type1`, `dm_gestational`, `dm_steroid`): "any diabetes" (revised 22 Oct 2026, the user's decision) | all | Comorbidity |
| `dx_consults_n` | as for diabetes | 365 | |

## 6. What is not a feature, and why

| Left out | Why |
|---|---|
| Any column of a cohort or label file except member, index time and label | Allow-list (F1, `banned.py`) |
| `corporate_client`, `city` | Client and place proxies; used for held-out-client validation and subgroups (guide 12.1, 13.9, 20.3; schema) (F10) |
| `lab_partner`, the raw test name | Lab metadata, used for bias checks only (guide 6.9) |
| Adapter notes (late upload, converted unit) | Not in canonical tables (rule 5) |
| Days of supply, proportion of days covered | Pack sizes are unknown in the data (Phase 3 design); a question for AkosMD (F9) |
| Triglycerides, HDL, LDL, ALT, AST, urine albumin, waist, lifestyle, symptoms | Not in the canonical schema; a Phase 1 contract change if AkosMD has them |
| Camera vitals, home glucose, wearables | No such tables; guide 10.5 bans camera glucose estimates in any case |
| Teleconsult prescriptions | None in the export: every prescription row is an e-pharmacy order. A feature for them waits until real data has them |

**Considered, not in version 1** (no decision needed; each can be added later through the catalogue):

| Candidate | Why not now |
|---|---|
| Pulse pressure, mean arterial pressure (guide 13.5) | Linear in systolic and diastolic, which are already features |
| Asian BMI categories (guide 13.5) | Reporting only; BMI itself is the feature |
| Partial IDRS (guide 13.5) | Without waist and activity it repeats age and family history |
| Kiosk minus home difference (guide 9.5) | Needs a kiosk and a home reading within 14 days; sparse |
| Time since first BP treatment or hypertension diagnosis (guide 8.3) | Cut short by the data start for long-standing members |
| Missed check-ups (guide 13.1), e-pharmacy capture share (guide 8.4) | Need the check-up schedule and outside purchases, which the data do not record |

## 7. Synthetic-data caveats for specific features (trap 8, in detail)

These features carry a signal (or none) because of how the generator was built; a result for them on synthetic data says little about real members. Phase 7 reads every result with this table beside it (CLAUDE.md rule 5).

| Feature | What drives it in the generator (setting in `configs/synthetic.yaml` or `synth/care.py`) |
|---|---|
| `rx_bp_days_since_last`, `rx_bp_blocks_dispensed_180`, `home_sessions_n_30`, `home_days_measured_30`, `home_days_since_last` | One hidden lapse state: lapsed members stop refilling and measure less at home (`lapse_engagement`), and their BP drifts up (Phase 2 design 7a) |
| `home_morning_evening_sbp_90` | A fixed home offset, lower in the evening than the morning (`home_offset`), the same for everyone before noise |
| `kiosk_visits_n` | Diagnosed members' kiosk follow-ups every few months (`htn_followup_kiosk_months`) |
| `rx_bp_class_added_180` | A second BP class follows a high kiosk systolic (`intensify_bp_sbp`) |
| `lab_egfr_last` | Creatinine depends on sex only (`synth/care.py`), so eGFR is an age and sex proxy |
| `lab_chol_last` | Cholesterol depends on age only (`synth/care.py`) |
| `rx_statin`, `rx_nsaid_n` | No effect on the body (Phase 2 design) |
| `rx_glucose_raising_n` | Glucose-raising medicines have no glucose effect (Phase 2 design section 8); since step 5e (F12) steroids are ordered after some acute consults, still without an effect; antipsychotics are never ordered |
| `kiosk_bmi_last` | The measured BMI ratio falls short of its target because single-test false positives dilute it; the true effect is inside the target (DECISIONS.md, 21 Oct 2026) |

## 8. The feature catalogue and the engine

- **One catalogue.** `configs/features.yaml` holds every feature once (guide 13.2): name, task(s), family, source table, concept (LOINC; drug class names from `drugs.classify`, never raw ATC prefixes except D7's signed-off list; ICD lists and text groups from `configs/labels.yaml` and `configs/label_texts.yaml`; vital measure), aggregation, window in days, minimum points, minimum span in days, unit, clinical rationale, leakage notes, `reviewed_by` (you, as clinician stand-in, guide 13.9), and a `catalogue_version`. A test checks the catalogue and the code agree, and that each feature is in this design.
- **Drug classes, not prefixes.** Selecting by ATC prefix would undo the class fixes already made: N05A also matches lithium, M01A also matches glucosamine and diacerein (DECISIONS.md, 13 Oct 2026; `configs/atc_classes.csv`).
- **One engine.** `src/akosmd_risk/features/` computes the catalogue for a list of (member, index time) pairs from the canonical tables. A readable pandas engine; guide 13.3's separate fast engine is not needed at this size (F13). Each run logs a hash of the catalogue and its version (guide 14.11).
- **Shared helpers.** Lab versions at T, kiosk and home readings, sessions (`labels/bp.py`) and the code and drug lists are reused, not rewritten.
- **A completeness table.** Every run writes, per feature, the share missing and its distribution (guide 11.5), from code, without labels (rule 10). The step 5b report also prints the number of features per task from the catalogue.

## 9. Known traps

1. **Event time instead of available time.** Guide 9.4's home BP code filters on reading time, but some home readings upload days late (the care layer's upload delays, `synth/care.py`). Every filter here uses `available_time`.
2. **Lab versions inflating counts.** An amended sample has two rows with the same `event_time`; counts and "last" use one version per sample.
3. **Month-held glucose.** A glucose labelled mg/dL up to 45 becomes visible only when its lab-month is complete; features see it then, not at collection.
4. **Suspicion and treatment leakage** (guide 12.1, 7.8). Testing counts and gaps, R73 consults and treatment starts or additions follow a doctor's suspicion or a high reading. They are allowed (visible at T, and a care team would know them), and Phase 7 also evaluates a variant without them (F6).
5. **Cuff ownership.** Diagnosed members own cuffs far more often; a model may learn "has a cuff" rather than "losing control" (labels design 4.4). `home_has_data_90` makes it explicit, and Phase 7 runs a no-home-features variant (guide 9.6) (F8).
6. **Calendar and client proxies.** The diabetes label rate falls with index year (step 4d report); `demo_observable_days` can act as a clock, and on real data enrolment dates may cluster by employer. Phase 7 checks performance by period and by held-out client.
7. **The simulator makes some features too good.** HbA1c alone separates synthetic cases very well (Phase 2 design, section 5); guide 12.5's "single feature AUROC above 0.85" check will fire on it. That is a property of the simulator, recorded, not hidden; Phase 7 investigates it (rule 5).
8. **Features driven by generator settings.** See section 7.
9. **The extract snapshot.** `members` is taken at the extract: if AkosMD overwrites sex or family history after joining, the value seen here may postdate T (section 1 rule 7; a question for AkosMD).

**Questions for AkosMD from step 5a:** are sex and family history overwritten after joining, or kept as first recorded? What pack sizes do e-pharmacy products have (for days of supply)? Are teleconsult prescriptions exported?

## 10. Decisions for you

| # | Question | Recommendation | Other options |
|---|---|---|---|
| F1 | How does Phase 5 keep label-table columns out of the features? | The engine takes only (`member_id`, `index_time`); the label is joined after; a test checks it. `banned.py` documents why the rest is excluded (the wording from step 4e) | Ban column names (clashes with real features such as age at T) |
| F2 | Windows | One window per family (section 3) | One lookback per task (730 diabetes, 365 hypertension), the labels design placeholders |
| F3 | Window bound | Closed: `event_time` in [T minus W, T], `available_time` at or before T, matching D7, D16 and guide 5.5 | Open, (T minus W, T], as in guide 9.4 and 13.3 (then section 5's link to D16 needs rewording) |
| F4 | Missing values | Missing plus a `_missing` indicator; counts are 0; null family history is missing; imputation in Phase 6 | Impute here; treat null family history as No |
| F5 | Trends | Slopes need a minimum span: 180 days for labs and the FPG standard deviation, 90 for kiosk, 180 for the weight change; every slope per year | Points only, no span (two repeat tests days apart give extreme slopes) |
| F6 | Suspicion and treatment signals (`lab_glucose_tests_n`, `lab_days_between_glucose_tests`, `dx_prediabetes`, `rx_bp_new_start_180`, `rx_bp_class_added_180`) | Include them; Phase 7 also evaluates the model without them (guide 7.8) | Exclude them from version 1 |
| F7 | Manual home entries | Home BP features from device readings only, plus `home_manual_share_90` | Include manual readings in the means; drop them entirely |
| F8 | Home-cuff presence (hypertension) | Include `home_has_data_90`; Phase 7 runs a no-home-features variant (guide 9.6) | Exclude home features from version 1 |
| F9 | Medication continuity without pack sizes | Proxies: days since the last BP dispensing, 30-day blocks with a dispensing; ask AkosMD for pack sizes | Wait for pack sizes before any continuity feature |
| F10 | Client, city, lab partner | Not features; stratification and validation only | Include as features |
| F11 | The hypertension index reading | A feature, computed afresh as the last kiosk reading visible at the as-of time, with the tie rule of section 5 shared with the cohort | Leave it out; start from readings before T |
| F12 | Which drug classes count as glucose-raising (clinical sign-off) | Guide 8.5's classes (`thiazide`, `beta_blocker`, `systemic_glucocorticoid`, `antipsychotic`) plus `thiazide_like` and `calcineurin_inhibitor` (a clinical addition beyond guide 8.5). And in step 5e, add steroid orders to the generator without a glucose effect, as DECISIONS.md (13 Oct 2026) planned, so the code path is exercised | Guide 8.5's classes only; skip the generator change (the feature stays zero on synthetic data) |
| F13 | Engine | One readable engine; no separate fast engine in version 1 | Reference and fast engines with a parity test (guide 13.3) |
| F14 | A flaw in a signed-off Phase 4 text group: `dm_gestational` matches "H/o gestational hypertension", so gestational hypertension excludes as gestational diabetes (D14) and would set `dx_gdm_history` | A small separate fix PR on main before step 5f: `dm_gestational` requires a diabetes word in the same clause ("gestational" with "diabetes", "DM" or "sugar"), plus "GDM"; tests for "H/o gestational hypertension", "gestational HTN", "GDM in last pregnancy" and "gestational diabetes and hypertension"; no synthetic number changes | A hypertension look-alike block on the group (wrongly drops "gestational diabetes and hypertension") |

**Size.** Section 4 lists about 30 diabetes features and section 5 about 35 hypertension features, before the `_missing` indicators, which also count as candidate predictors. Guide 3.2 asks for 10 to 20 events per candidate predictor; the step 4d report gives the events per task at 20,000 members, and the member count you choose (DECISIONS.md, 14 Oct 2026) sets how many features Phase 6 can support. Logistic regression in Phase 6 may use a smaller core set; that choice belongs to step 6c.

## 11. Steps after your review

| Step | Content | Its check |
|---|---|---|
| 5b | The as-of engine: visible rows, closed windows, lab versions at T, sessions, the gap, minimum points and span, missing indicators, the catalogue loader; input only (member, index time); the shared tie rule for the hypertension index reading, applied in the cohort code too, with a test that (member, index time) is unique | A row released one second after T is excluded (guide 5.5); an amended result is seen at its version at T (the Phase 3 design's own test, which the change-the-future test cannot replace); planted bugs |
| 5c | Lab features | Hand-built members per feature; eGFR checked on worked examples |
| 5d | Vitals features (kiosk, home, anthropometry) | Hand-built members; sessions from the shared helper; device and manual kept apart; morning and evening windows |
| 5e | Medication features by drug class; the banned-drug test (guide 8.6); F12's generator change | A test fails if an A10 or strip feature exists for diabetes, or if a drug is selected by raw prefix |
| 5f | Demographics, diagnoses and history; the change-the-future test, which is the Phase 5 check | See below |

**The change-the-future test (step 5f), built on step 4e's lessons** (`tests/labels/test_leakage.py`, DECISIONS.md):
- Two comparisons, both one way from full to cut: the original data, and a future version with worst-case values, each against data with every row released after C removed.
- The future version changes **every value column a feature reads**: HbA1c, FPG, creatinine and cholesterol; systolic, diastolic, pulse, weight and height; home `entry_mode`; drug class and molecule; diagnosis codes and texts (including R73, E28.2, gestational and steroid texts).
- It adds, for every member, rows that **happened before C but were released after it**, in every family: lab amendments for every LOINC; a late-synced older kiosk reading (tests "last" and days-since); height-only kiosk rows; device and manual home readings within 2 minutes of a visible reading (a session that would span T); a dispensing of each class used, A10 included for hypertension; late diagnoses.
- `left_at` moves in the cut version only; every version passes `validate()`; features must be exactly equal, a missing value equal to a missing value; runs with no gap and with a gap; index times exactly at a row's `available_time` and one second before.
- **Planted bugs it must catch**, kept as a runnable list like `scripts/plant_leakage_bugs.py`: an `event_time` filter in each family; the window applied to `available_time`; sessions built from all readings then filtered; "last" chosen by `available_time`; days-since measured to the extract or to today; reading `left_at`; A10 kept in `rx_classes_n`; lithium counted as an antipsychotic; the gap ignored; reading a cohort column outside the allow-list. A versions mistake is caught by step 5b's own test, not by this one. As built (step 5f, 22 Oct 2026): a bug that changes what a feature reads before C changes the full and the cut data alike, so no cut comparison can see it; the time leaks are in `scripts/plant_future_bugs.py`, and the rest of this list (A10 kept, lithium, "last" by release time, a cohort column, the window on `available_time`) is caught by the family tests and planted in `scripts/plant_asof_bugs.py`. Days-since measured to the configured extract date or to today is the same in both versions too, so the family days-since tests catch it (planted in `scripts/plant_asof_bugs.py`). `left_at`, which the cut does move, is blocked by the engine (`member_values` refuses it and `build_features` drops it); both guards are planted in `scripts/plant_asof_bugs.py`.
- A determinism test: the same inputs in a shuffled row order give identical features.

Each step follows the usual process: tests with the code, planted bugs, the integration test, an independent review and a second agent judging each suggestion.

## 12. Questions to test yourself

1. Why does a feature use `available_time` to decide what is visible, but `event_time` to decide which window a row falls in?
2. Why must counts of lab tests use one version per sample?
3. Why is a missing value not the same as zero, and why add a `_missing` indicator?
4. Why are A10 drugs banned for diabetes but allowed for hypertension?
5. What is a suspicion signal, and why evaluate the model without them in Phase 7?
6. Why can't the index reading's own values come from the cohort file, even though they are the same numbers?
7. Why measure the days between glucose tests to the index sampling day rather than to T?
8. Why must a slope have a minimum span as well as a minimum number of points?
9. Why select drugs by class rather than by ATC prefix?
10. Which features in section 7 would you distrust on synthetic data, and why?
