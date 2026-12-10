# Data dictionary: canonical tables

This document describes the five canonical tables in `data/canonical/`. Every source adapter (synthetic now, real AkosMD exports later) must produce exactly these tables, and everything downstream (cohorts, labels, features, models) reads only these tables.

The contract lives in code, in `src/akosmd_risk/schema.py`. `validate(tables)` checks a set of tables against it and returns a list of problems; an empty list means the data is valid.

The tables of columns, units and limits below are **generated from `schema.py`** by `scripts/make_data_dictionary.py`. Do not edit text between the `BEGIN GENERATED` and `END GENERATED` markers by hand: change `schema.py` and rerun the script. A test fails if this document and the schema disagree.

## Rules that apply to every table

1. **Timestamps are timezone-aware UTC.** Sources use Indian Standard Time (UTC+05:30) or epoch milliseconds; the adapter converts. Example: a sample collected at 09:00 IST on 1 Feb 2023 is stored as `2023-02-01 03:30:00+00:00`. Mixing zones would make time comparisons wrong or crash them, so `validate()` rejects naive datetimes and any zone other than UTC.
2. **The two-timestamp rule.** Every clinical row has `event_time` (when it happened in the body) and `available_time` (when AkosMD's systems could first see it). Features "as of" a prediction time T may only use rows with `available_time <= T`. A row can never be available before it happened.
3. **Missing means null.** Never an empty string, `"NA"`, `"-"` or `0`. Text columns with blank text are rejected.
4. **Unknown is not No.** Optional true/false columns use the pandas `boolean` dtype, so a member whose family history was never recorded is null, not `False`.
5. **One standard unit per test or measure**, written as a UCUM unit string (for example `mg/dL`, `mm[Hg]`). The adapter converts (FPG in mmol/L becomes mg/dL) before data is canonical.
6. **Only clean values.** Physiologically impossible values (outside the limits below) are dropped by the adapter, with a reason recorded, and never reach the canonical tables.
7. **No extra columns.** Anything not listed here, such as raw IDs or the hidden `_truth` fields of the synthetic data, must not appear.
8. **Types.** Text columns are pandas `str` (or `object` holding only strings), numbers are any numeric dtype except bool, datetimes are `datetime64[..., UTC]`.

## members

<!-- BEGIN GENERATED: members -->
One row per member of the wellness programme.

Key (must be unique): `member_id`

| Column | Type | Required | Rule | Meaning |
|---|---|---|---|---|
| `member_id` | text | yes |  | Stable pseudonymous member ID. Joins every other table. |
| `birth_date` | datetime (UTC) | yes |  | Date of birth (midnight UTC). |
| `sex` | text | no | one of `F`, `M` | Sex as recorded at enrolment. Null when recorded as other or not recorded: the member is kept, and anything that needs sex (eGFR) is missing for them. |
| `corporate_client` | text | yes |  | Pseudonymous employer code. Used for held-out-client validation. |
| `city` | text | no |  | City of the member's workplace. |
| `fam_hx_diabetes` | true/false | no |  | Family history of diabetes. Null means not recorded, which is not the same as No. |
| `fam_hx_hypertension` | true/false | no |  | Family history of hypertension. Null means not recorded. |
| `enrolled_at` | datetime (UTC) | yes |  | When the member joined the programme. |
| `left_at` | datetime (UTC) | no |  | When the member left the programme (job change, contract end). Null while still enrolled. Needed so leaving is not mistaken for staying healthy. |
<!-- END GENERATED: members -->

No `event_time` or `available_time`: a member row describes the person, not an event. `birth_date` must be on or after 1 Jan 1900 and not after `enrolled_at`.

`left_at` is when the member left the programme, usually by changing jobs (Indian corporate attrition runs at about 12% to 18% a year: Aon all-India survey 17.7% in 2024; TCS and Infosys 12% to 14% in FY25). It stays null while they are enrolled, and cannot be before `enrolled_at`. Phase 4 uses it so that someone who left before the end of a prediction window is not counted as "stayed healthy" (guide 3.6).

**Rule for records around leaving:** a clinical event must not happen after `left_at` (`event_time <= left_at`), but its `available_time` may be later, because a report for a sample taken on the last working day can arrive after the member has left. Version 1 holds one membership spell per member; a member who leaves and rejoins is a known limitation (the guide's design uses a separate memberships table).

Raw source: `members.csv` (`mem_ref`, `dob` as dd/mm/yyyy, gender as Male/M/Female/F, `fam_hx_dm` / `fam_hx_htn` as Y/N/blank, `joined`).

## lab_results

<!-- BEGIN GENERATED: lab_results -->
One row per lab result, mapped to LOINC and converted to the standard unit for that code. Rows sharing member, LOINC and event_time are versions of one sample (an amended report): as of a time T, use the version with the latest available_time on or before T.

Key (must be unique): `member_id`, `loinc`, `event_time`, `available_time`

| Column | Type | Required | Rule | Meaning |
|---|---|---|---|---|
| `member_id` | text | yes |  | Member the sample came from. |
| `loinc` | text | yes | format `\d{1,7}-\d` | LOINC code of the test. Must be listed in the lab tests table below. |
| `test` | text | no |  | Test name exactly as the lab wrote it, kept for tracing. |
| `value` | number | yes |  | Numeric result in the standard unit for this LOINC code. |
| `unit` | text | yes |  | UCUM unit. Must equal the standard unit for this LOINC code. |
| `event_time` | datetime (UTC) | yes |  | When the sample was collected. |
| `available_time` | datetime (UTC) | yes |  | When the lab released the report to AkosMD; for a fasting glucose labelled mg/dL up to 45, when its lab-month's results were all in (its unit is judged per lab-month). |
| `lab_partner` | text | no |  | Lab partner that produced the result. Kept to check lab-level bias. |
<!-- END GENERATED: lab_results -->

| Timestamp | Meaning | Raw column (`lab_reports.csv`) |
|---|---|---|
| `event_time` | Sample collected | `collected_at` |
| `available_time` | Report released (a fasting glucose labelled mg/dL up to 45 waits for its lab-month: its unit is judged from the whole month) | `reported_at` |

A prediction made between collection and release must not see the result. Each `loinc` code must appear in the lab tests table below, and `value` must be in that code's standard unit and inside its limits.

## vitals

<!-- BEGIN GENERATED: vitals -->
One row per vital sign reading, in long format (a BP reading becomes one sbp row and one dbp row).

Key (must be unique): `member_id`, `measure`, `device_type`, `event_time`

| Column | Type | Required | Rule | Meaning |
|---|---|---|---|---|
| `member_id` | text | yes |  | Member the reading belongs to. |
| `measure` | text | yes | one of `dbp`, `height_cm`, `pulse`, `sbp`, `weight_kg` | What was measured. |
| `value` | number | yes |  | Reading in the standard unit for this measure. |
| `unit` | text | yes |  | UCUM unit. Must equal the standard unit for this measure. |
| `device_type` | text | yes | one of `home_bp`, `kiosk` | Which kind of device took the reading. Kept separate all the way to features. |
| `entry_mode` | text | no | one of `device`, `manual` | How a home reading was recorded: device (sent by the cuff) or manual (typed in by the member). Null for kiosk readings and when the source does not say. |
| `event_time` | datetime (UTC) | yes |  | When the reading was taken on the device. |
| `available_time` | datetime (UTC) | yes |  | When the reading reached AkosMD (kiosk sync or home app upload). |
<!-- END GENERATED: vitals -->

| Timestamp | Meaning | Raw column (kiosk) | Raw column (home BP) |
|---|---|---|---|
| `event_time` | Reading taken | `measured_at` | `reading_ts` |
| `available_time` | Reading reached AkosMD | `synced_at` | `uploaded_ts` |

A BP reading is stored as two rows (`sbp` and `dbp`) with the same `member_id`, `device_type` and `event_time`; within such a pair, systolic must be greater than diastolic. `device_type` is kept all the way to the features because kiosk and home cuff readings differ in reliability (guide 5.4). Each device can only report the measures listed in the devices table below.

## prescriptions

<!-- BEGIN GENERATED: prescriptions -->
One row per component molecule of a medicine line. A combination brand (Telma-AM = telmisartan + amlodipine) becomes one row per molecule, sharing one rx_line_id.

Key (must be unique): `rx_source`, `rx_line_id`, `molecule`

| Column | Type | Required | Rule | Meaning |
|---|---|---|---|---|
| `member_id` | text | yes |  | Member the medicine is for. |
| `rx_source` | text | yes | one of `pharmacy_order`, `teleconsult_rx` | Where the line comes from: an e-pharmacy order (dispensed) or a teleconsult prescription (prescribed). |
| `rx_line_id` | text | yes |  | ID of the order or prescription line in its source. All component rows of one line share it; count distinct lines, not rows, for pill or order counts. |
| `brand` | text | yes |  | Brand name after cleaning (for example 'Telma-AM 40'). |
| `product_type` | text | no | one of `diabetes_supply`, `drug`, `supplement` | Kind of product, from the drug dictionary. Null if the brand is not in the dictionary yet. |
| `molecule` | text | no |  | Generic molecule of this component. Null for unmapped brands and non-drug products. |
| `atc` | text | no | format `[A-Z]\d{2}([A-Z]([A-Z](\d{2})?)?)?` | WHO ATC code of this component (not of the combination). Its drug class comes from configs/atc_classes.csv. |
| `strength_mg` | number | no | greater than 0 | Strength of this component per unit (tablet), in mg, as labelled on the pack. |
| `quantity` | number | no | greater than 0 | Packs on the line, repeated on every component row of that line. |
| `units_per_pack` | number | no | greater than 0 | Tablets (or other units) per pack. Needed later for days of supply and adherence. |
| `event_time` | datetime (UTC) | yes |  | Order: when it was delivered (the dispense date). Teleconsult prescription: when the consult took place. |
| `available_time` | datetime (UTC) | yes |  | Order: same as event_time (only a delivered order is known to have been dispensed). Teleconsult prescription: when the doctor closed the note. |
<!-- END GENERATED: prescriptions -->

| Timestamp | Pharmacy order (`pharmacy_orders.csv`) | Teleconsult prescription (source not yet received) |
|---|---|---|
| `event_time` | `delivered_at` (the dispense date) | consult time |
| `available_time` | `delivered_at` (must equal `event_time`) | note closed |

**What the rows are.** Today every row comes from the AkosMD e-pharmacy: what members actually ordered, not what doctors wrote, and nothing bought at a local chemist. `rx_source` leaves room for teleconsult prescriptions, which have been requested from AkosMD (see DECISIONS.md). Order time stays in the raw file; orders are timed at delivery because only then is it known that the medicine arrived (DECISIONS.md, 14 Oct 2026).

**One row per molecule.** Brands are mapped through `configs/drug_dictionary.csv`. A combination brand becomes one row per component, each with its own molecule, ATC code and strength, all sharing one `rx_line_id`. Telma-AM 40 becomes telmisartan 40 mg (`C09CA07`) and amlodipine 5 mg (`C08CA01`). `quantity` is repeated on each component row, so counts of orders or packs must count distinct `rx_line_id`, never rows. Shelcal (calcium with vitamin D) is a supplement and is kept as one row with its combination code `A12AX`.

**Drug class is looked up, not stored.** The class of each row comes from its ATC code through `configs/atc_classes.csv` (longest matching prefix), shown in the drug classes table below. Classes describe the pharmacology (`beta_blocker`), not the use: whether a class counts as a blood pressure drug or as glucose-raising is decided by each task in later phases. Combination codes such as `C09DB04` have no class on purpose, so an unsplit combination is caught as `unclassified_atc`.

**Unmapped brands and non-drugs.** A brand not yet in the dictionary keeps `product_type`, `molecule` and `atc` null rather than guessed. Glucometer strips are `diabetes_supply`: they have no ATC code but signal a diabetes diagnosis (guide 8.6).

**Why a null `molecule` in the key is safe.** The key is (`rx_source`, `rx_line_id`, `molecule`), and `molecule` is null for unmapped brands and non-drugs. Such a line cannot be split (we do not know its ingredients), so it always has exactly one row, and the key still identifies it. The duplicate check treats two nulls as equal, so a second null-molecule row on the same line is reported as `duplicate_key`.

## diagnoses

<!-- BEGIN GENERATED: diagnoses -->
One row per diagnosis recorded in a teleconsult.

Key (must be unique): `member_id`, `dx_text`, `event_time`

| Column | Type | Required | Rule | Meaning |
|---|---|---|---|---|
| `member_id` | text | yes |  | Member who was seen. |
| `icd10` | text | no | format `[A-Z]\d{2}(\.[0-9A-Z]{1,4})?` | ICD-10 code. Null if the doctor gave none and we could not infer one. |
| `dx_text` | text | yes |  | Provisional diagnosis text as the doctor wrote it. |
| `icd_inferred` | true/false | yes |  | True if icd10 was filled in by us from dx_text, not entered by the doctor. |
| `event_time` | datetime (UTC) | yes |  | When the consult took place. |
| `available_time` | datetime (UTC) | yes |  | When the doctor closed the consult note. |
<!-- END GENERATED: diagnoses -->

| Timestamp | Meaning | Raw column (`teleconsults.csv`) |
|---|---|---|
| `event_time` | Consult took place | `consult_at` |
| `available_time` | Doctor closed the note | `note_closed_at` |

About a quarter of teleconsults have text but no ICD-10 code. When the adapter fills a code in from the text, it sets `icd_inferred` to true, so later phases can measure how much the labels rely on our inference. `icd_inferred` can only be true when `icd10` has a value.

ICD-10 prefixes used by later phases: `E11` (type 2 diabetes) and `I10` (essential hypertension), defined in `schema.py`.

## Lab tests

Every LOINC code allowed in `lab_results`. Values outside the limits are rejected. Limits come from guide Part 6.5 and still need clinician sign-off.

<!-- BEGIN GENERATED: lab_tests -->
| LOINC | Name | Standard unit | Lowest allowed | Highest allowed | Limits from |
|---|---|---|---|---|---|
| `4548-4` | HbA1c (NGSP) | `%` | 2 | 25 | guide 6.5 |
| `1558-6` | Fasting plasma glucose | `mg/dL` | 10 | 2000 | guide 6.5 |
| `2160-0` | Serum creatinine | `mg/dL` | 0.05 | 30 | guide 6.5 |
| `2093-3` | Total cholesterol | `mg/dL` | 20 | 1500 | guide 6.5 |
<!-- END GENERATED: lab_tests -->

## Vital measures

Limits from guide Part 9.3. The guide gives no height limits; ours are a project choice awaiting clinician sign-off (see DECISIONS.md).

<!-- BEGIN GENERATED: vital_measures -->
| measure | Name | Standard unit | Lowest allowed | Highest allowed | Limits from |
|---|---|---|---|---|---|
| `sbp` | Systolic blood pressure | `mm[Hg]` | 60 | 280 | guide 9.3 |
| `dbp` | Diastolic blood pressure | `mm[Hg]` | 30 | 180 | guide 9.3 |
| `pulse` | Pulse rate | `/min` | 25 | 250 | guide 9.3 |
| `weight_kg` | Body weight | `kg` | 20 | 300 | guide 9.3 |
| `height_cm` | Height | `cm` | 100 | 250 | project choice, signed off by the user (clinician stand-in) 14 Oct 2026 |
<!-- END GENERATED: vital_measures -->

<!-- BEGIN GENERATED: devices -->
| device_type | Measures it can report |
|---|---|
| `kiosk` | `sbp`, `dbp`, `pulse`, `weight_kg`, `height_cm` |
| `home_bp` | `sbp`, `dbp`, `pulse` |
<!-- END GENERATED: devices -->

## Drug classes

Generated from `configs/atc_classes.csv`. Each prescription row's class is the entry with the longest ATC prefix matching its `atc`.

<!-- BEGIN GENERATED: drug_classes -->
| ATC prefix | drug_class | Covers |
|---|---|---|
| `A10A` | `insulin` | Insulins and analogues |
| `A10BA` | `biguanide` | Metformin |
| `A10BB` | `sulfonylurea` | Glimepiride and other sulfonylureas |
| `A10BF` | `alpha_glucosidase_inhibitor` | Voglibose and acarbose |
| `A10BG` | `thiazolidinedione` | Pioglitazone |
| `A10BH` | `dpp4_inhibitor` | Sitagliptin and other gliptins |
| `A10BJ` | `glp1_agonist` | GLP-1 receptor agonists |
| `A10BK` | `sglt2_inhibitor` | Gliflozins |
| `A10BX` | `other_glucose_lowering` | Other glucose-lowering drugs |
| `C02A` | `central_antihypertensive` | Centrally acting agents |
| `C02CA` | `alpha_blocker` | Alpha-adrenoreceptor antagonists |
| `C03AA` | `thiazide` | Thiazide diuretics |
| `C03BA` | `thiazide_like` | Chlorthalidone and indapamide |
| `C03CA` | `loop_diuretic` | Furosemide and torsemide |
| `C03DA` | `mineralocorticoid_antagonist` | Spironolactone and eplerenone |
| `C07A` | `beta_blocker` | Beta-blocking agents |
| `C08C` | `dihydropyridine_ccb` | Amlodipine and other dihydropyridine calcium channel blockers |
| `C08D` | `non_dihydropyridine_ccb` | Diltiazem and verapamil |
| `C09A` | `ace_inhibitor` | ACE inhibitors |
| `C09C` | `arb` | Angiotensin II receptor blockers |
| `C09DX04` | `arni` | Sacubitril with valsartan |
| `C10AA` | `statin` | HMG-CoA reductase inhibitors |
| `C10AB` | `fibrate` | Fibrates |
| `H02AB` | `systemic_glucocorticoid` | Glucocorticoids for systemic use (not skin, inhaled or eye) |
| `L04AD` | `calcineurin_inhibitor` | Tacrolimus and ciclosporin |
| `N05A` | `antipsychotic` | Antipsychotics (including N05AX such as risperidone and aripiprazole) |
| `N05AN` | `mood_stabiliser` | Lithium: inside N05A but not an antipsychotic |
| `M01A` | `nsaid` | Non-steroidal anti-inflammatory drugs (including nimesulide M01AX17) |
| `M01AX05` | `other_antirheumatic` | Glucosamine: inside M01A but not an NSAID |
| `M01AX21` | `other_antirheumatic` | Diacerein: inside M01A but not an NSAID |
| `N02BE` | `anilide_analgesic` | Paracetamol |
| `A02BC` | `proton_pump_inhibitor` | Pantoprazole and other PPIs |
| `J01` | `antibacterial` | Systemic antibacterials |
| `R06A` | `antihistamine` | Systemic antihistamines |
| `A12A` | `calcium_supplement` | Calcium and calcium combinations |
| `A11CC` | `vitamin_d` | Vitamin D and analogues |
<!-- END GENERATED: drug_classes -->

## Checks run by `validate()`

Each check has a short code. `tests/test_schema.py` feeds a deliberately broken table for every one of them and asserts that exactly that check fires.

<!-- BEGIN GENERATED: checks -->
| Check | What it catches |
|---|---|
| `missing_table` | A canonical table is absent. |
| `missing_columns` | A table lacks columns the contract defines. |
| `extra_columns` | A table has columns the contract does not define (for example a leaked raw or truth field). |
| `duplicate_columns` | A table has two or more columns with the same name; none of them is checked further. |
| `wrong_type` | A column (or a whole table) has the wrong type. |
| `not_utc` | A datetime column is not timezone-aware UTC. |
| `null_required` | A required column has nulls. |
| `blank_string` | A text column holds empty or whitespace-only text. Missing must be null. |
| `not_allowed` | A value is outside the column's allowed set. |
| `bad_format` | A code does not match its format (LOINC, ICD-10, ATC). |
| `non_finite` | A numeric value is infinite. |
| `non_positive` | A value that must be greater than zero is not. |
| `duplicate_key` | Two or more rows share the same key. |
| `available_before_event` | A row became available before it happened. |
| `unknown_loinc` | A well-formed LOINC code that has no standard unit and limits defined. |
| `unit_mismatch` | A unit differs from the standard unit for that test or measure. |
| `out_of_range` | A value is outside the plausibility limits for that test or measure. |
| `measure_not_on_device` | A device type reports a measure it cannot take. |
| `sbp_not_above_dbp` | A BP reading has systolic not greater than diastolic. |
| `entry_mode_on_kiosk` | A kiosk reading has an entry_mode (only home readings can be typed in). |
| `order_time_mismatch` | A pharmacy order's available_time differs from its event_time. |
| `unclassified_atc` | An ATC code has no drug class in configs/atc_classes.csv (often an unsplit combination). |
| `incomplete_mapping` | molecule and atc are not both set or both null, or a drug has no ATC code. |
| `line_inconsistent` | Component rows of one medicine line disagree on member, brand, times, quantity or pack size. |
| `inferred_without_code` | icd_inferred is True but icd10 is null. |
| `bad_birth_date` | birth_date is before 1900 or after enrolled_at. |
| `birth_date_not_midnight` | birth_date is not midnight UTC (an Indian midnight stored in UTC moves birthdays a day). |
| `left_before_joining` | left_at is before enrolled_at. |
| `event_after_leaving` | A clinical event happened after the member left (a late report is fine: only event_time counts). |
| `event_before_birth` | A clinical event happened before the member was born. |
| `unknown_member` | A clinical row refers to a member_id not in members. |
<!-- END GENERATED: checks -->

When one problem would cause others (for example, a column with the wrong type cannot be range-checked), `validate()` reports only the root problem. A value in the wrong unit is reported as `unit_mismatch`, not also `out_of_range`, and 0/0 cuff garbage is reported once as `out_of_range`, not also as `sbp_not_above_dbp`.
