# Phase 3 design: the adapter from raw exports to canonical tables

Step 3a. Written before any code, for review. It lists every cleaning rule and every reason a row can be dropped. The adapter in steps 3b to 3f implements exactly these rules; step 3g runs it on the full synthetic export and reconciles every row (the Phase 3 check).

## 1. What the adapter is, and what it must never do

The adapter reads the six raw files in `data/raw/` and writes the five canonical tables (Phase 1 contract, `schema.py`) to `data/canonical/` as parquet. When AkosMD's real exports arrive, a second adapter is written for their format. Nothing after the canonical tables changes (CLAUDE.md).

Rules:
- **It reads only the raw files and the project's own reference tables in `configs/`.** It never reads `data/raw/_truth/` (the answer key and hidden truth). Only the tests read the answer key, to check the adapter.
- **Every raw row gets exactly one disposition:** used (it contributes canonical rows) or dropped with a named reason. Nothing disappears silently.
- **Rules come from the guide** (6.4, 6.5, 6.7, 9.2, 9.3, 11.6) or are marked as **project choices** needing clinician sign-off, like the Phase 1 plausibility limits.
- **The output must pass `validate()` with zero problems.**
- **Every time is converted to UTC** using the format and time zone of its file.
- **Rules run in a fixed order, and the first rule that drops a row names the reason.** In every file: member checks (test account, unknown member), then duplicates, then the file's own rules in the order listed below. Every event file also drops events **after the member left** (`after_leaving`) or **before they were born** (`before_birth`), because the Phase 1 contract forbids both and real members keep using apps after leaving. Labs, pharmacy and teleconsults are not dropped for falling before joining: an old report can be real. Duplicates come early so that the later copy of a pair is always logged as a duplicate, whatever else is wrong with it (this is also how the answer key marks it).

## 2. Code layout

```
src/akosmd_risk/adapters/
   base.py            AdapterResult: canonical tables + the row log; helpers for times and the log
   akosmd_v0/         the format of the current (synthetic) exports; real data gets its own folder
      members.py      step 3b
      labs.py         step 3c
      vitals.py       step 3d (kiosk and home BP)
      pharmacy.py     step 3e
      teleconsults.py step 3f
      run.py          step 3g: runs all five, writes data/canonical/, the row log and a summary
configs/adapter/      settings (akosmd_v0.yaml) and reference tables the adapter uses (all reviewable CSV)
   lab_test_names.csv   raw test name -> LOINC
   city_names.csv       raw city spelling -> canonical city
   dx_text_icd.csv      diagnosis text pattern -> ICD-10 (for missing codes)
scripts/run_adapter.py  python scripts/run_adapter.py [--raw data/raw] [--out data/canonical]
```

**The row log** (`data/canonical/_row_log.csv`): one row per raw row, with file, line, disposition (`used` or `dropped`), reason (for drops), and notes (for example `converted_unit`, `inferred_icd`, `earlier_version`). It is the adapter's own account. Step 3g compares it line by line with the answer key.

## 3. Rules, file by file

### members.csv (step 3b)
| Raw | Rule | Canonical |
|---|---|---|
| mem_ref | kept as is | member_id |
| dob `dd/mm/yyyy` | parsed as a date (midnight UTC, as in the Phase 1 data) | birth_date |
| gender | M or Male to M; F or Female to F; anything else, blank included: null, and the member is kept (changed 21 Oct 2026, the user's decision of 16 Oct); non-blank values are counted in the summary | sex |
| corporate_client | kept | corporate_client |
| city | trimmed, then mapped through `configs/adapter/city_names.csv` (Bangalore to Bengaluru, Gurugram to Delhi NCR, and so on). An unknown spelling is kept as written and counted in the summary | city |
| fam_hx_dm, fam_hx_htn | Y to true, N to false, blank to null (unknown, not "no") | fam_hx_diabetes, fam_hx_hypertension |
| joined `yyyy-mm-dd` | start of that day, Indian time, in UTC | enrolled_at |
| exit_date `dd/mm/yyyy` | **end of that day**, Indian time (23:59:59), in UTC; blank to null. The member's last working day: reading it as the start of the day would put that day's events after leaving | left_at |

Drops (in this order): **test_account**: references matching `^TEST\d+$` (guide 11.6; the pattern lives in the adapter's config, so real data can use its own). **missing_required**: any required field missing (reference, employer, date of birth, joining date; Phase 1 requires them). Sex is not required since 21 Oct 2026: a member recorded as other or not recorded keeps their history. **unparseable_time**: a date that cannot be read. **bad_dates**: born before 1 January 1900 (the contract's earliest birth date), born after joining, or leaving before joining. **duplicate**: a reference (trimmed, so "AK1" and " AK1 " are one) already used by an earlier **valid** row (so a broken first row does not cost the member); a valid row with sex M or F is kept ahead of one without (so a blank or other sex does not hide a recorded one, 21 Oct 2026); otherwise the first is kept; the dropped rows that disagree with the kept one are noted `conflict`. Known limit: the same person under two references (guide 11.6, after an employer transfer) is not detected; that needs data we do not have. Family-history values other than Y, N or blank become unknown and are counted in the summary. Rows in other files that belong to a member whose own row was dropped are dropped as **member_dropped** (so a format problem in the members file is not mistaken for an ID mismatch); rows of a reference the members file never had are dropped as **unknown_member**; test accounts' rows, recognised by the pattern in every file, are dropped as **test_account** (changed 16 Oct 2026 after an outside review).

### lab_reports.csv (step 3c)
Rules in order (the first that drops a row names the reason):
1. **Member checks:** test accounts and unknown members.
2. **Duplicates** (guide 6.7): the same member, test, collection time, result, unit and report status is one report, even if sent again later; the earliest copy is kept and later ones are dropped as **duplicate**. (Guide 6.7 allows 5 minutes between collection times; ours are to the minute.) Report status is part of it so that a re-issued amendment (final A, amended B, amended A again) stays a separate version. A copy is a resend only if no different version of the same sample was released between it and the copy it repeats: in final 8.5, amended 5.8, amended 6.2, amended 5.8 the last 5.8 corrects the 6.2 and is kept. Copies whose times are impossible (released before collection) rank after every possible copy, so a good copy is never lost to an impossible copy of itself; the impossible one is the duplicate. The same applies to kiosk, home BP and teleconsult copies (second-pass outside review, 16 Oct 2026).
3. **Test name to LOINC:** trimmed, compared without case through `lab_test_names.csv`. An unknown name is dropped as **unknown_test** and listed in the summary.
4. **Result text** (guide 6.4): a trailing " H" or " L" flag is removed. Censored results such as "<5" are dropped as **censored_value** (parsing them with a flag needs a canonical flag column; deferred until real samples show whether they occur). A listed text meaning there is no result (blank, "NA", "Hemolysed", "QNS", "Clotted" and a few spellings in the adapter's config, in any case) is dropped as **specimen_rejected**. Any other text that is not a number ("5.8H", "1.23 (H)", "5,8", "Negative") is dropped as **unreadable_result** and its text is counted in the summary, so a new result format shows up instead of hiding under a clinical reason (changed 16 Oct 2026 after an outside review; parsing such formats waits for real samples).
5. **Times:** `dd-mm-yyyy HH:MM` Indian time; collected_at is event_time, reported_at is available_time. Unreadable times are dropped as **unparseable_time**, and a report released before its sample was collected as **time_order**. Then a sample collected after the member left or before birth is dropped as **after_leaving** or **before_birth** (collection time decides: a sample taken before leaving but reported after is kept), before the unit rules, so such a row never votes in its lab-month.
6. **Units** (guide 6.1, 6.3):
   - HbA1c in mmol/mol to %: % = mmol/mol / 10.929 + 2.15;
   - glucose in mmol/L to mg/dL: x 18.016;
   - **glucose labelled mg/dL but below 30** (guide 11.6, a lab reporting mmol/L "without saying so"). Guide 6.3 says never guess a unit for one row: infer it from that lab's values. Such a value is read as mmol/L (converted, noted `assumed_mmol`) only when most of that lab's fasting glucose results in that Indian calendar month are below 30 and the lab-month has at least 5 results; otherwise it is dropped as **ambiguous_unit**. Why 30: fasting glucose below 30 mg/dL is not compatible with a working adult walking into a lab, while mmol/L values run from about 3 to 20 (**project choice**, clinician sign-off). Why the lab-month rule: a single wrong value (92 typed as 29) would otherwise become 522 mg/dL, strong false evidence of diabetes;
   - **no look-ahead:** the lab-month's unit is only known once its results are all reported, so **every glucose whose fate depends on that verdict** (any "mg/dL" value up to 45: converted, dropped or kept) becomes usable at the latest report in its lab-month, or at its own if later. Otherwise a prediction in early March would use, or miss, a value depending on results released later in March (widened 14 Oct 2026; at first only converted values waited);
   - **known limit:** only whole-month stretches are recovered; if a lab switched units mid-month, the minority part of that month is dropped as ambiguous. The synthetic export's stretch is checked to cover whole months;
   - **in a lab-month that reports mmol/L, a glucose printed 30 to 45 "mg/dL" is dropped as ambiguous_unit** (decided 14 Oct 2026): 38 could be a low reading in mg/dL or 685 mg/dL written in mmol/L, and neither can be trusted. In other lab-months such a value is kept as mg/dL;
   - **a glucose stated in mmol/L above 40 is dropped as ambiguous_unit** (step 4a decision D19c, signed off 14 Oct 2026): "98 mmol/L", really mg/dL, would otherwise become 1,766 mg/dL and pass the 2,000 limit. 40 mmol/L is about 720 mg/dL, above guide 6.5's 600 mg/dL "suspect" limit, and real fasting values typed in mg/dL are almost always 60 or more, so any of them mislabelled mmol/L is caught. It changes no clean synthetic value (stated mmol/L values are true fasting values, far below 40); only a rare amended original whose swapped digits print above 40 (14.2 as 41.2) is dropped, and the answer key says so;
   - **an HbA1c stated in mmol/mol below 20 is dropped as ambiguous_unit** (the user's decision of 16 Oct 2026, the mirror of D19c): "8.0 mmol/mol", really %, would otherwise become 2.9% and pass as a normal result. 20 mmol/mol is about 4.0%, at the bottom of the usual range. True results below it do occur (haemolysis, haemoglobin variants and other causes of short red-cell survival, which are common in India) and are dropped too: an accepted cost, since such an HbA1c says little about blood sugar, while a mislabelled % value read as normal would hide diabetes.
   - any other unit is dropped as **unknown_unit** and counted per test in the summary (exact spelling for now; an alias table waits for real samples). Report statuses other than "final" and "amended" are counted in the summary too (before rule 8, which they can affect); they count as final.
7. **Plausibility** (guide 6.5, the Phase 1 limits): outside them, dropped as **implausible_value**.
8. **Versions** (guide 6.7): rows sharing (member, LOINC, event time) are versions of one sample.
   - **The canonical contract:** as of a time T, the valid version is the one with the latest `available_time` on or before T. A prediction made between the original and its correction sees the original; one made after sees only the correction. A chain of amendments follows the same rule; an amendment whose original never arrived is simply the only version. The earlier version is noted `earlier_version`, the later `amendment`.
   - If the order of versions cannot be trusted (two versions released at the same time, or an amendment released no later than a final report), the versions from the moment the order breaks (the first shared release, or the first final report released no earlier than an amendment) are dropped as **conflicting_result**: a wrong value must not win. Versions usable before that moment were already seen and are kept, so a later conflict never changes what an earlier prediction saw (DECIDED 16 Oct 2026 after the second-pass outside review, challenge C2; needs the user's sign-off).
   - A version that becomes usable **no earlier than a later-released version** (for example while waiting for its lab-month) could never have been seen, and is dropped as **superseded_before_visible**. Kept versions of a sample therefore become available in the order they were released (tested).
   - Phase 5's as-of engine must apply the versions rule (with its own test: the "change the future" check would not catch a mistake here), and Phase 4's labels should use the final version (your sign-off in step 4a).
9. Canonical `test` keeps the raw test name, and `lab_partner` is kept to check lab bias (guide 6.9). A blank partner is an unknown lab, null in the table; unknown labs form no lab-month, so their glucose values below 30 are ambiguous and their values from 30 to 45 are kept as mg/dL at their own release.

### vitals_kiosk.csv and vitals_home_bp.csv (step 3d)
Each raw reading becomes up to five canonical rows (sbp, dbp, pulse, and for kiosks weight and height); a blank field gives no row for that measure.
1. **BP plausibility** (guide 9.3): systolic below 60 or above 280, diastolic below 30 or above 180, or systolic not above diastolic: the cuff's measures (systolic, diastolic and pulse) are dropped, because a cuff that got BP wrong cannot be trusted for pulse either. Swapped values are not swapped back: the guide says reject, and guessing would hide device faults. **Weight and height are kept** (noted `bp_removed`): they come from the scale, not the cuff (decided 14 Oct 2026). A kiosk visit with nothing else usable, and any home reading with an implausible BP, is dropped as **implausible_bp**. A kiosk visit with no usable measure at all (every field blank, or only values outside the limits) is dropped as **no_usable_measure**, so no used row gives zero canonical rows (16 Oct 2026, after an outside review). A kiosk visit with **both** BP fields blank (BP not taken) keeps its other measures, noted `bp_not_taken`.
2. **Pulse, weight, height** outside the Phase 1 limits: that measure is left out (noted), the rest of the reading is kept.
3. **Device clocks** (guide 9.2, 11.6): a home reading timed after its upload, or any reading (kiosk or home) timed before the member joined, is dropped as **device_clock**. Known limit: a cuff whose clock runs a few minutes fast loses its readings; a tolerance waits for real clock-skew figures. A reading uploaded more than 24 hours after it was taken is kept and noted `late_upload` (guide 9.2 says flag); its `available_time` is the upload time, so it is never seen early.
4. **Duplicates** (guide 9.3, repeated syncs): the same member, device, moment and values is one reading, even if uploaded twice or written differently ("133" and "133.0", +05:30 and UTC); the earliest upload is kept and later copies are dropped as **duplicate** (run right after the member checks). Two readings whose measurement time (kiosk) or reading time (home) cannot be read are never duplicates of each other, since no moment is known; they are dropped as unparseable_time. Different readings of one member at the same moment (same kind of device) are all dropped as **conflicting_reading**: nobody can say which is right. Guide 9.3's averaging of readings within 2 minutes into one BP session is a feature question for step 5d.
5. **Times:** kiosk ISO 8601 with offset; home epoch milliseconds (UTC). Measured or reading time is event_time; synced or uploaded time is available_time. A kiosk reading synced before it was measured is dropped as **time_order** (for home readings the device-clock rule covers it).
6. `device_type` is `kiosk` or `home_bp`, kept separate all the way to features (guide 9.7). Manual home entries are kept (noted `manual_entry`) and carried in `entry_mode` (`device` or `manual`; null for kiosk readings, and null with the note `unknown_entry_mode` for a value the adapter does not recognise; step 4a decision D8, 14 Oct 2026). Whether to trust them less is a Phase 5 feature question.

### pharmacy_orders.csv (step 3e)
1. **Duplicates and required fields:** an exact resend of an order line is dropped as **duplicate** (it would double pill counts and adherence); a blank product name as **missing_required**. A quantity of zero, below zero or unreadable becomes unknown, noted `quantity_unknown`.
2. **Order status:** cancelled orders are dropped as **cancelled**; orders still `pending` when the data were extracted as **not_dispensed**; only statuses listed in the settings as dispensed (`delivered` today) are used, and anything else (returned, an unknown word) is dropped as **unknown_status** and counted, so a new status in real data is noticed rather than silently counted as medicine taken.
3. **Product name to brand:** upper case; remove pack words (TABLET, TABLETS, TAB, MG glued to a number, "10'S", "STRIP OF 15 TABLETS", "(BOX OF 50)" keeping the number); collapse spaces; look up in `configs/drug_dictionary.csv` by `brand_key`. An unknown product is kept with null molecule, ATC and product type (the Phase 1 contract allows this), noted `unmapped_brand` and listed in the summary.
4. **Combination brands** become one row per molecule sharing `rx_line_id` (Phase 1).
5. `rx_line_id` = order ID plus the line's position within the order (lines sorted by product name, so it is stable).
6. `quantity` = qty; `units_per_pack` is unknown in this export (null).
7. **Times, at delivery** (decided 2026-10-14): `yyyy/mm/dd HH:MM:SS` Indian time. An order is timed when it was **delivered**, the dispense date (guide 8.4): whether an order counts depends on its delivery, so timing it at the order would let a model see something not yet known. event_time = available_time = `delivered_at`. A delivered order without a delivery time is dropped as **missing_required**, one delivered before it was ordered as **time_order**, and one delivered after the member left as **after_leaving**. Orders still `pending` at the extract are dropped as **not_dispensed**. Open question for AkosMD: which status timestamps the real export has (a "returned" after delivery would need its own time).

### teleconsults.csv (step 3f)
1. **Required text:** a blank diagnosis text is dropped as **missing_required**.
2. **Duplicates:** the same text for the same member at the same consult time is one diagnosis (the canonical key); the note closed first is kept.
3. **Times:** `yyyy-mm-dd HH:MM` Indian time. consult_at is event_time; note_closed_at is available_time. A note closed before its consult is dropped as **time_order**.
4. **ICD format** (repairs only): a code without its dot (`E119`), with a space (`E11 9`) or a trailing dot (`E11.`) is repaired; noted `icd_format`. A code still unreadable (`E11.9, I10`) is treated as missing; noted `icd_unreadable`. A code the doctor entered is never replaced.
5. **Missing ICD** (about a quarter of notes): inferred from `provisional_dx` through `dx_text_icd.csv`, whole-word patterns tried in order, first match wins; `icd_inferred` = true. The order is the safety:
   - first, **do not code** anything with negation, doubt or family wording (no, not, non-, nil, denies, r/o, rule out, "?", suspected, query, probable, possible, f/h, family, mother, father, parents) or a look-alike condition (pulmonary, ocular or white-coat hypertension, pre-hypertension, gestational or pregnancy-related, type 1 diabetes, diabetes insipidus, steroid-induced). These are left uncoded and reported for a person to read: a false E11 or I10 would become a false label or a false exclusion in Phase 4;
   - then PCOS (E28.2), then prediabetes and raised or borderline sugars (R73.9), so they can never become diabetes;
   - then "uncontrolled sugars" or "DM poorly controlled" with the words next to each other (E11.65), then type 2 diabetes wording (E11.9), then raised or borderline BP (R03.0), then hypertension (I10), then the common acute conditions.
   - **Known limits:** one code per text ("T2DM with HTN" gets E11.9 only); "Raised sugars in k/c/o T2DM" gets R73.9 (a miss on the safe side); "Fever, no rash" goes uncoded. For real notes, a clinician-reviewed table of exact texts, built from the summary's most frequent uncoded texts, will beat patterns. **Clinician sign-off needed** on this rule set (step 4a decides whether inferred codes may start a label).
6. Text is kept exactly as written (`dx_text`).

## 4. Drop reasons (complete list)
| Reason | File | Source |
|---|---|---|
| test_account | members, and their events | guide 11.6 |
| missing_required | members, pharmacy, teleconsults | contract: required fields |
| bad_dates | members | contract: birth on or after 1900 and before joining, joining before leaving |
| unknown_member | any event file | contract: every event needs a member |
| member_dropped | any event file | the member's own row was dropped (16 Oct 2026) |
| unknown_test | labs | guide 6.2 |
| specimen_rejected | labs | guide 6.4 |
| unreadable_result | labs | a result text that is not a number and not a listed rejection (16 Oct 2026) |
| unknown_unit | labs | guide 6.3 |
| ambiguous_unit | labs | guide 6.3: never guess a unit |
| censored_value | labs | guide 6.4 (parsing deferred) |
| conflicting_result | labs | versions whose order cannot be trusted |
| superseded_before_visible | labs | a version that could never have been seen |
| implausible_value | labs | guide 6.5 |
| duplicate | every file | guide 6.7, 9.3 |
| implausible_bp | kiosk, home | guide 9.3 |
| no_usable_measure | kiosk | a visit with no measure inside the Phase 1 limits (16 Oct 2026) |
| device_clock | home | guide 9.2, 11.6 |
| cancelled | pharmacy | e-pharmacy status |
| not_dispensed | pharmacy | still pending when the data were extracted |
| unknown_status | pharmacy | a status not listed as dispensed |
| unparseable_time | any | a time that cannot be read |
| after_leaving | all event files | contract: no event after leaving |
| before_birth | all event files | contract: no event before birth |
| conflicting_reading | kiosk, home | different readings at the same moment: the one that arrived first is kept, later ones are dropped, readings arriving together are all dropped (16 Oct 2026, no look-ahead) |
| time_order | labs, kiosk, teleconsults, pharmacy | available time before event time (contract); for pharmacy, delivered before ordered |

## 5. The Phase 3 check (step 3g)
- `validate()` on the canonical tables: zero problems.
- **Reconciliation:** for every raw file, rows in = rows used + rows dropped, and every drop has a reason from section 4.
- **Against the answer key, line by line:** keep and fix lines are used; superseded lines are used as earlier versions; drop lines are dropped with the same reason. Any disagreement fails.
- **Values:** for used rows, canonical values equal the clean care values within the printed rounding (for converted units, within the conversion's rounding).
- **One test per kind of mess** in steps 3b to 3f, on small hand-made raw tables, plus the full synthetic run in 3g.

## 6. Steps
| Step | Content | Its check |
|---|---|---|
| 3a | this design | user review |
| 3b | members, city table, base helpers, row log | members pass `validate()`; each member rule tested |
| 3c | labs and the test-name table | each lab rule tested; lab rows reconcile with the key |
| 3d | kiosk and home BP | each vitals rule tested; reconcile |
| 3e | pharmacy | each pharmacy rule tested; reconcile |
| 3f | teleconsults and ICD inference | each rule tested; inference accuracy against the codes doctors did enter |
| 3g | full run, reconciliation, summary report | section 5 |

## 7. Decisions for you (clinician stand-in)
1. **Glucose below 30 "mg/dL" read as mmol/L, but only in a lab-month where most results are below 30** (section 3, labs, rule 6). Elsewhere it is dropped as ambiguous. In such a month, 30 to 45 "mg/dL" is dropped as ambiguous too (signed off 14 Oct 2026). **Still open:** the lab-month rule itself.
2. **A bad BP reading drops the cuff's measures, pulse included, but keeps weight and height** (signed off 14 Oct 2026).
3. **Swapped systolic and diastolic are dropped, not repaired** (the guide's rule). **Still open.**
4. **Late home uploads are kept** with the upload time as available_time (signed off 14 Oct 2026).
5. **Height limits 100 to 250 cm** (Phase 1, project choice; signed off 14 Oct 2026).
6. **Glucose stated in mmol/L above 40 dropped as ambiguous_unit** (section 3, labs, rule 6; signed off 14 Oct 2026, step 4a decision D19c).
7. **HbA1c stated in mmol/mol below 20 dropped as ambiguous_unit** (section 3, labs, rule 6; the user's decision of 16 Oct 2026).
8. **Secondary, renovascular and renal hypertension are left uncoded** by the ICD inference (`dx_text_icd.csv` rule 2), so they cannot become I10, which D4b keeps out of the hypertension cohort (the user's decision of 16 Oct 2026). "Secondary" counts when joined to the hypertension word by spaces, a comma, a colon, a dash or a bracket ("HTN, secondary to CKD"), not across a full stop or semicolon; renal parenchymal hypertension and renal artery stenosis are included. Known cost: "HTN, secondary infection" is left uncoded and listed in the summary.
