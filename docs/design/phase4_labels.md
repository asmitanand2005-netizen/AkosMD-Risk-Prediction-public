# Phase 4 design: cohorts and labels

**Signed off on 14 Oct 2026 by the user (clinician stand-in): every recommendation in section 11.1 accepted.** The rules below are written with those choices.

Step 4a, revised after an independent review of the first draft. Written before any code, **for your clinical sign-off** (CLAUDE.md rule 3: a clinician signs off on label definitions; you stand in). Nothing in steps 4b to 4e is built until you have decided the questions in section 11. Every rule says where it comes from: the guide (Part 3 and Part 12), the earlier designs, or `docs/design/phase4_inputs.md` (cited as "inputs item n"), which collects what earlier phases handed to this step.

## How to read this design

- **Rule parameters are typed here** (14 days, 90 days, 140/90 and so on). They are choices, not measurements.
- **No number that comes from data is typed here.** `scripts/label_options_evidence.py` runs the candidate rules on synthetic data and prints every count, share and rate into the full evidence (`docs/study/label_options_4a.md`) and a short summary of it into section 11.3. "(evidence: `x`)" means "see key `x` in the full evidence". Both are regenerated whenever a rule changes and are never edited by hand (CLAUDE.md: every number in a report comes from code).
- **Decisions** D1 to D20 are in one table (section 11). Each rule below is written with the recommended option and names the decision that sets it. If you choose another option, the rule changes as that decision's row says.
- **Generator settings** (for example "check-ups every 365 days plus or minus 30") come from `docs/design/phase2_disease_model.md` and `configs/synthetic.yaml`. They describe how the synthetic data was made, not what the real data will look like.

## What changed after the review

- Diabetes onset is now **one fact per member** (a phenotype table built once), not something recomputed per index date (3.3).
- **When onset is dated** (first abnormal event or confirmation) is now your decision (D11), with the guide's wording as the alternative.
- Every confirming pair has a **maximum gap** (D12); the diabetic-range lookback (D3) is at least that gap, so a pair can never start before an index date and be confirmed after it unnoticed.
- Every window is written **in days**, with its bounds. The diabetes window length (D2) comes with a printed table instead of a typed estimate.
- An abnormal result whose **confirmation is cut off** by leaving or by the extract date is no longer labelled 0 (3.3, section 6).
- One **follow-up rule** is written once and repeated word for word (D20).
- **Code, text and drug lists** are defined (2.1, D4); SGLT2 inhibitors, GLP-1 agonists and strips are handled (D6, 3.2).
- **Members who join already diabetic** (D13), **pregnancy** (a known gap) and **gestational or steroid-induced diabetes** (D14) are treated separately.
- The hypertension task now asks for **BP controlled at the prediction time** (D16), counts **sessions** rather than readings (D15), and needs a small **contract change** to leave out manual entries (D8).
- Label quality is judged by **two PPVs and a truth-group table**, with no pass mark on synthetic data (D17).
- The open Phase 3 sign-offs (inputs items 14 and 15) are now decisions D18 and D19, and gate steps 4b and 4c.

## 1. What a label is, and the shape of each task

A **label** says, for one member at one moment, whether the disease outcome happened in the following days. The models in Phase 6 learn to predict it from what was known at that moment. If the label rule is wrong, every later result inherits the error, which is why it needs your judgement.

The guide (3.1) asks for seven parts per task, written down before touching data:

| Part | Type 2 diabetes onset | Loss of BP control (hypertension) |
|---|---|---|
| Population | members aged 21 or over at the index, enrolled, with no known or suspected diabetes (3.2) | members aged 21 or over with diagnosed hypertension on treatment whose BP is controlled at the index (4.1; D16) |
| Index date (prediction time) | each annual check-up; index time = the latest release of that day's lab samples (3.1, D1) | each kiosk BP reading of an at-risk member; check-ups count only through their same-day kiosk reading; index time = its sync time (4.2, D9) |
| Lookback (history features may use) | 730 days before the index (a Phase 5 placeholder; step 5a sets it) | 365 days before the index (a Phase 5 placeholder; step 5a sets it) |
| Gap | none (a 30-day gap is a Phase 7 sensitivity check) | none |
| Outcome | the diabetes phenotype (3.3) | the uncontrolled-BP rule (4.3) |
| Horizon (the window) | (T, T + H]: after T and at or before T + H, with H in days set by D2 (recommended 395 days) | (T, T + 182 days] |
| Minimum follow-up | Follow-up rule (D20): an index date whose window ends after the extract date is dropped, whatever its outcome. Otherwise, if the member left before the window ended, the index date is labelled 1 if the outcome happened in the window and was confirmed before leaving, and is dropped if not. Label 0 therefore needs enrolment through T + H days. Diabetes adds the "confirmation cut off" drop (3.3). | The same follow-up rule, with a window of 182 days. |

The names "within 12 months" and "within 6 months" in CLAUDE.md became the day counts chosen here (395 and 182 days) at sign-off; DECISIONS.md records them.

**The rule that ties it together:** features come only from data **available** at or before the index time; the label comes only from the window after it; nothing crosses the index time (guide 3.1, CLAUDE.md rule 1).

## 2. Shared definitions

- **Canonical tables only.** Cohort and label code reads only the canonical tables in `data/canonical/`; never `data/raw/`, `data/raw/_truth/` or the adapter's `_row_log.csv`. Why: when real data arrives only the adapter changes, and the leakage tests (section 8) can only check what flows through canonical tables. (The evidence script is a measuring tool and may read the raw files and the truth; the label code may not.)
- **Days and bounds.** A day is 24 hours. "Within N days" means the two times differ by at most N times 24 hours. "At least N days apart" means they differ by at least N times 24 hours. Minutes work the same way: "within N minutes" means the two times differ by at most N times 60 seconds, so a reading exactly 120 seconds after a session's first reading is within 2 minutes and joins that session. A window written (a, b] is after a and at or before b; [a, b] includes both ends.
- **Indian calendar.** Calendar days, months, half-years and years are in Indian time (Asia/Kolkata): a UTC time is converted before its day, month or year is taken.
- **Index time** (T) is a moment in UTC. Features use rows with `available_time` at or before T; the label uses rows with `event_time` after T.
- **Extract date** is the end of the data window: 30 September 2026, 23:59:59 Indian time. Labels use only rows **visible by the extract date** (`available_time` at or before it), because a real extract could not contain anything later (inputs item 11).
- **Data start date** is the first moment the export covers (1 January 2022, 00:00 Indian time, for the synthetic data; a setting for real data). **Observable membership** starts at the later of joining (`enrolled_at`) and the data start date. It matters for real members who joined before the data begins (D13).
- **Lab versions.** Rows sharing member, LOINC and `event_time` are versions of one sample. The phenotype and the labels use the **final version visible by the extract date**; features and exclusions at T use the **latest version visible at T** (Phase 3 design, labs rule 8; inputs item 3). Kept versions of a sample become available in the order they were released (inputs item 16, done in PR #19), so "the latest version visible at T" is well defined for features and for the exclusions in 3.2.
- **Pharmacy orders** count from their delivery (event and available time = `delivered_at`; inputs item 12). A **dispensing** is one distinct pharmacy order line (`rx_source` = `pharmacy_order`; count distinct `rx_line_id`, not rows, so a combination brand is one dispensing; DECISIONS.md, 13 Oct 2026). A teleconsult prescription (`rx_source` = `teleconsult_rx`; none in the synthetic data yet) counts for exclusions but is never a dispensing.
- **A BP reading** is a systolic (`sbp`) row and a diastolic (`dbp`) row sharing `member_id`, `device_type` and `event_time`. A reading with only one of the two is not used. A reading is **high** (clinic threshold) if systolic is 140 or more **or** diastolic is 90 or more, and **below 140/90** if systolic is below 140 **and** diastolic below 90.
- **The one-per-period choice** (guide 3.3 step 6) picks, among the index dates that survive the label steps, the one with the smallest key from a hash of (member_id, index time, the cohort seed in `configs/`). Think of it as a lottery number fixed in advance: one member's choice never changes when other candidates come or go, and the run is reproducible (CLAUDE.md rule 4).
- **The hidden truth is never a cohort or label input.** It is used only to measure how good the labels are (section 7).

### 2.1 Code, text and drug lists

Both tasks share one set of lists. They live in one config file written in step 4b (for example `configs/labels.yaml`, plus a text pattern file), which gives each entry its role per task. The tables below are the signed-off copy, and a step 4b test checks the config holds exactly these entries. `schema.py`'s `ICD_DIABETES_PREFIX` and `ICD_HTN_PREFIX` are not the label lists.

**Diagnosis codes** (prefix match on `icd10`, so "E11" matches E11.9 and E11.65):

| Codes | Diabetes task | Hypertension task |
|---|---|---|
| E11 (type 2), E14 (unspecified diabetes; WHO ICD-10, which India uses) | exclude; may start a label through rule 3 (E14 only if D4a is yes) | none |
| E10 (type 1), E12 (malnutrition-related), E13 (other specified) | exclude; never start a label (E10: D14) | none |
| O24.0 to O24.3 (pre-existing diabetes in pregnancy) | exclude; never start a label | none |
| O24.4 (diabetes arising in pregnancy), O24.9 and a bare O24 (unspecified in pregnancy) | the gestational rule (D14) | none |
| R73 (raised glucose, prediabetes) | none: a pre-diagnosis signal, and these members are the highest-risk part of the cohort (inputs item 3b) | none |
| E28.2 (PCOS) | none; used only in the metformin report (3.2) | none |
| I10 to I13 (essential, hypertensive heart and hypertensive kidney disease) | none | include |
| I15 (secondary hypertension) | none | not included (D4b) |
| O10 to O16 (hypertension in pregnancy), I27 (pulmonary hypertension), R03.0 (raised BP reading) | none | not included |
| O chapter (pregnancy) | counted and reported; becomes an exclusion when real data records pregnancy (3.2, known gap) | none |

**Text patterns.** A separate pattern file. It cannot reuse the adapter's `configs/adapter/dx_text_icd.csv`, whose single "do not code" rule lumps negation, doubt and family history together and would hide "Known case of DM II, no complications" (the word "no" is not about the diabetes).
- **Named groups:** diabetes known case (k/c/o, known case, known diabetic, on OHA, on insulin, diabetes follow-up wording; used by D13); diabetes mention; type 1; gestational; steroid-induced; pregnancy; hypertension known.
- **Blocking groups:** family history; negation next to the disease word; rule-out or doubt; look-alike conditions. Family history, doubt and look-alikes block only their own clause (the text is split at full stops, semicolons and commas), so "k/c/o T2DM, mother also diabetic" is still diabetes; negation applies to the whole text, so "No DM, HTN" adds nothing (decided 15 Oct 2026, after the step 4b review; superseded by the 16 Oct revision below).
- **Revised 16 Oct 2026** (the label-text PR, after outside review 3; full reading order in the header of `configs/label_texts.yaml`):
  - Sentences end at full stops and semicolons; items within a sentence are split at commas and new lines (no negation crosses a new line, so "DM: No
HTN: Yes" keeps hypertension, and "K/C/O:
HTN
DM" stays a known case). Runs of spaces become one space, and dotted abbreviations are closed up first, the final dot becoming a comma ("K.C.O. DM" reads "kco, dm").
  - The diabetes and hypertension negations are matched per sentence and block only the items their match reaches: "No DM, HTN" still adds nothing, but "Known diabetic, no diabetic foot" and "k/c/o T2DM. No diabetic retinopathy" stay known cases. A negation word that ends its item ("DM: no, HTN: yes") negates nothing ahead.
  - Trailing negations at the end of an item: "DM: No", "HTN - nil", "DM/HTN - nil", "DM -ve". A bare trailing "-" does not count.
  - A known-case word (k/c/o, kco, known; not "no known") carries across commas within its sentence and stops at the first item blocked by negation, family history, doubt or a look-alike: "K/C/O HTN, DM" is a known case of diabetes, "K/C/O HTN, mother DM" is not. It carries nothing about an allergy or habit ("Known smoker, DM"), and a target saying the diabetes is new ("DM - newly detected") stays a mention.
  - "HTN, secondary to CKD" and "HTN (secondary)" are not hypertension (the look-alike now reaches across the comma); "HTN with secondary polycythaemia" and "HTN, secondary causes ruled out" are. "Pre HTN" and "Pre hypertension" with a space are look-alikes too.
  - Steroid-induced diabetes needs a glucose word beside "steroid induced" ("steroid induced glaucoma" is neither steroid diabetes nor a block on the member's own diabetes). "NIDDM" is a diabetes word.
  - D13: when several diagnosis rows share the first consult's time, a known-case text among them wins, so the result does not depend on row order.
- **Revised 22 Oct 2026** (the negation-reach PR; the user's option B of 21 Oct): a negation never crosses a comma, and it hides only the words it reaches, not its whole item. So "No DM, HTN" is hypertension and "No HTN, T2DM" is diabetes; a negative past-history list negates every disease in it (the user's decision of 22 Oct 2026: a list after "No h/o", "No history of", "No k/c/o", "Not a k/c/o", "Nil" or "Denies", or a "No" list of three or more disease words such as "No DM, HTN, CAD"; "Nil" and "Denies" start a list only straight before a disease word; it continues only from a first item that names a disease and only into items made of disease words alone, so "No h/o HTN, URTI, T2DM" and "No h/o HTN, DM, on Glycomet" keep the diabetes; inside the first item it stops at "but", "for", "except", "other than", "apart from", "besides", "however", "only" or an affirming word; an item with an affirming word such as "on Telma" or "k/c/o" still counts); "K/C/O T2DM with no diabetic retinopathy" is a known case. History words after the negation word do not count against its 15 characters ("No past history of DM/HTN" negates both); they never cross a new line, and the window stops at "but", "for", "k/c/o", "kco", "known" or the other disease unless the two are joined by "/", "&", "or", "and" or "nor" ("No HTN but DM" is diabetic). A template answer followed by the next label gets a comma ("HTN: No DM: Yes" reads "HTN: No, DM: Yes"), unless that label would start with two disease words ("No HTN DM: 5 yrs"). A decimal point does not end a sentence ("K/C/O HTN on Amlo 2.5, DM" is a known case of diabetes). The 16 Oct sentence "No DM, HTN still adds nothing" is superseded.
- Every pattern gets hand-built tests that reuse the adapter's adversarial texts in `tests/adapters/test_teleconsults.py`, including these:
  - must match diabetes: "Known case of DM II, no complications", "Raised sugars in k/c/o T2DM", "k/c/o T2DM on OHA", "T2DM - follow up";
  - must not match diabetes: "Father - T2DM", "F/h/o T2DM", "T2DM ruled out", "Rule out T2DM", "Suspected T2DM", "Not a k/c/o DM/HTN", "Weight uncontrolled, no DM", "Prediabetes", "Diabetes insipidus";
  - must match hypertension: "HTN not controlled", "k/c/o HTN, not on regular meds", "Known hypertensive on meds";
  - must not match hypertension: "No HTN", "?HTN", "Family history of hypertension", "Pulmonary hypertension", "White coat hypertension", "Pre-hypertension", "Pregnancy induced hypertension", "PIH", "Secondary hypertension", "Renovascular hypertension" (I15 wording, D4b: the text route must not let in what the code list leaves out).

**Why the cost of an error differs between the tasks.** For diabetes the broad set **excludes**: matching too much only shrinks the cohort, but a miss lets a prevalent case in as a new one (guide 12.1). For hypertension the broad set **includes**: matching too much adds members without the disease, which is why inclusion also requires treatment (4.1 rule 2).

**Drug lists** (by ATC prefix, using the longest-prefix classes in `configs/atc_classes.csv`):

| List | Members | Used for |
|---|---|---|
| Diabetes exclusion | any A10 row, dispensed or prescribed, plus any `product_type` = `diabetes_supply` (strips, lancets; no ATC code) | excludes at the index (3.2 item 2) |
| Rule 3 confirmation | any dispensing with an A10 component | confirms rule 3 |
| Rule 4 classes (D6) | A10BB sulfonylurea, A10BH DPP-4 inhibitor, A10BG thiazolidinedione, A10BF alpha-glucosidase inhibitor, A10A insulin, A10BX02 and A10BX03 meglitinides | may start a diabetes label (rule 4) |
| Hypertension treatment | C02, C03, C07, C08, C09 | "on treatment" (4.1 rule 2) |
| Hypertension core classes | C09A ACE inhibitor, C09C ARB, C08C dihydropyridine CCB, C03AA thiazide, C03BA thiazide-like | the "two dispensings 30 days apart" diagnosis route (4.1 rule 1) |
| Hypertension multi-use classes | C07 beta-blocker, C08D non-dihydropyridine CCB, C03CA loop diuretic, C03DA spironolactone and eplerenone, C02CA alpha-blocker, C02A central agents, C09DX04 ARNI | count toward a diagnosis only together with an I10 to I13 code or hypertension text (D4c); always count as treatment |

The synthetic data contains only E11, I10, R73, R03, E28 and acute codes, and the drug dictionary's classes (one multi-use drug, metoprolol, given only as a second BP drug). So the lists are expected to change no synthetic number (evidence: `lists_codes_texts_drugs`). They define what step 4b codes and what real data will be held to: `schema.ICD10_PATTERN` accepts E14.9 or I11.9, and without the lists such codes would silently miss both the exclusion and rule 3. The synthetic data also has no uncoded texts: every diagnosis row carries a code, entered or inferred (evidence: `dm_rule3_inferred`, its last table). So the broad text patterns, meant for texts the adapter leaves uncoded (inputs item 6), are exercised only by the hand-built tests above until real data arrives.

## 3. Type 2 diabetes onset

### 3.1 Index dates

- **An annual check-up (D1)** is one member's lab sampling day (the Indian calendar day of collection, among rows visible by the extract) with **at least 3 distinct tests** (LOINC codes), of which **at least one is a glucose test** and **at least one is not**. Glucose tests are a LOINC list in config: HbA1c `4548-4` and fasting glucose `1558-6` now; post-prandial and random glucose join it when the schema admits them. Why each part:
  - 3 tests separate the check-up panel from the 2-test repeat (the care layer orders only HbA1c and fasting glucose for a repeat). The cost: a true check-up day on which only 1 or 2 tests are visible looks like a repeat and is not an index date (evidence: `dm_checkup_days`, columns "Share identified by D1" and "True check-up days missed with fewer than 3 tests").
  - A glucose test means the check-up's own result can show the member is below the diabetic range, which D3 and D13's "no minimum history" rely on.
  - A non-glucose test keeps out pure glucose work-ups, such as the common Indian FBS, PPBS and HbA1c follow-up. Those are index dates driven by suspicion (guide 12.1, "clinician-suspicion leakage"; inputs item 3b). D3 already removes work-ups after a diabetic result; this condition covers work-ups after prediabetes or symptoms.
  - The two extra conditions change nothing on synthetic data (evidence: `dm_checkup_days`). A work-up that includes a lipid profile would still pass; only a booking, package or encounter-type ID can stop it. Guide 3.3's SQL assumes `encounter_type = 'annual_checkup'`. If AkosMD has such an ID (section 9), it replaces this rule, which would add a column to `lab_results` (a Phase 1 contract change).
- **Index time T (D1)** = the latest `available_time` among **all rows, every version visible by the extract included,** of the member's lab samples collected on the check-up day. Why: the check-up's own corrected values and its month-held glucose (inputs item 5) are then visible to the features and to D3. That keeps D3 consistent with the member's phenotype, which is built from final versions (3.3), and with leakage test 1. It is leak-free: features still use only rows with `available_time` at or before T, and a later T is a real moment, a score refreshed when the last result or correction arrives. **Known limit:** amendments and month-held glucose push T later than collection (evidence: `dm_index_time`). If real data shows corrections arriving months later, revisit, for example with a cap after which later corrections stay invisible at T.
- **Why not every lab test:** a repeat test is ordered **because** a doctor already suspects diabetes, so predicting from it would teach the model the care process, not the disease.
- **One index date per member per calendar year** (Indian calendar, by T), chosen by the hash key (section 2) among the index dates that survive the label steps (section 5), so members with more visits do not dominate (guide 3.3 step 6).

### 3.2 Who is excluded at an index date (prevalent and suspected cases)

A member is **not at risk** at an index date if any of these holds, using only rows with `available_time` at or before T (for lab results, the latest version visible at T). The cohort records every reason that applies; the flow table counts each index date under the first reason in this order.

1. **Known diabetes (broad set, D4):** any diagnosis row with a diabetes exclusion code from 2.1 (E11 to E14, O24.0 to O24.3; type 1, E10, is item 5), or with text in the diabetes known-case or diabetes-mention group, whether the code was entered by the doctor, inferred, or left blank.
2. **Glucose-lowering treatment or supplies:** any A10 dispensing or prescription, or any diabetes supply (glucometer strips and lancets: `product_type` = `diabetes_supply`, which have no ATC code), at any time at or before T. Metformin is included. The prescriptions table has no indication column, though a teleconsult note sometimes gives one ("PCOS / prediabetes - metformin advised", E28.2); guide 3.1 and 8.6 exclude every glucose-lowering drug, and metformin also changes the outcome being predicted (D6).
3. **The phenotype is already met:** the phenotype of 3.3, computed only from rows available by T, has its onset at or before T. A pair whose first event is visible at T and lies within the D3 lookback is usually excluded by another item as well: a rule 4 start (a dispensing) by item 2; a rule 3 start by item 1 (a code), item 2 (a dispensing) or item 4 (a lab result); a rule 1 or 2 start by item 4. But item 4 looks back only L days, so for a member with a whole confirmed pair older than L and no diabetes code, text or drug, this item is the only exclusion: it is what keeps old, untreated, uncoded diabetics out (evidence: `dm_flow`, row "Item 3 with no other reason"; leakage test 7 (vii)).
4. **A diabetic-range result in the lookback (D3):** an HbA1c of 6.5% or more or a fasting glucose of 126 mg/dL or more (exactly the phenotype thresholds) with `event_time` in [T minus L, T], where L is set by D3 (recommended 455 days), the index check-up's own results included. Why: such a member is already suspected; the next test is a confirmation, not a prediction. Without this, the model would mostly learn "a diabetic result now predicts a diabetic result in 3 weeks" (guide 12.1, "direct label leakage"). **L must be at least the longest lab confirmation gap of rules 1 and 2 (D12).** Then a pair that starts before T with a first event visible at T is always excluded at T. The lookback is separate from the 730-day feature lookback placeholder in section 1.
5. **Type 1, gestational or steroid-induced diabetes (D14):** type 1 (E10 or the type 1 text group) at any time; gestational (O24.4, O24.9, a bare O24, or the gestational text group) or steroid-induced (the steroid-induced text group) with `event_time` in [T minus 365 days, T].

**Why item 5 treats these conditions differently (D14).** Type 1 diabetes is current disease of another type. Past gestational diabetes is not current disease but a strong risk factor for type 2: risk is several times higher, and the ADA advises lifelong screening. A current pregnancy changes the diagnostic thresholds (see the pregnancy gap below). Steroid-induced hyperglycaemia usually resolves after the course. So a gestational or steroid-induced mention excludes only while it is recent (365 days stands in for "during the episode", as we have no pregnancy or course-length data); an older mention is listed for Phase 5 as a history feature. The synthetic data has none of these texts, so D14 changes no synthetic number (evidence: `dm_other_dm_texts`).

**Members who join already diabetic (D13).** Some labels = 1 belong to members who were already diabetic at the index (evidence: `dm_truth_groups`, `dm_joining_options`). They fall into two groups.
- (a) **Known diabetics at joining** whose first check-up came before their first consult and before any e-pharmacy order. A later note ("k/c/o T2DM on OHA", "Known case of DM II", "T2DM - follow up") plus a refill then meets rule 3. The note is coded E11.9 whether entered or inferred, so D5 is not the cause. The generator planted this on purpose (design 5.4: the known-case consult comes 5 to 90 days after joining) and warned that such members would look new.
- (b) **Members whose true onset came before the index** but whose index check-up read below 6.5% and 126 mg/dL, with no earlier visible evidence. No rule using recorded data can remove this group, so it is reported as label noise (section 7).

Recommended rule for (a), **"onset dated at joining"** (with one guard added on 15 Oct 2026, after the step 4b review: it does not apply when one of the member's own qualifying pairs was confirmed before the mention, because the note may only restate the programme's own diagnosis): take the member's first diagnosis row (by `event_time`, among rows visible by the extract) that has a diabetes code (E10 to E14, O24) or text in any diabetes group of 2.1. If its text is in the known-case group, and its `event_time` falls within the first 182 days (6 months) of observable membership, the diabetes is taken to predate joining. Onset is dated at the start of observable membership, so every index date of the member is prevalent, and each is dropped at the label step under the named reason "known diabetic at joining, found later" (section 5). A known-case mention outside those 182 days that starts a label through rule 3 is kept but **flagged**: Phase 7 repeats the evaluation with flagged labels dropped, and on real data the chart review (guide 3.5) samples them. Two guards limit misfires on real notes, where "k/c/o T2DM" after the index could describe a diagnosis made elsewhere: the rule applies only within the first 182 days, and the mention must be the member's **first** diabetes code or text, so a programme diagnosis followed by a follow-up note does not trigger it. **Minimum history:** none in version 1 (D13 lists the alternatives and their costs).

**Known gap: pregnancy.** Guide 3.3 step 3 excludes current pregnancy from diabetes tasks, for two reasons: glucose and HbA1c thresholds differ in pregnancy, and insulin for gestational diabetes could meet rule 4. No canonical table records pregnancy and the synthetic data has none, so version 1 cannot apply the exclusion; it is listed with the label's known limitations (evidence: `dm_pregnancy_gap` shows how many index dates belong to women aged 21 to 45, the group the gap concerns). When real data records pregnancy (O codes, pregnancy text or check-up forms), a pregnancy in the 365 days before the index excludes the member, the same recency as D14. A guard against onset evidence during a recorded pregnancy is decided once that data exists. The question goes to AkosMD (section 9).

**Metformin and PCOS: a report, not a rule change.** As a default, the step 4d flow table reports the index dates and members excluded **only** by metformin, split two ways: by whether a PCOS or prediabetes consult (E28.2 or R73) came first with no diabetes code, text or diabetic-range result before the index (a split real data allows too); and, on synthetic data, by the truth file's `pcos_metformin` flag and true diabetes status (evidence: `dm_metformin_only`). Guide 8.6 asks for this to be documented, and it shows whether a later "progression from prediabetes" task would be worth building.

**Strips.** Glucometer strips imply a diagnosis or strong suspicion (guide 8.6), so they exclude (item 2), never start or confirm a label (3.3), and join A10 on the Phase 5 banned-feature list. Strips may be bought for a relative, so step 4b reports how many index dates are excluded by strips alone (evidence: `dm_strips`) and the question goes to AkosMD.

### 3.3 The outcome rule, the member's phenotype and the label

Adapted from the guide's proposed rule (3.4). Rules 1 to 4 each define a **qualifying pair** of events. Each event has an `event_time`: collection for a lab result, consult time for a diagnosis, delivery for a dispensing. In a pair, the earlier event is the **first event** and the later one the **confirming event** (for two tests from one sample, both are the same moment).

1. **Two lab HbA1c results (`4548-4`) of 6.5% or more** collected at least 14 days and at most 90 days apart (D12), with no HbA1c below 6.5% collected strictly between them (D12). A normal fasting glucose in between does not break an HbA1c pair: two diabetic HbA1c results confirm diabetes on their own.
2. **One lab HbA1c of 6.5% or more and one fasting plasma glucose (`1558-6`) of 126 mg/dL or more** collected at most 90 days apart, in either order. The same sample counts: two different tests from one sample confirm each other, as diagnostic guidelines allow.
3. **A doctor's diagnosis of type 2 diabetes in a teleconsult** (a diagnosis row with E11, or E14 if D4a is yes; doctor-entered, or inferred if D5 is yes) **plus**, at most 90 days before or after the consult, a qualifying lab result (HbA1c of 6.5% or more, or fasting glucose of 126 mg/dL or more) or a dispensing with an A10 component. **Rule 3 is the weakest rule** (evidence: `dm_rule3_inferred`; `dm_truth_groups`, by rule): it has the lowest incident PPV of the rules and the largest share of group D (never truly diabetic, section 7.2) among its positives, and on synthetic data every qualifying lab result of a rule-3 positive was collected before the consult. So on the lab side rule 3 means "one abnormal result plus a later E11 consult", and that consult may only be the doctor reacting to the same single result, not a second, independent piece of evidence. Some rule-3 positives also have an A10 dispensing after the consult, which is evidence of treatment the consult led to (evidence: `dm_rule3_inferred`, its last two columns). D12 offers a stricter version (the lab result or dispensing at or after the consult) with its cost, and the same key splits the truth groups by entered and inferred code (D5).
4. **Two dispensings of drugs used mainly for diabetes** (the rule 4 classes in 2.1, D6), each a distinct pharmacy order line with at least one component in the list, the second delivered at least 30 and at most 90 days after the first (D12). Metformin, SGLT2 inhibitors, GLP-1 agonists and tirzepatide count only through rules 1 to 3: each has common uses without diabetes in India (PCOS and prediabetes, heart failure and kidney disease, obesity), and guide 3.4 excludes those uses (inputs item 3a).

**Never used:** home glucometer readings or camera estimates (guide 3.4, Part 10); glucometer strips; teleconsult prescriptions as dispensings; "raised sugars, repeat test advised" consults (R73.9) or the existence of a repeat test as such (inputs item 3b). A repeat test's **value** counts in rules 1 and 2 like any other result.

**The member's phenotype table (built once, in step 4b).** Onset is a fact about the member, not about an index date (guide 3.3's `first_dm` and guide 12.4). Step 4b builds **one row per member**: `member_id`, `onset_time`, `confirmed_time`, `rule`, and the flags of D13. It is built once, from rows **visible by the extract date**: final lab versions, pharmacy by delivery, strict-set codes (rule 3).

**Onset date (D11).** Recommended: **the first event**. `onset_time` is the earliest first event among all the member's qualifying pairs; `confirmed_time` is the earliest confirming event among the pairs that start at that moment; `rule` is that pair's rule (the lowest rule number if several tie). Why: the disease was present at the first abnormal test; the repeat only confirms it. Under D13, a member whose onset is dated at joining gets `onset_time` = the start of observable membership. (Under D11's alternative, `onset_time` would be the earliest confirming event of any pair.)

**The label of an index date.** The window is W = (T, T + H]: after T and at or before T + H, with H set by D2 (recommended 395 days). Applied in this order:
1. If `onset_time` is at or before T, the index date is **dropped**. The reason is "known diabetic at joining, found later" if onset was dated at joining (D13); otherwise "onset before the index, reported after it". The second is the one remaining edge case: a qualifying event collected at or before T whose qualifying version became available only after T (a late report, a month-held glucose, an amendment of an earlier sample), so the exclusions at T could not see it. It gets its own flow-table row (evidence: `dm_member_onset_check`).
2. Follow-up rule (D20): an index date whose window ends after the extract date is dropped, whatever its outcome. Otherwise, if the member left before the window ended, the index date is labelled 1 if the outcome happened in the window and was confirmed before leaving, and is dropped if not.
3. **Label 1** if `onset_time` falls in W. Under first-event dating the confirming event may come after T + H; it must be visible by the extract date, which it is by construction of the phenotype table.
4. **Unknown: confirmation cut off** (only under first-event dating). A **starter** is an event with `event_time` in W that could begin a qualifying pair: an HbA1c of 6.5% or more, a fasting glucose of 126 mg/dL or more, a diagnosis row that can start rule 3 (E11, or E14 under D4a; inferred only under D5), or a dispensing with an A10 component. Its **confirmation period** ends at its `event_time` plus the longest maximum gap among the rules it could begin (90 days under D12's recommendation). If the label is not 1 and any starter's confirmation period ends after the member's leaving date or after the extract date, the index date is **dropped** as "unknown: confirmation cut off", with its own flow-table row. Why: its label is still undecided when follow-up stops, and calling it 0 would turn an unconfirmed in-window abnormal result into a negative. Requiring "window plus 90 days" of follow-up from every index date would also settle these few labels, but it drops many index dates (mostly from the last 90 days before the extract) for no gain in validity, because an index date with no starter in its window already has a decided 0 at the window's end (evidence: `dm_confirmation_cutoff`).
5. Otherwise **label 0**: no onset in W, enrolled through T + H, window ended by the extract date, and no starter cut off.

Under D11's alternative (dating at the confirmation) step 4 is not needed: a label then depends only on whether a whole pair was completed inside the window, which is known when the window ends.

Every rule above uses only the canonical tables named in 2.1 and section 2. The extract cut in step 2 applies to every index date whatever its label: an index date whose window ends after the extract date is dropped even when onset was seen inside it (D20).

## 4. Loss of BP control (hypertension)

**The task (D16, recommended):** among treated hypertensive members whose BP is controlled at the prediction time, does BP become uncontrolled, by the rule in 4.3, within 182 days? This is the hypertension twin of D3: a member whose BP is already high at T is not "predicted" to be high in a few weeks (guide 12.1, direct label leakage; guide 12.4, exclude members already in the outcome state). It matches design 6.3, which says the task "predicts loss of control within 6 months". If you choose D16's option 2 instead, the task is renamed "uncontrolled BP within 6 months, new or persisting" and 4.1 item 3 changes as D16 says.

Uncontrolled BP comes and goes, so there is no member-level phenotype here: each index date's label is computed from its own window.

### 4.1 Who is at risk

At the index time T, using only rows with `available_time` at or before T, the member must have (inputs item 9; design 6.4):
1. **Diagnosed hypertension (broad set, D4):** a diagnosis row with an I10 to I13 code (entered, or inferred if D18 signs off the inference rules) or text in the hypertension known group (2.1); or two dispensings of hypertension core-class drugs (2.1) delivered at least 30 days apart. I15 does not count (D4b), and multi-use classes do not count toward this route (D4c).
2. **Treatment (D7):** a dispensing with a component in C02, C03, C07, C08 or C09 delivered in [T minus 180 days, T]. Why 180 and not 30 or 90: missed refills are the main cause of losing control (design 6.3); a short window would drop exactly the members who lapse, and the model would only learn about the adherent.
3. **BP controlled at T (D16, variant B recommended):**
   - (a) the index kiosk reading is below 140/90;
   - (b) the mean systolic and the mean diastolic of all kiosk readings with `event_time` in [T minus 90 days, T] (the index reading included) are below 140 and 90;
   - (c) the 4.3 rule, applied to kiosk readings and home sessions with `event_time` in [T minus 90 days, T], is not completed (every reading or session it would use lies in that range).

   Home and kiosk readings are never pooled in one mean, because their thresholds differ (guide 3.4). **A warning:** selecting on a low reading concentrates members near 140/90, where noisy single kiosk readings regress upward, so the kiosk pair rule produces more false positives near the threshold. Step 4c reports the first draft's rule ("not currently uncontrolled") and the chosen rule side by side (evidence: `htn_construct_options`).

### 4.2 Index dates

- **The index event is a kiosk BP reading of an at-risk member; the index time T is its sync time (`available_time`).** A check-up counts only through its same-day kiosk reading; the check-up's lab release time is not a separate index (D9). Why: almost every check-up has a same-day kiosk reading (evidence: `htn_index_timing`), so a second index type would only create near-duplicate candidates at two different times.
- Consequence: the kiosk reading usually syncs within minutes, while that check-up's labs are released 20 to 96 hours after collection (generator settings; evidence: `htn_index_timing`). So that check-up's own labs are not visible at T, while the previous check-up's labs are.
- **One index date per member per calendar half-year** in Indian time (1 January to 30 June, 1 July to 31 December; T is converted from UTC to Asia/Kolkata to assign the half), chosen by the hash key among the index dates that survive the label steps (section 5).
- Inclusion as for diabetes: aged 21 or over at T and enrolled at T (D10).

### 4.3 The outcome rule and the label

From the guide (3.4). **6 months means 182 days.** The window is (T, T + 182 days].

1. **Home route:** a 14-day window with **at least 8 home BP sessions** (D15; the guide counts readings) whose mean systolic is 135 or more **or** mean diastolic is 85 or more (home thresholds are lower than clinic ones, guide 3.4). The window is the 14 days ending at a session's `event_time`, (t minus 14 days, t]; the mean is taken over the session means in it; the rule is completed at that session's `event_time`.
2. **Kiosk route:** **two high kiosk readings at least 7 days apart**; the rule is completed at the `event_time` of the later reading.

**Sessions.** A home session is a group of `home_bp` readings of one member (grouped by `member_id` and `device_type`) whose `event_time` lies within 2 minutes (at most 120 seconds, section 2) of the session's **first** reading. It is anchored to the first reading, not chained: the next reading after that starts a new session. The session's values are the mean systolic and the mean diastolic of its readings; its `event_time` is its last reading's `event_time`; its `available_time` is the latest `available_time` among its readings. Anchoring bounds a session at 2 minutes, which matches guide 9.3 ("readings taken within 2 minutes"); chaining could merge a long run of readings. Sessions are built separately for each use, so no session spans T: for the label, from readings with `event_time` after T and `available_time` at or before the extract; for the at-risk check in 4.1, from readings with `available_time` at or before T. Step 4c builds sessions with a shared helper that step 5d reuses for features (this moves the two-minute averaging deferred to step 5d in DECISIONS.md into step 4c). Design 6.4 of `phase2_disease_model.md` says "8 or more home readings"; this design supersedes it for the label.

**Which home readings count (D8).** When this design was written, the canonical vitals table could not tell manual entries from device readings (the adapter recorded manual entry only as a note in `_row_log.csv`, which is not part of the contract). D8's contract change has since added `entry_mode` to canonical vitals (14 Oct 2026), and the home route leaves out readings whose `entry_mode` is `manual`. A home reading with a null `entry_mode` (the source did not say) is not left out (D8 leaves out only `manual`), so it counts as a device reading, and step 4c reports how many there are. **Version 1 limitation:** guide 3.4's "from a validated cuff device" is not checked. Canonical vitals carry no device model and there is no device registry (guide 9.2). Grouping by `member_id` and `device_type` stands in for "readings from one device" (one cuff per owner in the synthetic export; evidence: `htn_sessions`), but a member who shares or switches cuffs (guide 9.3) cannot be separated in version 1.

**Window bounds and completion.** Every reading or session the rule uses has `event_time` strictly after T and at or before T + 182 days, and `available_time` at or before the extract. For the home route this means every session counted in the 14-day window lies in (T, T + 182 days]. The rule's **completion time** is the `event_time` of the reading or session that completes it: the second kiosk reading of the pair, or the session that brings a 14-day window to 8 sessions. **Dating convention (D11):** hypertension is dated at completion, and the whole rule must fall inside the window, with no grace. This differs from diabetes (onset at the first abnormal event, with confirmation allowed after the window), and DECISIONS.md records why: no reading at or before T can help complete the label (evidence: `htn_index_timing` shows how many final-cohort labels would change under a bounded version of the alternative, matched on member and index time, and how many more positives there would be; the bounds it assumes are a 90-day lookback and maximum gap for a kiosk pair that spans T, and a home 14-day window that may start before T), the readings that complete it are close together, and no cut-off rule is needed. The completion time is also the onset used by the 4.1 check and by leakage test 1.

**The label.** **Label 1** if the rule is completed inside the window. Follow-up rule (D20): an index date whose window ends after the extract date is dropped, whatever its outcome. Otherwise, if the member left before the window ended, the index date is labelled 1 if the outcome happened in the window and was confirmed before leaving, and is dropped if not. **Label 0** if the member stayed enrolled through T + 182 days without completing the rule.

Label and cohort code read only the canonical tables in `data/canonical/`; never `data/raw/`, `data/raw/_truth/` or the adapter's `_row_log.csv`.

### 4.4 The bias to watch

Members with diagnosed hypertension are far more likely to own a home cuff (design 6.4: "the main bias to watch in Phase 4"; inputs item 9a). Step 4c reports the share of hypertension index dates whose member had a home cuff before T (evidence: `htn_label_quality`). The home route sees uncontrolled BP mainly in cuff owners; the kiosk route sees everyone. The bias shows mainly as **differential misclassification**, not as a gap in label rates, so step 4c reports **PPV and sensitivity against the truth with and without a cuff**, alongside label rates and a **kiosk-only label** as a sensitivity check (evidence: `htn_label_quality`). Wherever event counts are quoted, members with at least one event are given next to index-date events, because positives from one member are correlated. Hypertension event counts do not drive the member-count decision: it needs far fewer members than diabetes for 500 events (evidence: `events_member_count`).

## 5. Cohort construction and the flow table

Following guide 3.3, each task's cohort is built in this order. The number of members and index dates left after **every** step, and every drop reason, is recorded in a cohort flow table (CONSORT style, guide 3.3 step 7). The flow table is generated by code and saved with the cohort, so every number in it comes from code. The evidence table shows both flow tables under the recommended options (evidence: `dm_flow`, `htn_label_quality`).

**Cohort steps at T.** These use only rows with `available_time` at or before T; leakage test 3 checks it.
1. All members with at least one record.
2. Candidate index dates (3.1 or 4.2), each with its index time T.
3. Inclusion, checked at each candidate's T: age 21 or over at the index (D10), enrolled at the index (`enrolled_at` at or before T and `left_at` empty or after T), and the minimum observable history chosen in D13, counted from the later of joining and the data's start date. Recommended: none in version 1. Candidates come first because inclusion depends on T.
4. Exclusions (3.2) or at-risk checks (4.1), one row per reason.

**Label steps.** These may look at later rows, but nothing they use ever feeds a feature. Each drop reason has its own row; the first that applies is counted.
5. (a) Diabetes: onset before the index, found later: "known diabetic at joining, found later" (D13) and "onset before the index, reported after it" (3.3). (b) Follow-up rule (D20): an index date whose window ends after the extract date is dropped, whatever its outcome. Otherwise, if the member left before the window ended, the index date is labelled 1 if the outcome happened in the window and was confirmed before leaving, and is dropped if not. (c) Diabetes: "unknown: confirmation cut off" (3.3).
6. One index date per member per period (Indian calendar year for diabetes, half-year for hypertension), by the hash key.
7. Labels: counts of 1 and 0, and the flagged labels (D13).

"Outcome before leaving" in step 5(b) applies to leaving only, as in guide 3.3 step 5; the extract date drops every index date whose window runs past it (D20).

## 6. Follow-up, leaving and the extract date (censoring)

Follow-up rule (D20): an index date whose window ends after the extract date is dropped, whatever its outcome. Otherwise, if the member left before the window ended, the index date is labelled 1 if the outcome happened in the window and was confirmed before leaving, and is dropped if not.

Precisely: the window **ends after the extract date** when T + H (diabetes) or T + 182 days (hypertension) is after 30 September 2026, 23:59:59 Indian time. The member **left before the window ended** when `left_at` is before the window's end. For diabetes under first-event dating, the "unknown: confirmation cut off" drop of 3.3 applies too.

Why: guide 3.6 says start by excluding index dates without full follow-up, measure how the excluded differ, and move to survival models later. The extract is only the day the data were pulled, unrelated to any member, so dropping both outcomes there is unbiased. Keeping positives whose window runs past the extract while dropping the matching negatives would raise the label rate of the newest period, which Phase 6's time split uses as the test set (CLAUDE.md rule 5), and fill it with early, easy onsets. For leavers, the guide's "outcome before leaving" rule is kept, and its effect is reported (evidence: `censoring`). Members leave about 15% a year (a generator setting, design section 4).

**Reports in step 4d** (both tasks, from code; evidence: `censoring`):
- (i) positives kept despite incomplete follow-up, by reason (left before the window ended; window runs past the extract, which is zero under D20's recommendation and shown for the other options);
- (ii) the label rate under three rules: as written (D20 option a), keeping positives whose window runs past the extract (option b), and full follow-up only (option c); overall and by index year (diabetes) or half-year (hypertension);
- (iii) how dropped index dates differ from kept ones: age, sex, family history, BMI, and a prediabetic-range result at the index (HbA1c 5.7% to 6.4% or fasting glucose 100 to 125 mg/dL), as guide 3.6 asks;
- (iv) diabetes "unknown: confirmation cut off" drops by index year, and what the uniform "window plus 90 days" rule would have dropped instead (evidence: `dm_confirmation_cutoff`).

Survival models (Cox, discrete-time) and inverse probability of censoring weights, which use partial follow-up, are version 2 options (guide 3.6).

## 7. How good are the labels? (guide 3.5)

### 7.1 Why the truth comparison is not the guide's chart review

The guide asks for a clinician chart review of 200 members (100 positive, 100 negative), target PPV 0.90 and kappa 0.8. On synthetic data we can look inside every label, because the hidden truth says when diabetes really began and when BP was really uncontrolled. But the two measure different things. The truth's onset is the first month a hidden 3-month average crosses 6.5% (or fasting glucose 126), and it never goes back. The label follows clinical criteria on **measured** results: two abnormal results, as ADA and WHO allow. So a member just below the threshold whose results vary above it gets label 1, and a clinician reading the chart would agree with the label. The truth comparison looks inside the labels; it does not replace the chart review. True onset dates are month starts (design 2c), so a true onset in T's own month counts as before the index; the report says how many label-1 index dates fall in that month.

### 7.2 Diabetes, in step 4b on every labelled index date and again in 4d on the final cohort

One table sorts every label = 1 index date by truth group, using the truth file's `dm_onset_at` and `dm_known_at_join`:
- **A:** true onset in the window (`dm_onset_at` after T and at or before T + H);
- **B:** already diabetic at the index (`dm_onset_at` at or before T), split into **B1** visible in the data at the index (some diabetes evidence was in rows available at T, for example a diabetic-range result outside D3's lookback; each B1 case names the evidence and how long before T it was), **B2** known diabetic at joining with no record yet (not B1, and `dm_known_at_join`), and **B3** no sign anywhere (the rest of B);
- **C:** true onset after the window, split into **C near** (true onset at most 90 days after T + H) and **C later**. The truth onset is the first month a 3-month trailing average crosses the threshold, so it lags the measured results the label sees by up to about two months; a C near positive is mostly that lag, not a wrong person;
- **D:** never truly diabetic.

From that table, all from code with Wilson 95% intervals:
- **incident PPV** = A over all label 1 (the headline), with the **incident PPV allowing the onset lag** = (A + C near) over all label 1 printed beside it so the lag can be told apart from label error;
- **case PPV** = (A + B) over all label 1, the one closest to what a chart reviewer judges;
- the share of label 1 truly diabetic by the labelled onset date;
- **group B among all kept index dates**, split by label, with the days from true onset to the index (median and quartiles). Lower is better. It measures the exclusions plus prevalent disease no test could see, not the exclusions alone;
- **incident sensitivity:** of kept index dates with a true onset in the window, the share labelled 1; **case sensitivity:** of kept index dates truly diabetic by the window's end, the share labelled 1; both for each D2 option. Each sensitivity is measured within that option's own final cohort, so it is printed with its denominator, and options that change the cohort are not directly comparable;
- **NPV:** of label 0, the share without a true onset in the window (incident), and the share not truly diabetic by the window's end (case);
- **a test-variation reference:** for each C or D positive, the true value (`true_glycaemia` for an HbA1c, `true_fpg` for a fasting glucose, in `monthly.parquet` for the Indian month of the pair's first abnormal lab result) is compared with the threshold. It lies "within the noise band" if it is at least the threshold times (1 minus 2 times the coefficient of variation in `measurement.care` of `configs/synthetic.yaml`). A C or D positive outside that band is a bug until explained (CLAUDE.md rule 5);
- all of these by sex and age band (21 to 29, 30 to 39, 40 to 49, 50 and over), and labels = 1 by the rule that fired.

Group B2 is expected to be zero under D13's recommendation. Group B3 is unavoidable label noise (guide 12.6): it is named, not hidden by redefining PPV, and it is why the strict incident PPV is the headline (rule 5: results that look too good are suspect).

### 7.3 Hypertension, in step 4c

The truth comes from `monthly.parquet` (true BP after treatment, design 7), in Indian calendar months. A separate truth check of the at-risk set reports how many index dates belong to members truly on BP treatment at T (7.4); PPV and sensitivity use the true BP whatever the treatment state. The **index month** is the month containing T; the **window months** are the months after the index month up to and including the month containing T + 182 days. These whole months differ from the label window (T, T + 182 days]: they leave out the rest of T's own month and run up to about 30 days past T + 182 days, which biases PPV against the truth upwards. The report also prints PPV and sensitivity using only the months fully inside the label window, which biases the other way, so the two bracket the effect (evidence: `htn_label_quality`).
- **Under D16 option 1 (loss of control):** a true event means true systolic below 140 and true diastolic below 90 in the index month, then at least one window month with true systolic 140 or more or true diastolic 90 or more.
- **Under D16 option 2:** a true event is any window month at 140/90 or more.

Step 4c reports the same kind of table and both PPVs: against the chosen construct, and against "any truly uncontrolled window month". It also reports sensitivity, overall and by sex, age band and cuff ownership, for the full label and the kiosk-only label (evidence: `htn_label_quality`). There is no pass mark on synthetic data (7.5, D17), so 0.90 is not a trigger here; it stays the target of the real-data chart review. The evidence already shows both hypertension PPVs far below 0.90 under the recommended rule (evidence: `htn_label_quality`, whose truth-group table shows many positives with no truly uncontrolled window month). So a stronger outcome rule (a third high kiosk reading, or a confirming home window) is offered now as an option in D16 for you to decide; the rule is never tightened silently.

### 7.4 Treatment in the truth file (inputs item 10)

The truth file's monthly `on_treatment` is **never used for checks**: it is true in statin-only months and in PCOS metformin months. Truth treatment comes from the truth `members.csv`:
- **Diabetes treatment** starts at `dm_treat_at`. PCOS metformin (`pcos_metformin`) is not diabetes treatment, except that a PCOS member later diagnosed with diabetes keeps her metformin, so she counts as diabetes-treated from `dm_dx_at` (since 21 Oct 2026 the simulator also sets her `dm_treat_at` at diagnosis; before, it was set only if a second drug was added, at that drug).
- **BP treatment** starts at `htn_treat_at`.
- **Taking versus lapsed** comes from `lapses.csv` (in the simulator one adherence state covers all of a member's medicines).

The checking code derives these flags at each index time and has a unit test on hand-built truth rows: a statin-only member and a PCOS-metformin member count as neither; a PCOS member diagnosed later counts as diabetes-treated from her diagnosis. Uses: in 4b, the metformin report (3.2); in 4c, the truth check of the hypertension at-risk set (evidence: `truth_treatment`). No change to the generator; if a later step needs monthly flags, `dm_on` and `bp_on` columns are added to `monthly.parquet` then.

### 7.5 No pass mark on synthetic data (D17)

There is no pass mark against the synthetic truth. The label rules are not changed to raise these numbers: a rule changes only for a clinical reason or for a bug found by reading cases, and every change is logged in DECISIONS.md. The evidence table shows each option's cost so that you can make clinical choices with the consequences visible; it is not a target to tune to. Every B1 case, and every C or D positive outside the noise band, is read and explained. Guide 3.5's targets (PPV 0.90, kappa 0.8, with NPV) apply to the real-data chart review.

### 7.6 Label-noise sensitivity analysis (guide 12.6)

Some negatives are undiagnosed members, especially those who skip check-ups, so a model may learn who gets tested rather than who is ill (guide 12.6). The diabetes label table carries a column `glucose_tested_in_window`: any HbA1c or fasting glucose collected in (T, T + H] and visible by the extract date. Step 4b reports label counts, PPV and sensitivity separately for tested and untested index dates (evidence: `dm_glucose_tested`). **Planned for Phase 7** (guide 12.6 checklist: "label noise sensitivity analysis planned"): re-evaluate the models on index dates where the flag is true. The flag is post-index information, so it lives only in the label table and goes on the banned-feature list (leakage test 4). Check-up attendance is random in the synthetic data; in real data skipping may follow risk, which makes this analysis more important there.

## 8. Leakage tests (step 4e, the Phase 4 check)

From guide 12.4 and CLAUDE.md, run in CI:
1. **No prevalent cases** (guide 12.4 `test_prevalent_cases_excluded`): for every labelled diabetes index date, the member's `onset_time` (an onset dated at joining included) is after T. For every hypertension index date, every label-1 completion time is after T, and (unless D16 option 2 drops that check) the 4.3 rule applied to rows available at T was not completed in [T minus 90 days, T].
2. **The label uses only rows after the index time, and only rows visible by the extract date:** every event behind a label 1 has `event_time` after T and `available_time` at or before the extract. The label reads only the sources in 2.1 and 4.3 (lab HbA1c and fasting glucose, diagnoses, pharmacy orders, kiosk and home BP); never a home glucometer or camera estimate (guide 12.4 `test_labels_use_no_camera_data`).
3. **The cohort is fixed at the index time.** For both tasks, inclusion (age, enrolled at T, minimum history), the candidate index dates with their index times, the diabetes exclusions and the hypertension at-risk status (including the control check of D16) use only rows with `available_time` at or before T. Only the label steps of section 5 (the follow-up rule, the named drops, and the one-per-period sampling that runs after them) and the label itself may use later information. **Test (cut time):** pick a cut time C. Remove every canonical row with `available_time` after C, or, in a second run, change their values (for example a diabetic-range HbA1c one second after C). Move any `left_at` after C to another time after C. Recompute section 5 steps 1 to 4. Every candidate in the full data whose index time is at or before C must appear unchanged in the cut data: same index time, same inclusion, same exclusion or at-risk status and reason. The test edits canonical rows, not raw files (inputs item 5: one late raw report can delay a whole lab-month in the adapter). The comparison runs one way, from the full data to the cut data: a check-up whose last result or correction arrives after C has its full-data index time after C, so it is not compared.
4. **No hidden-truth column reaches the cohort or labels, and no label-table column reaches the features.** The cohort and label code never opens `data/raw/` or `data/raw/_truth/`. Every label-table column (`glucose_tested_in_window` included) is on the banned-feature list, and a test asserts none appears among the features.
5. **Temporary rises and other diabetes types:** a hand-built member with a temporary glucose rise (for example a week of high readings during a steroid course) is not labelled as diabetes unless the rule is met (inputs item 4). A hand-built member with a gestational mention 6 months before the index is excluded; one with a mention 18 months before is kept, and not labelled unless the rule is met (D14).
6. **Amendments:** a hand-built member with an amended result is labelled from the final version, and an index time between the two versions (an amendment of an earlier sample, released after T) sees only the original.
7. **Hand-built diabetes members (step 4b):**
   - (i) an abnormal HbA1c older than both the maximum gap and the D3 lookback, a normal index check-up, then two abnormal HbA1c after T within the gap: the member stays in the cohort, the old result never pairs across T, and onset is the first result after T;
   - (ii) two abnormal HbA1c within the gap with an HbA1c below 6.5% between them do not qualify (if D12 keeps that clause);
   - (iii) a qualifying event collected before T whose qualifying version is released after T: the index date is dropped as "onset before the index, reported after it", not labelled 0;
   - (iv) an abnormal HbA1c 20 days before the window ends, no confirmation, and leaving 30 days after the window ends: dropped as "unknown: confirmation cut off", not labelled 0; the same member confirmed 25 days after the window ends, before leaving, is labelled 1; confirmed only after leaving, the index date is dropped (D20);
   - (v) a known diabetic at joining whose first check-up comes before the known-case consult: every index date is dropped as "known diabetic at joining, found later" (D13);
   - (vi) an FBS, PPBS and HbA1c day is not an index date (once post-prandial glucose is mapped; D1);
   - (vii) two abnormal HbA1c within the gap, both older than the D3 lookback, and no diabetes code, text or drug: every later index date is excluded by 3.2 item 3 alone.
8. **Hand-built hypertension members (step 4c),** each passing the other at-risk checks:
   - (i) an index kiosk reading of 150/95, with no completed outcome rule: not in the cohort (D16 option 1);
   - (ii) an index reading of 130/80 but a visible 90-day kiosk mean of 145/92: not in the cohort (variant B);
   - (iii) a kiosk reading of 142/88 twenty days before T, an index reading of 118/76, no other kiosk reading or home session in [T minus 90 days, T] (so the 90-day kiosk mean, 130/82, stays below 140/90 and the member is at risk under variant B), then one kiosk reading of 150/95 ten days after T and none other in the window, with enrolment through T + 182 days: label 0 (the pre-index reading cannot help complete the pair);
   - (iv) 6 high home sessions in the 7 days before T and 3 high sessions in the 7 days after T: label 0;
   - (v) home readings at 0, 90 and 180 seconds make two sessions ({0, 90} and {180}); readings at 0 and exactly 120 seconds make one session, and at 0 and 121 seconds two.
9. **Planted bugs (step 4e):** the cut-time test must fail when an exclusion reads rows by `event_time` instead of `available_time`, and when 3.2 item 3 uses a confirmation after T. Each planted bug is shown to make a test fail, as in earlier steps.

## 9. Questions for AkosMD from step 4a

1. Is there a check-up booking, package or encounter-type ID on lab reports (D1)? Using it would add a column to `lab_results`, a Phase 1 contract change. If not, a candidate fallback is to require no qualifying day in the previous 180 days (listed under D1). It is a cohort index-date rule, not an adapter rule, so it would be decided in the diabetes cohort code (step 4b's code, revisited when real data arrives and real panel patterns are seen), never in the adapter; DECISIONS.md records it as an open item for that revisit. It changes nothing on synthetic data, where check-ups are 365 days apart plus or minus 30, and on real data it would also drop a genuine check-up that comes soon after a work-up.
2. Is there an enrolment health questionnaire with self-reported diagnosed diabetes, diagnosed hypertension and current medicines (the measure used by ICMR-INDIAB and NFHS-5)? It would be available at the index, so it would become an exclusion and replace the "onset dated at joining" rule (D13) for members who answered it.
3. Is pregnancy recorded, and where (3.2, known gap)?
4. Can family members order through a member's e-pharmacy account? This affects how strip orders are read (3.2 item 2).
5. What is the real member count (inputs item 13)?
6. Does the real home BP export say whether a reading was typed or transmitted, and which device took it (D8)?

## 10. Where each input is handled

| Inputs item | Where |
|---|---|
| Starting drafts: guide 3.4 and 3.5, design 6.4 | 3.3, 4.3, section 7; D15 supersedes design 6.4's "8 readings" |
| 1 confirmation | 3.3 (every rule needs two events), D12 |
| 2 horizon | D2, D11; evidence `dm_dating_horizon`, `dm_next_checkup_gap` |
| 3 amended lab results | section 2 (lab versions), 3.1 (index time), 3.3 (phenotype from final versions), leakage test 6 |
| 3a metformin alone | 3.2 item 2 (reason corrected), 3.3 rule 4, D6, the metformin report |
| 3b pre-diagnosis signals | 3.1 (check-ups only; non-glucose test), 3.3 "never used", 2.1 (R73 has no role) |
| 4 temporary glucose rises | leakage test 5, D14 |
| 5 mislabelled-lab glucose and late lab-months | leakage test 3 (edits canonical rows), D19a |
| 6 two code sets | 2.1, D4 |
| 7 inferred codes | D5, D18 |
| 8 type 1, gestational, steroid-induced | 3.2 item 5, D14 |
| 9 uncontrolled hypertension, sessions, manual entries | 4.3, D8, D15, D16 |
| 9a cuff-ownership bias | 4.4 |
| 10 treatment in the truth file | 7.4 |
| 11 rows visible after the extract | section 2 (extract date), section 6, D20 |
| 12 pharmacy by delivery | section 2 |
| 13 member count | section 12 (4d check); evidence `events_member_count` |
| 14 ICD inference sign-off | D18 |
| 15 lab-month glucose rule, swapped BP, mmol/L ceiling | D19a, D19b, D19c |
| 16 lab version order | **done** (PR #19, merged; DECISIONS.md 14 Oct 2026); relied on in section 2 |

## 11. Decisions for you

### 11.1 The decisions

Each has my recommendation. **Signed off 14 Oct 2026: every recommendation accepted** (so D5 is yes, because D18 (a) is signed). Evidence names keys of the full evidence in `docs/study/label_options_4a.md`, summarised in 11.3. "Gate" is the step that cannot start without the answer.

| # | Question | Recommendation | Other options | Evidence | Gate |
|---|---|---|---|---|---|
| D1 | What is a diabetes index date, and what is its index time? | An annual check-up: one member's lab sampling day (Indian calendar day) with at least 3 distinct tests, at least one a glucose test and at least one not. Index time = the latest `available_time` among all rows, every version visible by the extract included, of that day's samples (3.1). | every lab sampling day (includes repeat tests, which follow suspicion); every kiosk visit; index at the latest release of first versions only, so amendments do not move it (not recommended: D3 could exclude on a wrong first value later corrected, the check-up's own final value could be hidden at T, and it does not remove the long delays, which come mostly from month-held glucose); a booking ID if AkosMD has one (section 9); deferred to the real-data revisit of the cohort code, not decided now: also require no qualifying day in the previous 180 days (keeps out work-ups that look like check-ups, but drops a genuine check-up soon after a work-up; changes nothing on synthetic data, section 9 item 1) | `dm_checkup_days`, `dm_index_time` | 4b |
| D2 | How many days long is the diabetes window H? (The same length for label 1 and for the label-0 follow-up.) | 395 days, with first-event dating (D11): the smallest window that reaches the next scheduled check-up (365 plus or minus 30 days after the last, a generator setting). Re-derived from the real gap distribution when AkosMD data arrives. The evidence table prints each option's label events and the members it implies, so the cost is visible. Recorded in DECISIONS.md; CLAUDE.md's "within 12 months" is updated after sign-off. | 425 days (a 30-day margin for real-world scheduling slips; fewer index dates); 365 days (the guide's 12 months; often misses the next check-up). Under confirmation dating the window must also reach the repeat after the next check-up: 395 days plus up to 40 days to the follow-up consult plus up to 6 weeks (42 days) to the repeat (generator settings), about 480 days (485 tested). A variable H, the time to the member's next attended check-up (inputs item 2), is not recommended: the window's length would depend on future attendance, which is not known at T, and members with no later check-up while enrolled (a large share, `dm_next_checkup_gap`) would have no defined window at all. | `dm_dating_horizon`, `dm_next_checkup_gap`, `events_member_count` | 4b |
| D3 | How far back from T does the diabetic-range exclusion (3.2 item 4) look? | 455 days (15 months), by collection time, results visible at T, the index check-up included. It covers a previous check-up at the longest scheduled gap (395 days) plus up to 60 days between collection and T, and any rule-1 gap up to 455 days. It must be at least the rule-1 maximum gap (D12). | 425 days (a 395-day gap plus a long reporting delay can fall outside it); since the previous attended check-up (variable length, depends on how check-ups are detected, harder to test); 365 days (first draft; whether a member is excluded turns on scheduling jitter); the index check-up only, with an earlier diabetic-range result kept as a feature (keeps the highest-risk members, but partly predicts the confirmation of a known result; pairs straddling T then become label-step drops) | `dm_prev_checkup_lookback`, `dm_d3_extra_exclusions` | 4b |
| D4 | Do you sign off the code, text and drug lists in 2.1? | Yes, with D4a yes, D4b no, D4c no. | keep the first draft: codes E11 and I10 only, every C02 to C09 class counting alone (simpler, but on real data E10 and E14 prevalent cases would enter as new cases, and beta-blockers for migraine or spironolactone for PCOS would count as hypertension) | `lists_codes_texts_drugs` | 4b, 4c |
| D4a | May E14 (unspecified diabetes) start a label through rule 3? | Yes: in Indian adults unspecified diabetes is mostly type 2, and rule 3 still needs a lab result or a dispensing within 90 days. | no: E14 only excludes | `lists_codes_texts_drugs` | 4b |
| D4b | Is I15 (secondary hypertension) included in the hypertension cohort? | No: its causes and control differ. | yes | `lists_codes_texts_drugs` | 4c |
| D4c | May multi-use classes (beta-blockers, spironolactone and eplerenone, loop diuretics, alpha-blockers, central agents, non-dihydropyridine CCBs, ARNI) count toward a hypertension diagnosis made from dispensings alone? | No: only together with an I10 to I13 code or hypertension text. | yes | `lists_codes_texts_drugs` | 4c |
| D5 | May a code inferred from text start a diabetes label (rule 3)? **Depends on D18.** | Yes, if D18 signs off the inference rules: rule 3 also needs a lab result or a dispensing within 90 days. Decided on the entered versus inferred evidence: `dm_rule3_inferred` splits the rule-3 truth groups by entered and inferred code, and group D is a large part of both, so limiting rule 3 to entered codes does not remove its main weakness (that is D12's rule-3 option). | only doctor-entered codes | `dm_rule3_inferred` | 4b |
| D6 | Glucose-lowering drugs with other uses: which may start a diabetes label on their own (rule 4)? | Only drugs used mainly for diabetes: sulfonylurea, DPP-4 inhibitor, thiazolidinedione, alpha-glucosidase inhibitor, insulin, meglitinides (2.1). Metformin, SGLT2 inhibitors, GLP-1 agonists and tirzepatide count only through rules 1 to 3. Every A10 row still excludes at the index. This answers the open question of 13 Oct 2026. On sign-off, DECISIONS.md updates the 13 Oct rule (1): rule 4 counts distinct pharmacy order lines with at least one component in this list; any other A10BX molecule added to the drug dictionary first gets its own longest-prefix row in `atc_classes.csv`, checked against the WHO ATC index. | as drafted: every A10 class except metformin (on real data, SGLT2 prescriptions for heart failure and GLP-1 prescriptions for obesity would create false onsets); drop rule 4 (simplest, but loses members treated without a lab result in our data) | `dm_gap_options`, `dm_exclusions_by_class`, `dm_metformin_only` | 4b |
| D7 | Hypertension "on treatment" (unchanged from the first draft) | A C02, C03, C07, C08 or C09 dispensing delivered in [T minus 180 days, T]. Missed refills are the main cause of losing control (design 6.3); a short window would drop exactly the members who lapse. | 90 days (drops more lapsers); any time before | none | 4c |
| D8 | Manual home BP entries: a small contract change so the label can leave them out, or count every home reading in version 1? | A Phase 1 contract fix merged to main before step 4c, as its own PR and DECISIONS.md entry (the same route as the inputs item 16 fix): a nullable vitals column `entry_mode` with allowed values `device` and `manual`, null for kiosk rows and when a source has no such field; `validate()` checks (allowed values; null on kiosk rows); the adapter mapping from the raw `entry_mode` field; the regenerated data dictionary; tests. The home route then leaves out manual readings (4.3), and step 4c also reports the label with them included. Why: nothing downstream should change when real data replaces synthetic, the real-shaped export carries the field, guide 9.2 says to keep entry methods separate, and the Phase 3 design (vitals rule 6) already defers a Phase 5 question that needs the same column. Carrying `device_model` too would be a further change, left to version 2 unless you add it to the same PR. | count every home reading the adapter keeps, and record the gap against guide 3.4 and 9.2 in DECISIONS.md as a known limitation (cheaper; the Phase 5 question about trusting manual entries also stays unanswerable). Synthetic data cannot show the real harm of typed logs (selective or invented entries): the generator only rounds manual values to the nearest 5. | `htn_manual` | 4c (contract PR first) |
| D9 | Hypertension index dates | Each kiosk BP reading of an at-risk member; index time = its sync time; a check-up counts only through its same-day kiosk reading; one per member per calendar half-year in Indian time, by the hash key (4.2). | one per member per year; every visit | `htn_index_timing` | 4c |
| D10 | Age | 21 or over at the index (all our members are working adults). | the guide's 25 to 65 | none | 4b |
| D11 | When does diabetes onset happen: at the first event of the confirming pair, or when the rule first becomes true (the confirmation), as guide 3.4 words it? And does hypertension use the same convention? | Diabetes: **the first event** (3.3). It is nearer the true onset and, with every gap at most 90 days (D12), never more than 90 days before the confirmation. It needs the maximum gaps (D12), a D3 lookback at least that gap, and the "unknown: confirmation cut off" drop. It departs from the guide's wording, so DECISIONS.md records it. Hypertension: **dated at completion, with the whole rule inside the window** (4.3); this differs from diabetes, and DECISIONS.md records why (no pre-index reading can help complete a label; completing readings are close together; no cut-off rule needed). | Diabetes at the confirmation date (the guide's wording): test 8.1 holds by construction, nothing is cut off, and both tasks share one convention, but the window must be about 480 days to catch the same cases. Hypertension at the first reading or session of the completing rule, like diabetes (needs a maximum gap for the kiosk pair and a cut-off rule). | `dm_dating_horizon`, `dm_member_onset_check`, `dm_confirmation_cutoff`, `htn_index_timing` | 4b |
| D12 | How far apart may the two events of a confirming pair be? (Rules 2 and 3 already say within 90 days.) | 90 days for every rule, one number to explain; it matches the practice of repeating a diabetic test without delay, and the follow-up after an unconfirmed starter stays at 90 days. Rule 1 also requires that no HbA1c below 6.5% lies between the two results (a normal fasting glucose in between does not break the pair). Rule 4: the second dispensing 30 to 90 days after the first. Rule 3 as written: the lab result or dispensing within 90 days before or after the consult (guide 3.4 sets no order). | rule 3 confirmed only by a qualifying lab result or A10 dispensing at or up to 90 days after the consult, so the consult cannot simply restate the abnormal result that prompted it (3.3): fewer group D positives and a higher incident PPV, for fewer events and a lower sensitivity (`dm_rule3_inferred`, its table on rule 3's confirmation); the main alternative to weigh, decided on clinical grounds, not to raise PPV (D17); about 455 days for rule 1 (check-up to check-up; a few more positives, but D3 must look back at least 455 days and an unconfirmed starter needs 455 days of follow-up); rule 4 at 180 days (allows a member who bought a 3-month pack); no limit (the first draft; worst validity, unbounded follow-up) | `dm_gap_options`, `dm_pair_gaps`, `dm_rule3_inferred` | 4b |
| D13 | How do we keep members who joined already diabetic out of the at-risk cohort, and do we require a minimum observable history? | (a) "Onset dated at joining" (3.2): the member's first diabetes code or text is a known-case mention within the first 182 days of observable membership; no minimum history; later known-case labels are flagged and dropped in a Phase 7 sensitivity analysis. | (b) at least 90 days of observable history at the index (uses only data from before the index; the known-case rule becomes a sensitivity analysis only; note the simulator plants the known-case consult 5 to 90 days after joining, so recheck any threshold on real data); (c) at least 180 days; (d) at least one earlier check-up; (e) no rule, report as label noise | `dm_joining_options` | 4b |
| D14 | Should past gestational or steroid-induced diabetes exclude a member? | (a) A mention in the 365 days before the index excludes; older mentions do not, and become history features in Phase 5. Type 1 always excludes. | (b) any mention at any time (the first draft; simplest and the safest guard, but it permanently removes women with past gestational diabetes, a high-risk group the programme should flag); (c) never (not recommended: a current pregnancy or steroid course could create a false onset, and the mention itself would become a feature that predicts it) | `dm_other_dm_texts` | 4b |
| D15 | Home route: at least 8 sessions or at least 8 readings in 14 days? | 8 sessions (4.3). Home BP protocols count measurement occasions, not single cuff readings, and guide 9.3 already collapses readings within 2 minutes into one session. A departure from guide 3.4 ("at least 8 valid readings"), so you sign it off. | the guide's literal 8 readings (on real cuffs that take 2 or 3 readings per sitting, 8 readings could be only 3 or 4 sittings) | `htn_sessions` | 4c |
| D16 | What does the hypertension task predict: loss of control among members controlled at T, or uncontrolled BP within 182 days whether new or already present? And is the 4.3 outcome rule kept as written? | (1) Loss of control, variant B (4.1 item 3): index kiosk reading below 140/90; mean kiosk systolic and diastolic over [T minus 90 days, T] below 140 and 90; the 4.3 rule not completed in that range. It judges control on more than one reading, like the outcome rule itself, and is built from canonical vitals. Its cost: clearly fewer label events and members with an event than variant A (`events_member_count`), for a PPV (i) about equal to variant A's (`htn_construct_options`); it is chosen for the construct (control judged on more than one reading), not for PPV. The 4.3 outcome rule is kept as written. | (1a) variant A: only the index reading below 140/90 (the simplest); (1b) variant C: B plus the visible 90-day home session mean below 135/85 when home sessions exist (adds an exclusion only cuff owners can trigger); (2) keep the first draft's cohort, renamed "uncontrolled BP within 6 months, new or persisting", with the 90-day exclusion kiosk-only or dropped, every result split by baseline control, and Phase 6 compared with the "last kiosk reading" baseline (guide 2.5); its PPV against "truly uncontrolled" is higher, but the model would mostly learn current BP, which the care team already sees (rule 5). The first draft's rule fits neither construct. **Outcome rule, decided with the construct:** keep 4.3 as written (recommended: it is the guide's rule, and PPV on synthetic data is not a pass mark, D17), or strengthen the kiosk route to need a third high kiosk reading, or a 14-day home window meeting the home route, after the pair (fewer false positives from kiosk noise near 140/90, fewer events, and a longer wait to confirm; not measured in step 4a, so step 4c measures it beside the 4.3 rule if you choose it). | `htn_construct_options`, `htn_label_quality`, `events_member_count` | 4c |
| D17 | How are labels judged against the hidden truth, and does any pass mark apply on synthetic data? | (a) Report incident and case PPV from one truth-group table (A, B1, B2, B3, C, D), group B over all kept index dates, sensitivity for each D2 option, NPV and the test-variation reference (section 7). No pass mark against the synthetic truth, written down now so the rules are not tuned to the simulator's noise. Every B1 case and every out-of-band C or D positive is read and explained. Guide 3.5's targets stay for the real-data chart review of 200 members. | (b) case PPV as the only PPV, plus "diabetic before the index" as the exclusion check (hides the onset-timing error, and counts invisible prevalent disease as exclusion failures); (c) PPV 0.90 against the truth as a gate (cannot be reached because of test noise around the threshold, so rules would be tightened for the wrong reason and lose scarce events); (d) a lower synthetic gate such as 0.70 (a number with no source) | `dm_truth_groups`, `dm_noise_band`, `htn_label_quality` | 4b |
| D18 | Do you sign off the adapter's ICD inference rules (`phase3_adapter.md`, teleconsults rule 5; inputs item 14) as the basis for the broad set (D4) and for inferred codes starting a label (D5)? | (a) Sign off as written for the synthetic data, with its known limits (one code per text; "Raised sugars in k/c/o T2DM" gets R73.9). Before labels are built from real data, a clinician-reviewed table of exact texts replaces the patterns. | (b) sign off for exclusion only: inferred codes may exclude (D4) but never start a label, so D5 becomes "only doctor-entered codes"; (c) leave it open: step 4b cannot start | `dm_rule3_inferred` | 4b, 4c |
| D19a | The lab-month rule for glucose labelled mg/dL below 30 (`phase3_adapter.md` section 7 item 1, labs rule 6; inputs item 15) | Keep as written (guide 6.3: infer a unit from that lab's values, never guess per row). | drop every glucose labelled mg/dL below 30 instead of converting it (simpler, but loses the results of a mislabelled lab) | `adapter_glucose_rules` | 4b |
| D19b | Swapped systolic and diastolic: drop, not repair (`phase3_adapter.md` section 7 item 3; inputs item 15) | Drop (guide 9.3). Repairing hides device faults, and dropping lowers only the sensitivity of the hypertension rules, not their PPV. | repair by swapping back | `adapter_swapped_bp` | 4c |
| D19c | An upper limit for glucose stated in mmol/L (inputs item 15) | Drop a stated mmol/L glucose above 40 mmol/L (about 720 mg/dL, above guide 6.5's 600 mg/dL "suspect" limit) as `ambiguous_unit`, built as a small adapter fix PR before 4b, like item 16. Real fasting values typed in mg/dL are almost always 60 or more, so any of them mislabelled mmol/L is caught. | a 50 mmol/L ceiling; no ceiling (a mislabelled "98 mmol/L" becomes 1,766 mg/dL, passes the 2,000 limit and counts as fasting glucose of 126 or more in a label or a D3 exclusion) | `adapter_glucose_rules` | 4b (fix PR first) |
| D20 | When an index date's window runs past the extract date, is it kept if the outcome was already seen, or dropped whatever the outcome? (Leavers are a separate part of the same rule.) | (a) Drop every index date whose window runs past the extract, whatever its outcome; keep guide 3.3 step 5's "outcome before leaving" rule for leavers; report all three label rates (section 6). | (b) keep the first draft's rule (the guide's SQL, which ends enrolment at the current date) at both the extract and leaving, and only report it; the test period's label rate stays inflated; (c) drop every index date without its full window, leavers too: cleanest if leaving is unrelated to risk, departs from guide 3.3 step 5 for leavers as well; survival models (version 2) are the full fix | `censoring`, `events_member_count`, `dm_confirmation_cutoff` | 4b, 4c (wording), 4d |

### 11.2 What each step needs first

- **Before step 4b:** your sign-off of this design, including D18 (it gates D4 and D5), D19a and D19c, and, if D19c is signed, the small adapter fix PR that adds the mmol/L ceiling, merged to main. D5 is decided only after D18.
- **Before step 4c:** D19b, D18 (the hypertension broad set uses inferred I10 codes) and D8. D8's Phase 1 contract change adding `vitals.entry_mode` is done (14 Oct 2026; section 4.3).
- **Not a prerequisite:** inputs item 16 (lab version order) is done (PR #19).
- **After your sign-off:** each decision and its reason goes into DECISIONS.md; the chosen day counts replace "12 months" and "6 months" in CLAUDE.md's task wording; DECISIONS.md also records that the two-minute session averaging, deferred to step 5d, is now built in step 4c as a shared helper (4.3), and that the dating conventions of the two tasks differ (D11).

### 11.3 The evidence (summary)

`scripts/label_options_evidence.py` (written in this step, before your sign-off) uses four synthetic runs of 20,000 members each: the export named on its command line (seed 42, the project's standard seed), seeds 777 and 901 (the seeds the reviewers used, so its numbers can be compared with theirs) and the fresh seed 1213 named in the script (the key `runs` lists them). It generates and adapts any run that is missing, applies the candidate rules, and writes two things. The full evidence, every key named in 11.1 with its per-seed and pooled tables and definitions, goes to `docs/study/label_options_4a.md`. The block below is only a **summary** of it, short enough to read while signing off: for each decision in 11.1 that names evidence keys, one small table of pooled figures (counts added over the four runs) for the recommended option and the other options, copied cell for cell from the full tables by the script, and a pointer to the keys that hold the full tables. Read the study file for per-seed figures, definitions and the keys not summarised here (for example `runs`, which lists the runs themselves, and `dm_flow`, the diabetes cohort flow). DECISIONS.md's list of used seeds, which must never be called fresh again, gains 1213 together with the reviewers' seeds 777, 901, 902, 906 and 917, in this step's PR. Unless a key says otherwise, figures use the recommended option of every decision. It is a measuring tool for this design: step 4b rebuilds the chosen rules with tests.

<!-- BEGIN GENERATED: evidence -->
Generated by `scripts/label_options_evidence.py`, an evidence prototype (not the step 4b code); do not edit by hand. This is a summary: for each decision of 11.1 that names evidence, the pooled figures (counts added over the 4 synthetic runs, 80,000 members; seed 42 and seeds 777, 901 and 1213) for the recommended option and the others, copied cell for cell from the full tables. The full evidence, every key with per-seed rows and definitions, is in `docs/study/label_options_4a.md`, regenerated with this block. Proportions are share (Wilson 95% interval); a sensitivity ends with its denominator ('of N'). 'not measured' marks a figure the evidence does not compute for that option.

#### D1: diabetes index dates and index time

| Index time | Check-ups | Hours from collection to T (median, p90, p99, max) | Own final diabetic-range value hidden at T |
|---|---|---|---|
| latest release of every version visible by the extract (recommended) | 162,055 | 83, 94, 302, 817 | 0 |
| latest release of first versions only | 162,055 | 83, 94, 275, 817 | 43 |

The check-up rule finds 0.887 (0.885 to 0.888) of the 182,713 true check-up days with a visible row; repeat or confirmation days taken as check-ups: 0. Full tables: `dm_checkup_days`, `dm_index_time` in `docs/study/label_options_4a.md`.

#### D2: diabetes window H

| H, days (first-event dating) | Index dates | Label 1 | Label rate | Incident PPV | Incident sensitivity | Members needed for 500 events |
|---|---|---|---|---|---|---|
| 395 (recommended) | 102,858 | 520 | 0.005 (0.005 to 0.006) | 0.433 (0.391 to 0.476) | 0.449 (0.406 to 0.493) of 501 | 76,923 |
| 365 | 106,464 | 356 | 0.003 (0.003 to 0.004) | 0.413 (0.363 to 0.465) | 0.311 (0.271 to 0.355) of 472 | 112,360 |
| 425 | 99,331 | 512 | 0.005 (0.005 to 0.006) | 0.465 (0.422 to 0.508) | 0.440 (0.399 to 0.482) of 541 | 78,125 |
| 455 | 95,828 | 501 | 0.005 (0.005 to 0.006) | 0.471 (0.428 to 0.515) | 0.413 (0.374 to 0.454) of 571 | 79,840 |

Index dates whose next attended check-up falls within 395 days of T: 0.445; with no later check-up while enrolled: 0.417. Full tables: `dm_dating_horizon`, `dm_next_checkup_gap`, `events_member_count` in `docs/study/label_options_4a.md`.

#### D3: lookback of the diabetic-range exclusion

| Lookback L, days | Index dates excluded beyond L = 365 | Share of those truly diabetic at T | Labelled if kept | Positives if kept |
|---|---|---|---|---|
| 455 (recommended) | 438 | 0.100 (0.076 to 0.132) | 259 | 25 |
| 425 | 438 | 0.100 (0.076 to 0.132) | 259 | 25 |

Option (e), the index check-up only: final cohort 103,421, positives 567, share truly diabetic at T 0.004 (0.004 to 0.004); recommended: final cohort 102,858, positives 520. Index dates with the previous attended check-up within 455 days before T: 0.439; with no previous check-up: 0.427. Full tables: `dm_prev_checkup_lookback`, `dm_d3_extra_exclusions` in `docs/study/label_options_4a.md`.

#### D4, D4a, D4b, D4c: code, text and drug lists

| Lists | Diabetes: excluded index dates | Diabetes: label 1 | Hypertension at risk by code, index dates (members) | text only | two core-class dispensings only | multi-use classes only |
|---|---|---|---|---|---|---|
| 2.1 lists, D4a yes, D4b no, D4c no (recommended) | 12,924 | 520 | 56,122 (8,432) | 0 (0) | 35 (33) | 0 (0) |
| draft lists (E11 and I10 only) | 12,924 | 520 | not measured | not measured | not measured | not measured |
| 2.1 lists, D4c yes | as above | as above | 56,122 (8,432) | 0 (0) | 35 (33) | 0 (0) |

Diagnosis rows with prefix E14: 0; I15: 0 (none in the synthetic data, so D4a and D4b change no figure here). Full tables: `lists_codes_texts_drugs` in `docs/study/label_options_4a.md`.

#### D5: inferred codes starting rule 3

| Option | Final-cohort positives | Incident PPV |
|---|---|---|
| inferred codes may start rule 3 (recommended) | 520 | 0.433 (0.391 to 0.476) |
| only doctor-entered codes | 483 | 0.451 (0.408 to 0.496) |

Rule-3 positives by truth group: entered code 90 (A 18, B 19, C 14, D 39); inferred code 38 (A 7, B 4, C 7, D 20). Full tables: `dm_rule3_inferred` in `docs/study/label_options_4a.md`.

#### D6: drugs that may start rule 4

| Rule 4 drug list | Final-cohort positives |
|---|---|
| D6 list (recommended) | 520 |
| as drafted (any A10 pair, at least one line not metformin) | 520 |

Positives resting on rule 4 alone (lost if rule 4 is dropped): 0. Index dates excluded only by metformin: 514, of which the truth has PCOS metformin only at T: 464. Full tables: `dm_gap_options`, `dm_exclusions_by_class`, `dm_metformin_only` in `docs/study/label_options_4a.md`.

#### D8: manual home BP entries

| Home readings (members with any manual reading) | Index dates | Label 1 | Label rate | PPV (i) | Sensitivity (i) |
|---|---|---|---|---|---|
| manual left out (D8) (recommended) | 1,382 | 402 | 0.291 (0.268 to 0.315) | 0.580 (0.531 to 0.627) | 0.485 (0.441 to 0.530) of 480 |
| manual included | 1,248 | 407 | 0.326 (0.301 to 0.353) | 0.550 (0.502 to 0.598) | 0.561 (0.512 to 0.609) of 399 |

Share of home readings that are manual: 0.095; final-cohort positives, manual left out 6,959, included 6,964. Full tables: `htn_manual` in `docs/study/label_options_4a.md`.

#### D9: hypertension index dates

| Candidate kiosk readings per member per Indian half-year | 1 | 2 | 3 | 4 or more |
|---|---|---|---|---|
| member-half-years of included members | 197,318 | 106,150 | 45,780 | 37,062 |
| the same, at-risk index dates | 12,387 | 7,923 | 4,474 | 3,228 |

Check-up days with a same-day kiosk reading: 0.990 (0.989 to 0.990). The one-per-year and every-visit options are not measured separately. Full tables: `htn_index_timing` in `docs/study/label_options_4a.md`.

#### D11: onset dating

| Diabetes dating | H, days | Index dates | Label 1 | Incident PPV | Incident sensitivity | Cut-off drops |
|---|---|---|---|---|---|---|
| first event (recommended) | 395 | 102,858 | 520 | 0.433 (0.391 to 0.476) | 0.449 (0.406 to 0.493) of 501 | 76 |
| confirmation | 395 | 102,933 | 345 | 0.490 (0.438 to 0.542) | 0.334 (0.294 to 0.376) of 506 | not used |
| confirmation | 455 | 95,848 | 492 | 0.476 (0.432 to 0.520) | 0.410 (0.370 to 0.451) of 571 | not used |
| confirmation | 485 | 92,302 | 494 | 0.484 (0.440 to 0.528) | 0.400 (0.361 to 0.439) of 598 | not used |

Leakage test 1 (labelled index dates with member onset at or before T), final cohort: DRAFT 16, RECOMMENDED 0. Hypertension final-cohort positives dated at completion (recommended): 6,959; if readings at or before T may help: 7,333. Full tables: `dm_dating_horizon`, `dm_member_onset_check`, `dm_confirmation_cutoff`, `htn_index_timing` in `docs/study/label_options_4a.md`.

#### D12: maximum gap of a confirming pair

| Option | Final-cohort positives | Incident PPV | Incident sensitivity | Cut-off drops |
|---|---|---|---|---|
| every gap 90 days (recommended) | 520 | 0.433 (0.391 to 0.476) | 0.449 (0.406 to 0.493) of 501 | 76 |
| rule 1 at 180 days (L = 455) | 524 | not measured | not measured | 100 |
| rule 1 at 455 days (L = 455) | 541 | not measured | not measured | 159 |
| rule 1 no limit (L = 455) | 542 | not measured | not measured | 294 |
| rule 4 at 30 to 180 days | 520 | not measured | not measured | 76 |
| rule 3 confirmed at or up to 90 days after the consult | 422 | 0.488 (0.441 to 0.536) | 0.412 (0.370 to 0.456) of 500 | not measured |

Full tables: `dm_gap_options`, `dm_pair_gaps`, `dm_rule3_inferred` in `docs/study/label_options_4a.md`.

#### D13: members diabetic at joining

| Option | Index dates | Label 1 | True onsets caught (A, label 1) | Prevalent positives left (B) | Incident PPV | Incident sensitivity |
|---|---|---|---|---|---|---|
| (a) onset dated at joining (recommended) | 102,858 | 520 | 225 | 93 | 0.433 (0.391 to 0.476) | 0.449 (0.406 to 0.493) |
| (b) 90 days of history | 93,749 | 475 | 204 | 86 | 0.429 (0.386 to 0.474) | 0.449 (0.404 to 0.495) |
| (c) 180 days | 81,933 | 404 | 178 | 72 | 0.441 (0.393 to 0.489) | 0.442 (0.394 to 0.490) |
| (d) an earlier check-up | 49,866 | 241 | 115 | 34 | 0.477 (0.415 to 0.540) | 0.451 (0.391 to 0.512) |
| (e) no rule | 102,879 | 536 | 225 | 109 | 0.420 (0.379 to 0.462) | 0.449 (0.406 to 0.493) |

Full tables: `dm_joining_options` in `docs/study/label_options_4a.md`.

#### D14: gestational or steroid-induced diabetes

| Option | Index dates excluded |
|---|---|
| (a) a mention in the 365 days before T (recommended) | 0 |
| (b) any mention at any time | 0 |

Diagnosis rows by text group: type 1 text 0; gestational text 0; steroid-induced text 0; pregnancy text 0. Full tables: `dm_other_dm_texts` in `docs/study/label_options_4a.md`.

#### D15: home route: sessions or readings

| Pooled | Windows with 8 readings but under 8 sessions | Labels that differ (labelled under both, before sampling) | Change in final-cohort positives, readings minus sessions |
|---|---|---|---|
| 8 sessions (recommended) against 8 readings | 1,423 | 14 | 0 |

Full tables: `htn_sessions` in `docs/study/label_options_4a.md`.

#### D16: hypertension construct

| Option | Final cohort | Label 1 | Label rate | PPV (i) | Sensitivity (i) | Members needed for 500 members with an event |
|---|---|---|---|---|---|---|
| variant B (recommended) | 22,413 | 6,959 | 0.310 (0.304 to 0.317) | 0.571 (0.559 to 0.582) | 0.517 (0.506 to 0.528) of 7,680 | 8,838 |
| first draft (rule not completed in the 90 days before T) | 31,421 | 11,904 | 0.379 (0.374 to 0.384) | 0.384 (0.375 to 0.392) | 0.508 (0.498 to 0.519) of 8,986 | 6,661 |
| variant A (index reading below 140/90) | 28,208 | 10,454 | 0.371 (0.365 to 0.376) | 0.566 (0.557 to 0.576) | 0.559 (0.550 to 0.568) of 10,594 | 7,067 |
| variant C (B plus home mean) | 21,544 | 6,406 | 0.297 (0.291 to 0.303) | 0.574 (0.562 to 0.586) | 0.506 (0.495 to 0.518) of 7,267 | 9,438 |
| option 2, kiosk-only exclusion | 33,884 | 13,993 | 0.413 (0.408 to 0.418) | 0.377 (0.369 to 0.385) | 0.538 (0.529 to 0.548) of 9,805 | 6,295 |
| option 2, no exclusion | 39,327 | 16,417 | 0.417 (0.413 to 0.422) | 0.330 (0.323 to 0.337) | 0.517 (0.507 to 0.526) of 10,488 | 6,112 |

PPV (i) and sensitivity (i) are against true loss of control. Full tables: `htn_construct_options`, `htn_label_quality`, `events_member_count` in `docs/study/label_options_4a.md`.

#### D17: judging labels against the truth

| Diabetes rule set | Label 1 | A | B1 | B2 | B3 | C near | C later | D | Incident PPV | Case PPV |
|---|---|---|---|---|---|---|---|---|---|---|
| recommended rules | 520 | 225 | 2 | 0 | 91 | 29 | 35 | 138 | 0.433 (0.391 to 0.476) | 0.612 (0.569 to 0.652) |
| first draft rules | 637 | 259 | 18 | 16 | 101 | 28 | 37 | 178 | 0.407 (0.369 to 0.445) | 0.619 (0.580 to 0.655) |

Diabetes C or D positives whose first abnormal result lies within the test noise band: 0.970 (0.937 to 0.986). Hypertension (variant B): PPV (i) 0.571 (0.559 to 0.582), sensitivity (i) 0.517 (0.506 to 0.528) of 7,680. Full tables: `dm_truth_groups`, `dm_noise_band`, `htn_label_quality` in `docs/study/label_options_4a.md`.

#### D18: the adapter's ICD inference rules

| Pooled | Members with an inferred E11 | Truly diabetic at the consult | Positives, D5 yes | Positives, D5 entered only |
|---|---|---|---|---|
| (a) sign off as written (recommended) | 1,134 | 0.927 (0.910 to 0.941) | 520 | 483 |

Option (b) gives the 'D5 entered only' figures. Full tables: `dm_rule3_inferred` in `docs/study/label_options_4a.md`.

#### D19a, D19c: glucose unit rules

| Pooled | Glucose rows converted by the lab-month rule | Stated mmol/L, converted | Dropped as ambiguous_unit | Positives whose onset pair uses a converted value | D3 exclusions resting only on a converted value |
|---|---|---|---|---|---|
| lab-month rule as written (recommended) | 2,619 | 9,181 | 57 | 33 | 187 |

Raw glucose rows stated in mmol/L: above 30 1; above 40 0; above 50 0. Full tables: `adapter_glucose_rules` in `docs/study/label_options_4a.md`.

#### D19b: swapped systolic and diastolic

| Swapped systolic and diastolic | Hypertension final-cohort positives |
|---|---|
| drop (recommended) | 6,959 |
| repair by swapping back | 7,012 |

Readings lost: kiosk 4,867 (repairable 2,457), home 14,331 (manual entries 14,331); hypertension labels that change with repair: 57. Full tables: `adapter_swapped_bp` in `docs/study/label_options_4a.md`.

#### D20: windows past the extract and leavers

| Task | D20 | Label rate [positives of index dates] | Index dates dropped | Events lost | Last kept index date |
|---|---|---|---|---|---|
| diabetes | a (recommended) | 0.005 (0.005 to 0.006) [520 of 102,858] | 45,755 | 27 | 2025-08-31 |
| diabetes | b | 0.005 (0.005 to 0.006) [547 of 102,885] | 45,728 | 0 | 2026-05-22 |
| diabetes | c | 0.005 (0.005 to 0.005) [506 of 102,844] | 45,769 | 41 | 2025-08-31 |
| hypertension | a (recommended) | 0.310 (0.304 to 0.317) [6,959 of 22,413] | 11,563 | 788 | 2026-04-01 |
| hypertension | b | 0.324 (0.318 to 0.330) [7,378 of 22,792] | 10,775 | 0 | 2026-09-10 |
| hypertension | c | 0.303 (0.297 to 0.309) [6,724 of 22,195] | 11,937 | 1,162 | 2026-04-01 |

Diabetes members needed for 500 events at H = 395: (a) 76,923; (b) 73,126; (c) 79,051. Full tables: `censoring`, `events_member_count`, `dm_confirmation_cutoff` in `docs/study/label_options_4a.md`.
<!-- END GENERATED: evidence -->

## 12. Steps after your sign-off

| Step | Content | Its check | Needs first |
|---|---|---|---|
| 4a (this step) | this design and `scripts/label_options_evidence.py` | the evidence (full and summary) is generated from code; you decide D1 to D20 | none |
| 4b | diabetes: the 2.1 lists in config, check-ups and index times, exclusions, the member phenotype table, labels, flags (D13, `glucose_tested_in_window`) | rules tested on hand-built members (section 8 tests 5 to 7); a test checks the config holds exactly the 2.1 lists; the truth treatment flags of 7.4 derived and unit-tested; the section 7 truth report produced from code, with every B1 case and every out-of-band C or D positive explained | sign-off; D18, D19a, D19c and its adapter fix PR |
| 4c | hypertension: the shared session helper, the at-risk set, index dates, labels | the same kind of tests (section 8 test 8); the truth treatment flags of 7.4; the section 7 truth report produced from code, with unexpected positives read and explained; label rates, PPV and sensitivity by cuff ownership; the kiosk-only label; the label with manual entries included; the first draft's at-risk rule beside the chosen one | D8 (and its contract PR), D18, D19b |
| 4d | the cohort flow tables, follow-up and label-step drops, one-per-period sampling | every count comes from code; the censoring reports of section 6; the metformin report (3.2); label events in the final cohort at 20,000 members for each task, with a 95% interval, and the members needed for 500 development events (guide 3.2), scaled in code because members are independent. Then you decide the member count (DECISIONS.md, 14 Oct 2026) and AkosMD is asked for its real member count (inputs item 13); step 6a revisits the count once the split fixes the share kept for testing. | 4b, 4c |
| 4e | leakage tests (section 8) and planted bugs | all pass in CI: the Phase 4 check | 4d |

Steps 4b to 4e follow the same process as before: tests alongside the code, planted bugs, the integration test, an independent review and a second agent judging each suggestion.

## 13. Questions to test yourself

1. Why is the diabetes index date a check-up and not every lab test? What would the model learn otherwise?
2. Why must D3's lookback be at least the longest confirmation gap of rule 1? Draw the case that goes wrong if it is shorter.
3. A member has an abnormal HbA1c 20 days before the window ends and no repeat. When is the label 0, and when is the index date dropped? Why not always 0?
4. Why does the extract date drop positives as well as negatives, while leaving does not?
5. What is the difference between incident PPV and case PPV, and why is the stricter one the headline?
6. Why does the hypertension task require BP to be controlled at the index, and what bias does selecting on a low reading bring?
