# Inputs for step 4a (label rules)

Step 4a writes the label rules on paper for your clinical sign-off, before any label is built. This page collects everything earlier phases handed to it, so nothing is forgotten. Each item names where it came from.

## Starting drafts
- **The guide's proposed label rules** (guide 3.4) and its **label validation** step (guide 3.5: check a sample of labels against clinician review, target PPV about 0.90). 4a starts from these.
- **The draft hypertension task** (design `phase2_disease_model.md`, section 6.4): the members at risk are those on treatment; the outcome is uncontrolled BP shown by 8 or more home readings in 14 days, or two kiosk readings at least 7 days apart.

## Diabetes onset
1. **Confirmation.** Single diabetic results are often not repeated at the next visit (42% to 48% are, at calibration); labels should require confirmation (design `phase2_disease_model.md`, section 10).
2. **Horizon.** With yearly check-ups (365 days plus or minus 30), a strict 12-month window misses about half of follow-up tests; a grace period or a horizon tied to the next check-up changes the events available a lot (DECISIONS.md, 14 Oct 2026, member count).
3. **Amended lab results.** Rows sharing member, LOINC and collection time are versions of one sample; labels should use the final version **visible by the extract date** (the same rule as item 11; Phase 3 design, labs rule 8).
3a. **Metformin alone is not diabetes** (design section 5.4): some women with prediabetes get metformin for PCOS. The canonical prescriptions table has no indication column, so 4a must decide how treatment evidence may count (for example only with a diabetic lab result or code).
3b. **Labels must not restate pre-diagnosis signals** (design section 7a notes): a "raised sugars, repeat test advised" consult or a repeat test comes before a diagnosis; a label built from them would teach the model to recognise the care process, not the disease.
4. **Temporary glucose rises** (for example during steroid courses): test the label rule with a hand-built member whose glucose rises for a week (step 4b; DECISIONS.md, 14 Oct 2026).
5. **Lab values from a mislabelled lab.** Every glucose labelled mg/dL up to 45 becomes usable only when its lab-month's results are in (Phase 3 design, labs rule 6). Known limit: one late report (an amendment, or a mistyped release time) delays its whole lab-month; values only ever become usable later, never earlier. Step 5b's "change the future" check must therefore compare canonical rows with available_time after T, not edit raw rows.

## Diagnosis codes
6. **Two code sets** (decided 14 Oct 2026). (The strict set's "treatment evidence" is subject to item 3a.) The adapter leaves doubtful text uncoded (negation, rule-out, family history, look-alike conditions), which is right for **starting** a label: a false E11 or I10 would be a false label. But for **excluding** members already diagnosed, a broad set is needed: texts such as "HTN not controlled", "k/c/o HTN, not on regular meds" or "Known case of DM II, no complications" mean known disease, and missing them would let existing disease count as a new onset, inflating results (rule 5). 4a defines:
   - a **strict set** for label onset (doctor-entered or confidently inferred codes, plus lab and treatment evidence);
   - a **broad set** for exclusion (any mention of known diabetes or hypertension in the kept text, including the uncoded texts the adapter reports).
   The raw text (`dx_text`) is kept in the canonical table, so both can be built.
7. **Inferred codes.** Whether codes the adapter inferred from text (`icd_inferred`) may start a label at all (Phase 3 design, teleconsults rule 5).
8. **Type 1, gestational and steroid-induced diabetes** are not type 2; the adapter leaves them uncoded. 4a should decide whether they exclude a member.

## Hypertension
9. **Uncontrolled hypertension**: one high reading or several; kiosk only or home readings too (home thresholds are lower, guide 3.4); over what period. The "8 home readings" count depends on how readings within 2 minutes are grouped into one BP session (guide 9.3, deferred to step 5d) and on manual home entries (noted by the adapter).
9a. **Cuff-ownership bias** (design section 6.4, "the main bias to watch in Phase 4"): diagnosed members are far more likely to own a home cuff, so a home-reading outcome is seen mostly in people already known to the programme.
10. **Treatment in the truth file.** The truth file's `on_treatment` includes statin-only and PCOS metformin months; split it into diabetes and BP treatment before using it to check labels (step 2e review). The truth file is never a label input.

## Data available at the label date
11. **Rows visible after the extract.** A few rows in labs, kiosk, home BP and teleconsults become visible after the window's end; labels should use only rows visible by the extract date (DECISIONS.md, 14 Oct 2026, pharmacy timing).
12. **Pharmacy orders** count from their delivery date (DECISIONS.md, 14 Oct 2026).

## Afterwards
13. **Member count**: count real label events at 20,000 members under the 4a rules and scale up (members are independent); develop the diabetes model at that size. Ask AkosMD for its real member count (DECISIONS.md, 14 Oct 2026).

## Sign-offs still open before labels are built
14. The ICD inference rule set (Phase 3 design, teleconsults rule 5).
15. Design `phase3_adapter.md` section 7, items 1 and 3 (the lab-month glucose rule and not repairing swapped BP). The upper limit for glucose stated in mmol/L (40) was signed off 14 Oct 2026 (step 4a decision D19c) and built.

## A fix due before step 5b (done 14 Oct 2026)
16. **Version order of lab results.** A value whose usability waits for its lab-month (the glucose unit rules) can become available after a later correction of the same sample, and a 30 to 45 value in a month later judged mmol/L is visible before that judgement (a small look-ahead). One small change before the as-of engine: delay every value whose fate depends on the month, drop any version made usable no earlier than a later-released one, update the answer key, and test that kept versions become available in release order (step 3 review of 14 Oct 2026).
