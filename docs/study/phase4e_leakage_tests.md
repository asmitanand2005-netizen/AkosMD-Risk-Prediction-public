# Study notes: step 4e, the leakage tests (the Phase 4 check)

## What was built
| File | What it does |
|---|---|
| `tests/labels/test_leakage.py` | Design section 8 tests 1 to 4 on a synthetic export run through the adapter: no prevalent case is labelled; every event behind a label 1 comes after T and is visible by the extract; each label reads only its own sources; the cut-time test for both cohorts; every label-table column is listed as never taken from a label table |
| `src/akosmd_risk/labels/banned.py` | Every label-table column except the member and the index time, documented as never taken from a label table; Phase 5 reads cohort files only through an allow-list (member, index time, label) |
| `scripts/plant_leakage_bugs.py` | Plants 22 leaks and slips, each in a temporary copy of the code, and reports which tests catch each (test 9) |

Tests 5 to 8 (hand-built members: temporary rises, other diabetes types, amendments, the diabetes and hypertension cases) were written with steps 4b and 4c, in `test_diabetes.py` and `test_hypertension.py`. Test 7 (vi), an FBS, PPBS and HbA1c day, waits for post-prandial glucose to be mapped (D1). The other half of test 4 (the label code never opens the raw files or the truth) is in `test_diabetes_pipeline.py`. Test 9: `scripts/plant_leakage_bugs.py` plants 22 bugs, each in a temporary copy of the code; all 22 fail the label tests and the unbugged copy passes. One of them (item 4 reading only first versions) is a version slip, not a look-ahead, so the cut-time test cannot see it; a hand-built test of item 4 catches it.

## Key ideas
- **The cut-time test.** Pick a moment C. Compare the data with a "cut" version where everything released after C is removed, and again a "future" version, where everything released after C is changed to the worst case, with the same cut version. Any index date at or before C must get the same inclusion, exclusion and at-risk decision. If it does not, some rule looked past its index time. Leaving dates after C move only in the cut version, so a rule that peeks at a future leaving date is caught too.
- **Leaks hide in the gap between the two timestamps.** A row that happened before C but was released after it is exactly what a rule reading `event_time` instead of `available_time` would wrongly use. Real exports have few such rows near any given C (consults close and kiosks sync within hours), so the test injects them for every member: a diabetic HbA1c pair, a known-case consult, a glucose-lowering dispensing and two high kiosk readings, released one second after C. A first version caught 9 of 22 planted bugs; with both comparisons, the injected rows (including type 1, gestational and corrected results) and hand-built tests at the extract, all 22 fail.
- **One way only.** A check-up whose last result arrives after C has its index time after C, so it is compared only from the future data to the cut data, never back.
- **Labels may look ahead; cohorts may not.** Inclusion, exclusions and the at-risk checks are fixed at T. Only the label, its follow-up drops and the lottery may use later data, and nothing they use reaches a feature: Phase 5 takes only member_id, index_time and label from a cohort file.

## Questions to test yourself
1. Explain the cut-time test in your own words. Why compare only index dates at or before C?
2. Why does the test add rows that happened before C but were released after it? What bug would it miss without them?
3. Which planted bugs did the test catch, and which part of the two-timestamp rule does each break?
4. Why may the label use rows after T while the exclusions may not?
5. Why does Phase 5 read only member_id, index_time and label from a cohort file, even though columns such as age are known at T?
6. Why must the injected rows pass validate()? What went wrong when one did not?
