# Fix: outside review 4 of the Phase 5 features (21 to 22 Oct 2026)

Files: `src/akosmd_risk/schema.py` (`birth_date_not_midnight`), `tests/test_schema.py`, `tests/features/test_asof.py`, `tests/features/test_lab_features.py`, `tests/features/test_vitals_features.py`, `scripts/plant_asof_bugs.py`, `docs/design/phase5_features.md` (rule 4, section 2, section 7), `docs/data_dictionary.md` (regenerated). The review: `docs/reviews/outside_review_4_features.md`. The judgement: `DECISIONS.md`, 21 Oct 2026.

## What changed and why

An outside AI reviewed the features at step 5d. A second agent reproduced every claim on the current code before anything was changed. It found no leak.

1. **Birth dates must be midnight UTC.** Ages are counted on the Indian calendar day from the stored date of birth. A date of birth stored as Indian midnight (18:30 UTC the day before) passed `validate()` and made a member a year older a day early, which moves eGFR and the age-21 cut of D10. The contract already said "midnight UTC"; now `validate()` checks it (31 checks).
2. **Tests name the error they expect.** A bare `pytest.raises(ValueError)` passes for any ValueError. One bad catalogue trips two checks, so the test would still pass if the wrong one fired first. Each now gives `match=`.
3. **The glucose features' catalogue codes are pinned.** Four features read the HbA1c and FPG codes from `configs/labels.yaml`; their catalogue `concept` only documents them. A test now fails if the two disagree.
4. **Home sessions are built after the window cut.** A sitting that straddles the window's start keeps only its readings inside and is regrouped from them, as the labels do. This is a design choice (building over all history would make features and labels disagree near a window edge), so it is now written in the design and pinned by a test and a planted bug (92 in all).
5. **A missing flag that is mostly a clock.** `lab_days_between_glucose_tests_missing` is 1 whenever there is no earlier glucose test, as at a first check-up (about 48% of diabetes index dates at seed 42). Under a time split, training years will have more of these than test years, so steps 6a and 7c will report it per period.

Deferred, with where each went (`docs/NEXT.md`): date-only lab times (real-data adapter), a gap test per family (the step 5f change-the-future test at gap 15), extreme kiosk slopes (clipping in step 6c). Your decisions (22 Oct): C1 keeps the one-day rule (AkosMD is asked how often a check-up's tests are split across days). C2 is built in a follow-up PR: `lab_glucose_tests_n` now counts only glucose tests collected before the index sampling day, the same anchor as `lab_days_between_glucose_tests`, through one shared helper. The index check-up's own tests mostly measured which package the lab ran, which varies by employer. At seed 42 the count's median falls from 2 to 0.

## Questions to test yourself

1. A date of birth stored as 1980-04-30 18:30 UTC: what age does the code give on 30 Apr 2024 in India, and why?
2. Why is a bare `pytest.raises(ValueError)` a weak test? Give the case in this project where it would hide a bug.
3. Why do the glucose features read their codes from `labels.yaml` instead of their own catalogue entry, and what does the new test protect?
4. Readings at 10 seconds before a 30-day window and 60 and 130 seconds after its start: how many sessions are inside the window, what is the session's mean, and what would the other order give?
5. Why can a missing indicator "be a clock", and why does that matter more under a time split than under a random split?
6. Which of the review's items were not fixed now, and why is each one better handled later?
7. Why does leaving out the index check-up's own tests remove a hidden employer signal? Which design rule keeps the employer out of the features?
8. Why do the glucose count and the days-between feature share one helper for the index day, and what would go wrong if each computed it on its own?
