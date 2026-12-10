# Fix: missing sex in the contract (21 Oct 2026)

Files: `src/akosmd_risk/schema.py` (`members.sex` no longer required), `src/akosmd_risk/adapters/akosmd_v0/members.py`, `src/akosmd_risk/features/labs.py` (`egfr_last`), `src/akosmd_risk/labels/cohort.py` (`describe_at_index`), `configs/features.yaml`, tests in `tests/test_schema.py`, `tests/adapters/test_members.py`, `tests/adapters/test_full_run.py`, `tests/features/test_lab_features.py`, `tests/labels/test_cohort.py`. Decisions: `DECISIONS.md`, 21 Oct 2026 (your decision of 16 Oct). Design: `docs/design/phase3_adapter.md` (members), `docs/design/phase5_features.md` (`lab_egfr_last`, `demo_male`).

## What changed and why

1. **The contract.** Sex was a required column, so the adapter dropped any member whose gender was not M or F, and with them every lab, reading, order and consult they had (`member_dropped`). A member recorded as other, or whose sex was simply not filled in, would vanish from both cohorts. Now `sex` may be null. A non-null value must still be M or F, so `validate()` still catches an adapter that passes "Other" through instead of turning it into null.
2. **The adapter.** M, Male, F and Female (any case, any spaces) map as before. Anything else, blank included, becomes null and the member is kept. Values that are not blank are counted in the run's unknown values so a person can see them (a new spelling of "female" would show up there too). When one reference has several valid rows, a row with a recorded sex is kept ahead of one without. The review found why: before, a blank first row was dropped, so a later "F" row won; once blank became valid, the blank row would have won and hidden the "F".
3. **eGFR.** CKD-EPI 2021 has one formula for men and one for women. Without a sex there is no correct answer, and guessing gives the wrong formula for about half of the members, so the feature is missing. Its missingness indicator then means "no eGFR". The models will see the indicator, so a member with no recorded sex is treated like a member with no creatinine for this one feature.
4. **The cohort report.** The share of women counted null as "not F", that is as a man. Now it is the share among members whose sex is recorded, like the other shares in that table.

## How it was checked

- Each change has a test that fails on the old code, and 10 planted bugs were all caught. The as-of bug runner gains one more (91).
- An end-to-end test turns 20 synthetic members with a creatinine result into "Other": every raw row is still used, `validate()` passes, the labels and every other feature are identical, and their eGFR is missing.
- Seed 42 at 20,000 members: the synthetic export never writes another value, so canonical tables, cohorts, features and reports are byte-identical.

## Questions to test yourself

1. Why is "null" better than a third value such as "O" in this contract? What would each downstream rule have to decide for a third value?
2. Before this fix, what happened to the labs and consults of a member whose gender was blank? Which drop reason did they get, and why that one rather than `unknown_member`?
3. Why is eGFR missing rather than computed with the male formula, or with the average of the two?
4. The missingness indicator for eGFR now has two causes. Could that mislead a model? How would you check?
5. Why does `validate()` still refuse "O" in the sex column even though the adapter is meant to turn it into null?
6. Why can no label change from this fix? Name the label rules that could have read sex and check that they do not.
7. A member has two rows, the first with a blank gender and the second with "F". Which row is kept, and why does the rule rank by recorded sex rather than filling the blank from the second row?
8. The synthetic data has no member with a missing sex. What does that mean for how far you can trust this path, and what tests cover it instead?

## Follow-up: missing sex in the synthetic export (21 Oct 2026)

`export.gender_not_recorded` (0.5%, an assumption) writes a blank, "Other", "Not specified" or "Prefer not to say" gender for some members, drawn from new row-hash names so nothing else is re-rolled. At seed 42 that is 103 of 20,000 members: their eGFR is missing, the female shares move slightly, and the step 4b and 4c reports gain a "sex not recorded" group. Labels and cohorts are identical. A test runs the export at rates 0 and 0.5 and checks that only the gender text changes.

9. Why does a new random draw use a new row-hash name rather than an existing one such as `gender_m`? What would go wrong with `gender_m`, and which test catches it?
10. The truth file keeps the true sex for these members. Why is that right for a truth file, and which tests rely on it?
