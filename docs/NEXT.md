# What comes next

The work queue and open decisions, kept in the repository so that every session (on the laptop or in the
cloud) starts from the same place. Update this file in the same PR as the work it describes. The reasons
behind each decision are in `DECISIONS.md`; this file only says what is open and in what order.

Last updated: 4 Nov 2026.

## Open pull requests
- None. The pandas 3.1 fix for the Python 3.11 CI job merged on 4 Nov (#69); both CI jobs pass.

Merged on 21 Oct: #36 (adapter second pass), #37 (label texts), #38 (this file), #39 (generator fixes from
outside review 2), #40 (no second RAAS blocker), #41 (missing sex in the contract) and #42 (missing sex in the
synthetic export); on 22 Oct #43 (outside review 4), #44 (C2), #45 (kiosk visits and the slope through visit means), #46 (step 5e), #47 (step 5f), #48 (outside review 5 brief), #49 (negation reach), #50 (negative history lists), #51 (step 6a design) and #52 (step 6a); on 23 Oct #53 (step 6b), #54 (step 6c), #55 (step 6d), #56 (Phase 6 sign-off), #57 (Phase 7 design), #58 (step 7a), #59 (step 7b), #60 (the signed plan), #61 (step 7c) and, on 24 Oct, #62 (step 7d); on 2 Nov #63 (Phase 8 design), #64 (LF line endings) and #65 (frozen models
rebuilt); on 3 Nov #66 (step 8b), #67 (step 8c) and #68 (queue and status); on 4 Nov #69 (pandas 3.1
fix). #41 to #60 were merged without CI, on local full-suite runs, while the account's GitHub
Actions minutes were used up.

## The queue, in order
1. **Generator PRs**: #39 and #40 merged. The Windows-laptop check is done: all golden digests and the full
   suite passed locally on 22 Oct.
2. **Missing sex in the contract**: merged (#41).
3. **Missing sex in the synthetic export**: merged (#42).
4. **Outside review 4** (features): done (#43, and C2 in #44; DECISIONS 21 and 22 Oct). The deferred items are
   filed under queue items 5, 7, 8 and the real-data adapter.
5. **Kiosk visits within 10 minutes are one visit**: merged (#45), with the kiosk slope through visit means.
6. **Step 5e**, medication features (design section 4 and 5; F12's steroid orders in the generator): merged (#46).
7. **Step 5f**, demographics, diagnoses and the change-the-future test (the Phase 5 check): merged (#47). It has
   the `demo_male` missing indicator (the user's decision of 21 Oct) with a test that it and the eGFR
   indicator together tell the cause apart, and the change-the-future test runs at gaps 0 and 15.
8. **An outside review of Phase 5**: optional, in the background; it no longer blocks Phase 5 (signed off 22 Oct).
   If it is run: the brief is `docs/reviews/outside_review_5_brief.md`; build the bundle with
   `python scripts/make_review_bundle.py --out <file>` and give it to the outside reviewer. Save the answer as
   `docs/reviews/outside_review_5_features.md`; a second agent then judges every item against the current code,
   as for outside review 4. For Phase 6: steps 6a and 7c report the missing share of
   `lab_days_between_glucose_tests` per split period (design section 2); step 6c clips slopes at
   training-fold percentiles fitted inside cross-validation (outside review 4, C5).
9. **Negation-reach PR**: PR open. The cases left out of #37 and listed in DECISIONS on 16 Oct (same-item negation
   hiding a known case, negation crossing out of a non-disease item, the 15-character window, comma-less
   templates, decimals breaking the carry), plus the user's decision of 21 Oct (option B): a bare disease after
   a comma is a finding, so "No HTN, T2DM" counts as diabetic and "No DM, HTN" counts as hypertension. This
   reverses the list rule of PR #24 and #32 (a label-text change). Merged (#49). The user's decision of 22 Oct
   then restored a list rule for negative past-history lists (#50): a list after "No h/o", "No history of",
   "No k/c/o", "Not a k/c/o", "Nil" or "Denies" (these two only straight before a disease word), or a "No" list
   of three or more disease words, negates every disease in it; the list continues only into items made of
   disease words alone ("No h/o HTN, URTI, T2DM" keeps the diabetes); option B stands for a bare two-item
   negation.
10. **Phase 6** (signed off Phase 5 on 22 Oct): design merged (#51), G1 to G7 accepted 22 Oct. Step 6a merged
   (#52): the 212,500-member population in five chunks, the split, the lock and the loader. Step 6b (rule baselines,
   `docs/study/baselines_6b.md`) merged (#53). Step 6c (logistic regression, `docs/study/logistic_6c.md`) merged (#54).
   Step 6d (LightGBM, `docs/study/lightgbm_6d.md`; design note `docs/design/phase6d_lightgbm.md`) merged (#55).
   Phase 6 signed off by the user on 23 Oct: logistic regression is the main model for both tasks, LightGBM the
   pre-declared secondary model.
11. **Phase 7** (evaluation): the design (`docs/design/phase7_evaluation.md`, J1 to J11) signed off by the user on
   23 Oct, every recommendation accepted (#57). Step 7a (the evaluation module, `docs/study/evaluation_dev_7a.md`)
   merged (#58). Step 7b (the development-side too-good checks and the freeze; `docs/study/freeze_7b.md`) merged
   (#59); the validation plan `docs/validation_plan_7.md` signed by the user on 23 Oct (#60). Step 7c done on 23 Oct:
   the test set opened once (`docs/study/test_report_7c.md`); both main models pass every criterion; two hypertension
   sensitivity gaps fail (home BP users, age) (#61). Step 7d (the Phase 7 check, `docs/study/test_check_7d.md`) done
   on 23 Oct: 5 of 7 judged stress tests pass (failed: diabetes with the latest labs removed; hypertension with BP
   noise); the diabetes too-good flag is explained by the truth comparison; the hypertension gaps are mostly data
   (home BP) and base rate (age) (#62). Phase 7 signed off by the user on 24 Oct (both recommendations accepted).
12. **Phase 8** (explanations and model cards): the design (`docs/design/phase8_explanations.md`, K1 to K9) signed
   off by the user on 2 Nov, including the review's changes to K4, K6 and K8 (#63). Step 8b built (3 Nov;
   explanations, reason texts and the clinical-sense check, which is the Phase 8 check): it passes with three
   mismatches whose causes code shows, signed off by the user (`docs/study/explanations_8b.md`,
   `docs/study/mismatch_causes_8b.md`); reason texts approved. Independent review of 8b applied (all 113 review
   samples now explained; family members reported; the refill mechanism and an adjusted HbA1c and eGFR comparison
   added); the user decided its four questions on 3 Nov (below); merged (#66). Step 8c built (3 Nov; the model
   cards `docs/model_card_diabetes.md` and `docs/model_card_hypertension.md`, plots in `docs/figures/`, and each
   main value's measurement date in the reason texts), merged (#67). Phase 8 is merged, so every phase in the
   plan is built. Still open: the user's review of the cards' fixed words (below).
13. **After the plan**: nothing is queued. The next real piece of work is the real-data adapter, when AkosMD's
   exports arrive (the list below, and the questions for AkosMD). Optional meanwhile: outside review 5 (item 8).
   To rebuild the data locally:
   `python scripts/make_population.py --work data/population`, then `scripts/make_splits.py` (the locks must match)
   and `scripts/run_baselines.py`, `scripts/run_logistic.py` and `scripts/run_lightgbm.py` with `--cohorts` and `--features` from
   `data/population/joined`.

Frozen models: committed in `data/models` as rebuilt on the laptop on 2 Nov (record `configs/frozen_rebuild_8.yaml`; the
signed record `configs/frozen_7b.yaml` is unchanged); step 8b explains these (DECISIONS 2 Nov).

## Decisions waiting for the user
- **Step 8c**: review the model cards' fixed words (`configs/model_cards.yaml`: intended use, out-of-scope
  uses, ethics, monitoring, regulatory status).
- **The review samples** of step 7d (`docs/study/error_samples_7d.md`): the Appendix E columns are left blank for
  you; step 8b adds each case's explanation (all 113, in `docs/study/explanations_8b.md`).
Decided on 3 Nov (DECISIONS.md): the frozen diabetes model's HbA1c and fasting glucose curves, read alone, are
accepted as a fitting artefact for version 1 and stated in the cards' limitations.

Decided on 3 Nov (DECISIONS.md): step 8b's reason-text parts and wording gaps, "data as of" kept with per-value
dates moved to 8c, the eGFR cause reworded and still signed off, and a minimum of 30 rows per reference cell.

Decided on 2 Nov (DECISIONS.md): the Phase 8 design, K1 to K9, with the review's K4, K6 and K8.

Decided on 24 Oct (DECISIONS.md): Phase 7 signed off; the two failed stress tests stand as reported results, and
the hypertension gap readings are accepted with no per-group thresholds.

Decided on 23 Oct (DECISIONS.md): the Phase 7 design, J1 to J11, every recommendation accepted (drop
`demo_observable_days`; Platt recalibration on development out-of-fold predictions; diabetes threshold at
sensitivity 0.8 and hypertension the top 20% flagged; the slope judged by its interval; the test set opened once in
7c after the signed plan).

Decided on 23 Oct (DECISIONS.md): H1 to H5 of step 6d as recommended (the 0.01 margin stands, so logistic
regression is the main model for both tasks, and LightGBM is scored beside it in Phase 7 as a pre-declared
secondary model); step 6c's core feature sets; the too-good explanation accepted for now, to be tested in step 7d.

Decided on 22 Oct (DECISIONS.md): negative past-history lists negate every disease in them, option B stands for
a bare two-item negation (#50); `dx_diabetes` means any diabetes (#50); the 20% steroid course rate is kept as
an assumption.

None other open. Decided on 22 Oct (DECISIONS.md): the kiosk slope runs through visit means (#45); the
hypertension labels stay reading-based.

Decided on 22 Oct (DECISIONS.md): C2, `lab_glucose_tests_n` counts only tests before the index
sampling day (#44); C1, the one-calendar-day rule stays and AkosMD is asked (below).

Decided or deferred on 21 Oct (DECISIONS.md):
- The member count: deferred to step 6a, judged on test-period events.
- The synthetic home diastolic offset: kept until AkosMD's home-device data arrives.
- "No HTN, T2DM": option B, built in the negation-reach PR (queue item 9).
- Kiosk readings within 10 minutes are one visit: built (queue item 5).

Questions for AkosMD: how often is gender blank or other in the real export (replaces the synthetic 0.5%)? How
often are one check-up's tests collected on different days (C1)? A sample of a few hundred real teleconsult
`provisional_dx` texts, so the text rules are tuned once on real notes (frozen until then, 22 Oct).

## Before the real-data adapter (not now)
Run guards that fail on heavy drops, with an epoch-magnitude check; unit spellings and creatinine and
cholesterol conversions; a result-text parser; the lab status vocabulary; pharmacy entries for SR, XR and
Forte products; clock tolerances; order-line resends; a not_closed reason for open teleconsult notes;
flag date-only collection times (DECISIONS, 16 Oct).

## How each step is done
Build with tests and planted bugs; an independent review agent; a second agent judges every suggestion and
only better ones are applied; the full suite; then a PR. Merge only when the user says so. Commit and push to
the step's branch after every meaningful change. Test file names must be unique across `tests/`.
