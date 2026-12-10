# Phase 6 design: the split and the models (step 6a, on paper)

Written before any Phase 6 code. **Signed off by the user on 22 Oct 2026: every recommendation of G1 to G7 accepted.** As built in step 6a: one 170,000-member run ran out of memory, so the population is chunks of 42,500 members (section 2.3's fallback; `scripts/make_population.py`); four chunks gave 90 diabetes test events, so a fifth was added (212,500 members, seeds 42 to 46, the user's decision of 22 Oct 2026); the split's report is `docs/study/splits_6a.md`. Every count below comes from `scripts/split_options_evidence.py`, which writes `docs/study/split_options_6a.md` (seed 42, 20,000 members, the final cohorts of step 4d).

## 1. What Phase 6 must deliver

- **A split that cannot leak** (CLAUDE.md rule 2; guide 12.2). Train and test are separated by member and by time: no member has index dates on both sides, and every test index date is later than every development one. The Phase 6 check is exactly this, verified by tests.
- **A locked test set.** It is chosen once, its file hash recorded, and no metric is computed on it until the final models are frozen (guide 12.2, 16.3). Phase 7 unlocks it once.
- **A model ladder** (guide 14.1): a rule baseline (6b), logistic regression with splines (6c), then LightGBM (6d). Each must beat the one before on the development cross-validation to justify itself.

Words used here: the **development set** is what models are fitted and tuned on, with cross-validation inside it; the **test set** is the latest 12 months, of members drawn to the test side, kept locked; an **external test set** (one employer held out entirely, guide 16.4) waits for real data (section 2.4).

## 2. The split (step 6a)

### 2.1 Time: the test period

The test period is the last 12 months of labelled index dates of each task. An index date needs its whole window before the extract (30 Sep 2026), so the last diabetes index date is 31 Aug 2025 (a 395-day window) and the last hypertension one 1 Apr 2026 (182 days):
- **Diabetes:** index dates from 1 Sep 2024 to 31 Aug 2025 (Indian time).
- **Hypertension:** index dates from 1 Apr 2025 to 1 Apr 2026.

### 2.2 Members: how to keep a member on one side

| Option | Development | Test | Development label rate (diabetes; hypertension) |
|---|---|---|---|
| A | index dates before the test period, of members with no index date in it | every index date in the test period | 0.0102; 0.3767 |
| **B** (recommended, with 40%) | members drawn at random to the development side, their index dates before the test period | the other members, their index dates in the test period | 0.0057; 0.3112 |
| C | every index date before the test period | test-period index dates of members new to it | 0.0056; 0.3087 |

The label rate of all index dates before the test period is 0.0056 (diabetes) and 0.3087 (hypertension). **Option A picks its development rows by what happened later** (the design review, 22 Oct 2026): a member diagnosed before the cut, or who left, can never have a test-period index date, so the members A removes from development are mostly members still healthy and still enrolled a year later. Its development set is enriched with cases (0.0102 against 0.0056 for diabetes), which would teach the model a wrong baseline risk. Option B decides each member's side by a fixed random draw (a hash of the member ID), before looking at anything, so its development rate matches (0.0057; 0.3112). C keeps every earlier index date, but its test set is only members who joined during the test period, whose short histories make it a biased test of a model meant for everyone.

The price of B: each member's index dates on the other side of the cut are not used (11,608 diabetes index dates at 20,000 members with 40%). A member's earlier and later rows are close copies of each other (the same person a year apart), so using them on both sides would make the test look better than it is (guide 12.2).

**The test share.** A larger test share gives more test events and fewer development events. For diabetes the two needs balance near 40% (section 2.3).

### 2.3 The member count

Diabetes onset is rare (143 events in 25,725 index dates at 20,000 members). Under option B with 40% the diabetes test set has 12 events at 20,000 members; guide 22.10 asks for at least 100, ideally 200, to validate, and guide 3.2 for 10 to 20 development events per candidate predictor (49 for diabetes). Scaling this run's events per member:

| Diabetes, option B | 30% test | 40% test | 50% test |
|---|---|---|---|
| members for 100 test events | 181,819 | 166,667 | 142,858 |
| members for 10 development events per predictor | 125,642 | 148,485 | 184,906 |

Hypertension needs far fewer (8,929 members for 100 test events and 18,796 for 10 development events per predictor, at 40%).

**Recommendation: one synthetic population of 170,000 members, seed 42, for both tasks, with 40% drawn to the test side.** Scaled from this run, that gives about 102 diabetes test events and about 561 development events (11 per predictor). 200 test events would need about 333,000 members. A single 170,000-member run may not fit in memory (20,000 members already make 1,213,793 home BP readings in the canonical tables); every step after the generator works one member at a time, so the population can be generated and processed in independent chunks (for example four chunks with their own seeds and member ID prefixes) and the cohort and feature files joined. The split's member draw is a hash of the member ID, so chunking does not change it. Step 6a measures this first. The member count was deferred to this step (DECISIONS.md, 21 Oct 2026); the synthetic disease rates are not changed to get more events, because they are tied to the Indian figures of Phase 2.

### 2.4 External test: a held-out client (guide 16.4), on real data only

Guide 16.4's strongest practical external test is a whole employer left out of development. **On synthetic data it tests nothing**: the generator gives every client the same disease and care model (a client only names its kiosk sites), so a held-out client is just another random sample. It also costs many members: holding out CL04 (11.8% of members) with option B at 50% raises the members needed for 100 diabetes test events from 142,858 to 200,000. **Recommendation:** build the option into the split code (a setting naming the clients to hold out), leave it off for synthetic data, and turn it on with AkosMD's real data, where employers do differ.

### 2.5 Inside development: cross-validation by member

Model choices (features kept, spline knots, regularisation, LightGBM settings) are made only by cross-validation inside development:
- **5-fold cross-validation grouped by member and stratified by label** (guide 12.3): a member's index dates are all in one fold.
- **A forward-chaining check** (guide 12.3): fit on the earlier development years and validate on the latest development year, to see whether performance holds forward in time before the test set is ever opened.
- Every step that learns from data (imputation medians, slope clipping limits, spline knots) is fitted inside each training fold only (outside review 4, C5; Phase 5 design section 2).

### 2.6 Locking the test sets

Step 6a writes, per task, one split file listing every index date (member, index time) and its set: development, test, unused, or external when a client is held out. A SHA-256 hash of the test rows is recorded in `configs/splits.yaml` with the date. The loader returns development rows only, unless called with an explicit unlock that Phase 7 uses once; a test fails if any Phase 6 code calls it. Tests check, on the real split: no member in two sets, every test index time later than every development one, a held-out client only in the external set when one is set, and that the recorded hash matches.

### 2.7 What 6a also reports

From code, without reading features against labels (that waits for Phase 7): per set, index dates, events, members and label rate per period, with the development rate beside the rate of all earlier index dates (they must match: the check that the split did not select by outcome). The diabetes rate falls by index year (0.0071 in 2022 to 0.0045 in 2025, `docs/study/cohorts_4d.md`), so the test set will have a lower rate than development; calibration is checked in Phase 7, and the missing share of `lab_days_between_glucose_tests` per period (Phase 5 design section 2: an indicator that is mostly a clock).

## 3. Step 6b: rule baselines (guide 14.1 step 0)

A comparator a clinician would use without a model, scored on development cross-validation like the models:
- **Diabetes:** "prediabetic range at the index check-up" (`lab_prediabetic_last`: HbA1c 5.7 to 6.4% or fasting glucose 100 to 125 mg/dL). The Indian Diabetes Risk Score needs waist and physical activity, which AkosMD does not record, so a partial IDRS (age bands and family history) is reported beside it, named as partial.
- **Hypertension:** "high-normal at the index reading" (index systolic 130 or more, or diastolic 85 or more).

## 4. Step 6c: logistic regression (guide 14.2)

Splines for the numeric features (4 knots), missing indicators kept, median imputation and slope clipping at the training fold's 1st and 99th percentiles, L2 penalty chosen by cross-validation. No class weights, so predicted risks stay calibrated. If the 49 or 64 candidate predictors are too many for the events, a smaller core set is chosen by cross-validation, not by looking at the test set.

## 5. Step 6d: LightGBM (guide 14.3)

Missing values left to LightGBM; settings tuned by the grouped cross-validation, with early stopping on an inner fold; no class weights. It must beat logistic regression on cross-validated AUROC by a margin decided in 6d's design note (guide 14: "a meaningful margin").

## 6. Checks

- 6a (the Phase 6 check): the split tests of section 2.6 pass on the 170,000-member population; the hash is recorded; the counts report is generated from code.
- 6b to 6d: hand-worked tests of each pipeline piece, planted bugs (a fold that shares a member; imputation fitted on all data; the test loader called without unlock; the label leaking into a feature column), and the shuffle test (guide 12.5: labels shuffled in training give about 0.5).

## 7. Decisions for you

| # | Question | Recommendation | Other options |
|---|---|---|---|
| G1 | How are members kept on one side? | Option B: 40% of members drawn at random (a fixed hash) to the test side; development uses the others' earlier index dates, test the drawn members' test-period ones | A: the test period's members removed from development (biased: picks development rows by outcome); C: test only of new members |
| G2 | The test period | The last 12 labelled months: diabetes 1 Sep 2024 to 31 Aug 2025; hypertension 1 Apr 2025 to 1 Apr 2026 | Calendar periods (diabetes 2025 only, 8 months) |
| G3 | The member count | 170,000 members, seed 42, both tasks (about 102 diabetes test events), in chunks if one run does not fit | About 333,000 (200 diabetes test events); keep 20,000 and accept a diabetes test of about 12 events |
| G4 | An external held-out client | Build it as a setting; off for synthetic data (clients do not differ there), on for real data | Hold out CL04 now (needs about 200,000 members with B at 50%, and tests nothing on synthetic data) |
| G5 | Cross-validation inside development | 5 folds grouped by member, stratified by label, plus a forward-chaining check | Forward-chaining only |
| G6 | Rule baselines | Prediabetic range at the index check-up; high-normal index reading; a partial IDRS reported beside | Partial IDRS as the main diabetes baseline |
| G7 | Model selection metric | Cross-validated AUROC, with AUPRC and calibration reported beside it | AUPRC first (diabetes is rare) |

## 8. Steps after your review

| Step | Content | Its check |
|---|---|---|
| 6a | The 170,000-member population; the split files, the hash lock and the loader; the counts report | Member and time split verified, no overlap (the Phase 6 check) |
| 6b | Rule baselines | Hand-worked scores; the same folds as the models |
| 6c | Logistic regression | Fold-fitted preprocessing; planted leaks caught; shuffle test |
| 6d | LightGBM | The same, and the margin over 6c |

## 9. Questions to test yourself

1. Why must a member never appear on both sides, even at different times?
2. Option A looks attractive (more test events). Why does it pick development rows by what happened later, and how does the development label rate show it?
3. Why is a test set of 19 events not enough, and what decides how many members we generate?
4. Why does a held-out client test nothing on synthetic data, and what would it test on real data?
5. Why must imputation medians and clipping limits be fitted inside each training fold?
6. The diabetes label rate falls from 2022 to 2025. What will that do to calibration on the test set, and why is it not a reason to change the split?
