# Phase 7 design: evaluation and the one look at the test set (on paper)

Written before any Phase 7 code. **Signed off by the user on 23 Oct 2026: every recommendation of J1 to J11 accepted.** Nothing here has touched the test set: every number below comes from development rows, through `scripts/evaluation_options_evidence.py` (it writes `docs/study/evaluation_options_7.md`), or from the reports of Phase 6 (`docs/study/splits_6a.md`, `baselines_6b.md`, `logistic_6c.md`, `lightgbm_6d.md`). Decisions J1 to J11 are in section 10.

## 1. What Phase 7 must deliver

- **One standard evaluation report per task** (guide 15.1), filled by code: discrimination (AUROC, AUPRC beside the event rate), calibration (slope, calibration-in-the-large, observed over expected events, Brier score, a decile plot with a 95% interval per decile and a histogram of risks), a threshold table (sensitivity, specificity, PPV, NPV, alerts per 1,000 members, alerts per true case), a decision curve, the comparison with the rule baseline, and subgroups. Every metric with a 95% interval: "a metric without a confidence interval is not a result" (guide Part 15).
- **The test set opened exactly once** (guide 16.3). Before that, everything that could be tuned is frozen and written down, dated, in a validation plan (guide 16.2 and Appendix D) that the user signs. After it, nothing about the models changes; any change would need a new, later test period, or must be reported as a second use of the test set.
- **The Phase 7 check** (CLAUDE.md): anything suspiciously good is investigated. The diabetes model already crosses both of the guide's too-good lines on development data (AUROC above 0.92; HbA1c alone above 0.85; `docs/study/logistic_6c.md`), so this is real work, and the part of it that can find a bug is done before the unlock.

Words used here: **out-of-fold predictions** are each development row's risk from the model fitted on the other four folds (Phase 6); the **final model** is the chosen settings refitted on all development rows; the **operating threshold** is the one risk cut-off the plan names for the headline sensitivity, specificity and PPV.

## 2. The order of the steps (J1)

The step list in CLAUDE.md is adjusted so that the test set is opened in one step, after the plan is signed, and so that anything that could find a bug runs before it:

| Step | Content | Touches the test set? |
|---|---|---|
| 7a | The evaluation module: metrics with member-level bootstrap intervals, calibration measures, the threshold table, net benefit, paired comparisons. Tested on hand-worked examples, then run on the development out-of-fold predictions (the "development" row of guide 15.8) | No |
| 7b | The development side of the too-good investigation (section 9, items 1 and 2); then the freeze: final models refitted on all development rows and saved, recalibration and thresholds fitted on development predictions, file hashes recorded; the validation plan (section 8) written and **signed by the user** | No |
| 7c | The single unlock: the saved models are loaded and checked, then the full report on the test set for the main models, the secondary model and the rule, with subgroups. The unlock is recorded and a second run is refused | Yes, once |
| 7d | The Phase 7 check, test side: where the missed events sit, the labels against the hidden truth on test rows, the stress tests and the error-analysis samples named in the plan | Reads the frozen test predictions; changes nothing |

Why not the draft order (7b calibration and thresholds, 7c subgroups, 7d too-good)? Subgroups and the test report are the same single look, and splitting them would mean opening the test set twice. And rule 5 says a too-good result is a bug until proven otherwise: if a bug were found after the unlock, fixing it would spend the test set, so every check that can run on development rows runs in 7b.

## 3. The final models (J2)

- **Main models** (the user's decision of 23 Oct 2026): logistic regression for both tasks, with step 6c's settings (diabetes: core set, C = 0.1; hypertension: all features, C = 0.1), less `demo_observable_days` if J3 is accepted. Refitted on every development row.
- **Secondary model**, declared now: LightGBM with step 6d's chosen settings, refitted on every development row with the mean of its five fold refit round counts. It gets the same treatment as the main model: its own Platt recalibration on its own out-of-fold predictions and its own operating threshold by the same rule (J4, J5). Scored on the test set beside the main model; it cannot replace it after the unlock.
- **Comparator**: the rule baselines of step 6b (prediabetic range; high-normal index reading), which need no fitting.
- **Fingerprints** (guide 16.2 asks for the model version and its hash): 7b saves each final model and its predictions on the development rows. In 7c the saved models are **loaded, not refitted**; each rescores the development rows, and the step stops unless the largest difference from the saved predictions is below 1e-9. The plan records the SHA-256 of each saved prediction file, of `configs/models.yaml` and of the feature list. A model's file bytes, or a hash of rounded predictions, can differ between machines; a tolerance on the predictions themselves does not.

## 4. The history-length features (J3)

Three features grow with calendar time because the synthetic data starts on 1 Jan 2022 (DECISIONS, 23 Oct): `demo_observable_days` measures it directly; `lab_diabetic_ever` and `dx_prediabetes` are 0 before January 2024. The test period is September 2024 to August 2025 (diabetes) and April 2025 to March 2026 (hypertension), later than any development row.

| Option | What happens | Evidence (out-of-fold AUROC; forward check mean predicted risk against the event rate) |
|---|---|---|
| A: keep all | Nothing changes | Hypertension 0.6931; 0.3266 against 0.3087 |
| **B: drop `demo_observable_days`** (recommended) | One feature leaves the hypertension model (it is not in the diabetes core set) | Hypertension 0.6934; 0.3159 against 0.3087 |
| C: drop all three | B, and `dx_prediabetes` leaves the diabetes core set | Diabetes 0.9275 against 0.9267 for A; hypertension as B |

Why B: `demo_observable_days` has no clinical meaning; it is a clock, and the forward check shows it pushing predicted risk up as time passes (6d), without adding discrimination. `lab_diabetic_ever` and `dx_prediabetes` mean something clinically (an old diabetic-range result; a "raised sugars" consult); they are only absent early because the history is short, which real data will share in its first years. In the test period they are present, as they will be in use. Dropping a feature after step 6c's choice is allowed because the test set is still closed; step 6c's choice of set and C is not rerun (its grid is flat near the top).

## 5. Calibration (J5)

Out-of-fold calibration slopes (1 is ideal; above 1 means the risks are too bunched together), without `demo_observable_days`:

| Task | Pooled slope | By fold | Observed over expected |
|---|---|---|---|
| Diabetes | 1.18 | 0.97 to 1.33 | 0.993 |
| Hypertension | 0.98 | 0.92 to 1.03 | 0.999 |

The diabetes slope is outside the guide's 0.85 to 1.15 band (16.1), most likely because the L2 penalty shrinks the coefficients. The mean risk is right; the spread is too narrow.

| Option | What happens |
|---|---|
| **Recalibrate both tasks on the development out-of-fold predictions** (recommended) | Platt scaling (guide 14.6): an unpenalised logistic regression of the label on the logit of the out-of-fold risk gives a slope and an intercept, which are then applied to the final model's risks. Fitted on development rows only, before the unlock |
| Recalibrate diabetes only | The same, one task |
| No recalibration | Accept a slope near 1.2 for diabetes and report it |

The evidence replays the recommendation on the forward chain: Platt fitted on the earlier years' out-of-fold predictions, applied to the model scored on the latest development year. Diabetes: the fitted Platt slope is 1.43 and the forward slope moves from 1.268 to 0.885 (observed over expected from 1.110 to 1.052); hypertension: 0.946 to 0.984. So the diabetes correction can overshoot, but it lands inside the band, while doing nothing leaves the slope outside it. The design review measured the final model's risks as only about 1% more spread out than the out-of-fold ones it is calibrated from (DECISIONS, 23 Oct; a review experiment, not repository code), so a Platt fit on out-of-fold predictions carries over; 7b measures it with repository code.

Why both tasks: one rule for both is simpler to explain and audit, and for hypertension it is close to doing nothing (Platt slope 0.98). Isotonic regression is not used: the guide asks for over 1,000 events, and diabetes has 585. Recalibration changes the risks, not their order, so AUROC is unchanged.

## 6. Thresholds (J4)

Chosen on the recalibrated development out-of-fold predictions, never on the test set. For a sensitivity target, the threshold is the risk of the k-th highest-risk event, k being the target times the number of events rounded up: the highest threshold that still catches the target share. For a share flagged, it is the risk of the member at that rank; ties at the threshold can flag slightly more. The threshold table reports several; the plan names one **operating threshold** per task.

| Task | Rule | Threshold | Sensitivity | Share flagged | PPV | Alerts per true case |
|---|---|---|---|---|---|---|
| Diabetes | sensitivity 0.8 | 0.0102 | 0.800 | 0.111 | 0.034 | 29.3 |
| Diabetes | flag 10% | 0.0115 | 0.776 | 0.100 | 0.037 | 27.3 |
| Hypertension | sensitivity 0.8 | 0.2468 | 0.800 | 0.623 | 0.401 | 2.5 |
| Hypertension | flag 20% | 0.4318 | 0.338 | 0.200 | 0.527 | 1.9 |

(Before recalibration; all rows in `docs/study/evaluation_options_7.md`. 7b recomputes them after it.)

**Recommended:**
- **Diabetes: sensitivity 0.8.** The follow-up is a repeat HbA1c, cheap and harmless, and a missed onset costs a year. About 11% of check-ups flagged, about 29 alerts per new case found.
- **Hypertension: the top 20% flagged.** Members are already treated; the follow-up is a care manager's call or an earlier BP review, which is limited by staff time. At sensitivity 0.8 the model would flag 62% of members, which is not a selection at all. The top 20% gives a PPV of about 0.53 against the base rate of 0.31.

The threshold is fixed as a risk value, not re-derived on the test set, so the test set shows what the sensitivity and share flagged really become. The forward replay shows how far they drift on later data: the diabetes sensitivity 0.8 threshold caught 0.775 of the latest development year's events, and the hypertension top-20% threshold flagged 0.209 of its members. The table also reports sensitivity 0.6, 0.7 and 0.9 and the 5%, 10% and 20% shares for both tasks.

## 7. Uncertainty, comparisons and pass criteria (J6, J7)

**Intervals (J6):** a bootstrap that resamples members, not rows (a member can have several index dates; guide 15.2), 1,000 resamples, fixed seed. The intervals hold the model fixed, so they show the uncertainty from which members happen to be in the test set, not from refitting the model on other data. Comparisons with the rule and with LightGBM use a paired bootstrap of the difference on the same resampled members (guide 15.5 allows it in place of DeLong's test, and it needs no new package). The net reclassification improvement is against the rule baseline, at the model's operating threshold: with one threshold it is simply the model's sensitivity minus the rule's (events) and the model's specificity minus the rule's (non-events), reported separately (guide 15.5). The decision curve covers 0.005 to 0.10 for diabetes and 0.10 to 0.60 for hypertension (around each task's base rate), and the report states the range where the model beats treating everyone and treating no one. The calibration plot shows a 95% interval per decile; the guide's smoothed (LOESS) curve is left out, since it needs a further package, and the plan lists that as a deviation.

**Pass criteria (J7)**, written into the plan before the unlock (guide 16.1, layer 2). Each is judged on its point estimate, except the calibration slope, judged on its interval:

| Criterion | Pass |
|---|---|
| Discrimination holds | Test AUROC no more than 0.03 below the development reference: the mean of the five out-of-fold AUROCs of the final settings (diabetes 0.9267; hypertension 0.6934 without `demo_observable_days`) |
| Beats the rule | The paired bootstrap interval of the AUROC difference (model minus rule) lies above 0 |
| Calibration slope | Its 95% interval overlaps 0.85 to 1.15, after the recalibration of J5 |
| Observed over expected | 0.8 to 1.25, after the recalibration of J5 |

Why an interval for the slope: at the test set's size it is uncertain by about as much as the band is wide. In 200 member subsamples of the development rows the size of the test set, after recalibration, 95% of diabetes slopes fell between 0.890 and 1.118, and of AUROCs between 0.906 and 0.945 (hypertension: 0.945 to 1.062, and 0.683 to 0.703). These subsamples reuse the risks the recalibration was fitted on, so the real test spread will be a little wider. The forward check already sits 0.0054 below the diabetes reference (0.9213 against 0.9267), which is the size of drop the 0.03 allowance is for. A failed criterion is reported as failed, with its likely cause; the models are not changed afterwards (guide 16.3).

## 8. The validation plan (J11)

7b writes `docs/validation_plan_7.md` with the fields of guide Appendix D, dated, before the unlock:
- **Models and versions**: the final models, their settings, the SHA-256 of each saved development prediction file, of `configs/models.yaml` and of the feature list.
- **Datasets**: the test periods; the split lock of step 6a (it covers the members and index times only); and the SHA-256 of the cohort and feature files at the freeze, hashed as bytes, which reads no label.
- **Primary metric**: the test AUROC of the main model, judged by J7. No separate absolute target: on synthetic data a number like the guide's 0.82 would be arbitrary.
- **Secondary metrics, thresholds, comparator, subgroups, stress tests**: as in sections 6 to 9.
- **Missing data and exclusions**: missing values are filled by the training median with an indicator (logistic regression) or left to the model (LightGBM); no test row is dropped; the cohort exclusions are those of Phase 4.
- **Deviations**: any change after the unlock is reported as a second use of the test set; the known deviation from the guide (no LOESS curve) is listed.
- **Sign-off**: the user (standing in for the clinical lead and the ML lead) and the independent review agent of step 7b, dated.

## 9. Subgroups (J8), stress tests (J9), the too-good investigation (J10)

**Subgroups (J8)**, every metric per group (guide 18.2): age bands (18 to 29, 30 to 39, 40 to 49, 50 to 59, 60 and over), sex (female, male, not recorded), corporate client (6), city (6), and data volume (diabetes: 0 or 1 glucose tests before T against 2 or more; hypertension: home BP in the last 90 days or not). Groups expecting fewer than 20 test events show counts only; the guide's acceptance criteria (18.3: AUROC within 0.05 of overall, observed over expected 0.8 to 1.25, sensitivity gap at most 0.10) apply to groups with at least 100 test events. The evidence projects each group's test events from its share of development events: the diabetes groups expect 0 to 84, so **no diabetes subgroup can be judged**, and the plan says so in advance; diabetes subgroups are described, with intervals where they have 20 or more. Every hypertension group expects 100 or more except age 60 and over (7) and sex not recorded (13). The alert share per group against its event share is reported (guide 18.4). There is no held-out client (G4); client is a subgroup instead.

**Stress tests (J9)**, run in 7d on the frozen models with the test rows (guide 16.5). Every test in the guide's table is accounted for:

| Guide test | Here | Judged |
|---|---|---|
| Missing labs | Each member's most recent lab result before T removed and the features recomputed by the as-of engine; AUROC drop | Under 0.04 |
| Missing labs (all) | Every lab feature missing; AUROC drop | Described, not judged (HbA1c is most of the diabetes signal) |
| Measurement noise | Gaussian noise of 3 mmHg on the BP value features (kiosk and home systolic and diastolic levels and means; not counts, flags, shares or spreads); AUROC change | Under 0.01 |
| Incidence shift | The test rows resampled to half and double the event rate; PPV and observed over expected | Described (AUROC cannot change by construction) |
| Extreme inputs | Every feature at its plausibility limits | No error; risks between 0 and 1 |
| Invariance | No client, city or name is a feature (`configs/features.yaml`), so the model cannot use them | Holds by construction; checked against the catalogue |
| Feature perturbation | Direction of the effect of each top feature | Deferred to Phase 8 (SHAP) |
| Stale data | Not done: the as-of engine would need every source table shifted 90 days, a larger build than this phase | Not done |
| Device, camera and SDK tests; unit errors; out-of-distribution | No such data here; unit errors are rejected by the adapter (Phase 3) | Not done |

**The too-good investigation (J10)**, the Phase 7 check, for diabetes, split by whether it needs test rows:
- In 7b, before the freeze (development rows only):
  1. An ablation on the development folds: the model refitted without HbA1c and fasting glucose features. If the AUROC falls to near the partial IDRS (0.607, `docs/study/baselines_6b.md`), the score is HbA1c, as expected; if it stays high, something else is carrying signal and is traced.
  2. Development labels against the hidden truth: a debugging script compares development labels with the `data/raw/_truth/` onset dates (truth checks live in `src/akosmd_risk/checks/`, never imported by model code), to show the high score is not labels agreeing with features by construction.
- In 7d, after the unlock (test rows, nothing changes):
  3. Where the missed events sit: the risk distribution of test events below the operating threshold, and whether they had any glucose test before T.
  4. The truth comparison repeated on the test labels.
  5. Error-analysis samples (guide 15.7): 30 false negatives and 30 false positives per task at the operating threshold, printed with their records for the user's review (Appendix E's categories).

## 10. Decisions for you

| # | Question | Recommendation | Other options |
|---|---|---|---|
| J1 | Step order | 7a module; 7b development-side too-good checks, freeze and the signed plan; 7c the single unlock with subgroups; 7d the test-side check | The draft order (calibration and subgroups as separate steps, too-good last) |
| J2 | Final models | Logistic regression refitted on all development rows; LightGBM as the declared secondary with its own recalibration and threshold; the rules as comparator; saved models loaded in 7c and checked against saved predictions (tolerance 1e-9) | Score only the main model |
| J3 | History-length features | B: drop `demo_observable_days`; keep `lab_diabetic_ever` and `dx_prediabetes` | A: keep all; C: drop all three |
| J4 | Operating thresholds | Diabetes sensitivity 0.8; hypertension top 20% flagged; fixed as risk values from development | The same rule for both tasks; a share flagged for both |
| J5 | Calibration | Unpenalised Platt scaling on the development out-of-fold predictions, both tasks | Diabetes only; none |
| J6 | Intervals and comparisons | Member-level bootstrap (1,000); paired bootstrap for differences; NRI against the rule at the operating threshold; decision curve; decile intervals, no LOESS | DeLong's test (a new package or our own code) |
| J7 | Pass criteria | AUROC no more than 0.03 below the fold mean; beats the rule; slope interval overlaps 0.85 to 1.15; observed over expected 0.8 to 1.25 | Judge the slope's point estimate; stricter or looser bands |
| J8 | Subgroups | Age, sex, client, city, data volume; criteria from 100 expected test events, counts only below 20 | Fewer dimensions |
| J9 | Stress tests | As the table in section 9 | More (stale data, which needs a larger build) |
| J10 | Too-good investigation | Ablation and development truth comparison in 7b; missed events, test truth comparison and error samples in 7d | Everything after the unlock |
| J11 | Validation plan | Appendix D's fields as in section 8, signed by the user and the review agent | A shorter plan |

**Not in Phase 7**, recorded so it is not forgotten: an external held-out client (G4, for real data), out-of-distribution detection, the independent reproducibility rebuild (guide 16.7; the user's Windows run of the pipeline can serve), a silent prospective trial, and partner or academic validation (guide 16.4, 16.8). They belong to the real-data work.

## 11. Questions to test yourself

1. Why must thresholds and recalibration be fitted on development predictions and never on the test set?
2. What does a calibration slope above 1 mean, and why might an L2 penalty cause it?
3. Why resample members, not rows, in the bootstrap, and what uncertainty does that bootstrap leave out?
4. Why check a saved model by its predictions, with a tolerance, rather than by the bytes of its file?
5. The diabetes test set has 121 events. Why is the slope judged on its interval, and why can no diabetes subgroup be judged?
6. Why is `demo_observable_days` a clock and not a risk factor, while `dx_prediabetes` is a risk factor that only looks like a clock in this data?
7. Why does the ablation run before the unlock, while the error samples run after it?
8. If the main model fails a pass criterion on the test set, what may you do next, and what may you not?
