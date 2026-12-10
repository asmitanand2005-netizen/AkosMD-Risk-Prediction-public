# Study notes: step 7d, the Phase 7 check on the test side

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/evaluation/stress.py` | The checks before 7d may run (`input_problems`), recomputing lab features with the latest labs removed or no labs at all (`without_latest_labs`, `recompute`, `lab_catalogue`), BP noise, incidence resampling, plausibility limits and extreme inputs, the group table and the error samples |
| `unlock.test_outcomes` | The test rows' outcome columns (onset time, completion time, route) for the review samples only, kept apart from the rows a model reads |
| `scripts/test_side_check.py` | The whole check: inputs reproduced, stress tests, the too-good investigation, the hypertension gaps, the review samples |
| `configs/stress_7d.yaml` | The settings the plan left to 7d: seed, repeats, which features count as BP values, which names are levels |
| `tests/evaluation/test_stress.py` | Hand-built tables and the small adapted export; never the real test set |
| `scripts/plant_eval_bugs.py` | 86 planted bugs (25 for this step), all caught |
| Outputs | `docs/study/test_check_7d.md` (the report), `docs/study/error_samples_7d.md` (113 cases for your review: 30 false negatives and 30 false positives per task, but diabetes has only 23 false negatives) |

## Key ideas
- **Nothing changes after the unlock.** 7d reads the test rows step 7c opened and scores them with the frozen models, recalibrations and thresholds. Before anything runs, it checks that the plan, the frozen record, the settings files (whose tolerances it judges), the split settings and the saved test predictions are the ones the unlock recorded, and that rescoring reproduces 7c's risks exactly.
- **Stress tests use the real engine.** Removing the latest lab results means changing the lab table and recomputing the features as of each index date, not blanking columns. Only the 13 lab-table features are recomputed (a test shows no other feature changes when the labs go); recomputing home BP sessions would have taken hours.
- **Settings fixed before results.** The meaning of "latest lab result" (the latest sample of every lab test), the BP columns and "judge the largest change of 20 draws" were written into the committed code before any stress result existed. That matters because one of them decides a verdict: the mean hypertension change (0.009) is under the tolerance, the largest (0.013) is not.
- **Two judged stress tests fail, and stay failed.**
  - *Diabetes, latest labs removed*: AUROC falls from 0.935 to 0.761. Most members still have an HbA1c (70% against 99%), but it is a year older. The model's signal is the latest glucose result, which is how the synthetic disease works (onset follows rising glycaemia). With no labs at all it falls to 0.618, about the partial IDRS. Practical meaning: the model needs a current HbA1c; a member whose latest check-up report is missing should not be scored as if nothing were wrong.
  - *Hypertension, 3 mmHg BP noise*: the largest change in 20 draws is 0.013 (mean 0.009). Noise is added independently to seven BP level features, including 30 and 90 day means, which in reality average out cuff error, so the test is harsh; but the rule was set before the result, so it is reported as failed.
- **The diabetes too-good flag is explained, not a leak.** Against the hidden truth (who really became diabetic in the window), the model's AUROC is 0.926, close to its 0.933 against the label, and 0.922 among label negatives (true onsets the labels missed, ranked above members who never get diabetes). If the high score came from labels agreeing with features by construction, the truth AUROCs would collapse. The missed events sit at the low end of the prediabetic range (median last HbA1c 5.7 against 6.2 for those caught).
- **The hypertension gaps are mostly data, partly labels, not a broken model.**
  - *Home BP*: both groups have the same event rate and calibration (observed over expected 0.97 each), but without home readings the model separates less (AUROC 0.65 against 0.73; against the truth 0.65 against 0.69), and the labels catch fewer true losses there (0.48 against 0.54), because fewer readings means fewer chances to see a loss. One shared threshold then flags fewer members without home BP.
  - *Age*: event rates and risks rise with age, calibration holds in every band and AUROCs are close; one threshold flags older members more because they are at higher risk. A sensitivity gap is what a calibrated model with one threshold gives groups with different base rates.
  - Nothing is changed. Separate thresholds per group would be a policy choice, made with a clinician, on data that is not this test set.
- **Review samples.** 30 false negatives and 30 false positives per task, drawn at random, each with what the model saw, what happened, and the truth, for your review on Appendix E's form.

## Questions to test yourself
1. Why must 7d reproduce step 7c's test risks exactly before it runs anything?
2. Why recompute features from changed tables instead of setting the lab columns to missing?
3. The mean BP noise change passes and the largest fails. Why is choosing between them now not allowed?
4. Removing the latest labs drops the diabetes AUROC by 0.17 although 70% still have an HbA1c. What does that tell you about where the signal is?
5. How does comparing the model with the hidden truth separate "the model finds real disease" from "the labels leak into the features"?
6. Members without home BP have the same event rate but lower sensitivity. Is that unfair, and what would you need before changing anything?
7. Why can a perfectly calibrated model still fail the sensitivity-gap rule across age bands?
