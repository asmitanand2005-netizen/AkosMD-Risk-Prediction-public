# Study notes: step 7b, the development-side checks and the freeze

## What was built
| File | What it does |
|---|---|
| `scripts/too_good_development.py` | The development side of the too-good investigation: the ablation and the truth comparison; writes `docs/study/too_good_dev_7b.md` |
| `src/akosmd_risk/evaluation/freeze.py` | `calibrate` (Platt, thresholds on the recalibrated risks, the fold-mean reference), the logit spread, file and feature-list hashes, and the reload check step 7c runs |
| `scripts/freeze_models.py` | Takes the 6c and 6d settings, recalibrates, chooses thresholds, refits, saves and reloads the final models; writes `configs/frozen_7b.yaml`, `docs/study/freeze_7b.md` and the validation plan `docs/validation_plan_7.md`; refuses to overwrite a freeze without `--overwrite` |
| `configs/evaluation.yaml` (`final_models`, `subgroups`, `stress`, `too_good`) | The frozen settings and every setting steps 7c and 7d judge by, hashed at the freeze |
| `models/boosting.fit_final`, `final_rounds` | The final LightGBM fit with the mean of the fold round counts |
| `tests/evaluation/test_freeze.py` and additions to `tests/models` | The helpers on hand-built rows |
| Planted bugs | 11 more in `scripts/plant_eval_bugs.py` (40 in all), 2 more in `scripts/plant_model_bugs.py` (45), all caught |

## Key ideas
- **Why the ablation comes before the freeze.** Rule 5 says a too-good result is a bug until proven otherwise. If the check found a bug after the test set was opened, fixing it would use the test set a second time. Here it shows the opposite of a bug: without the glucose tests, the diabetes AUROC falls to about the partial IDRS, so the score is HbA1c and fasting glucose, exactly as the synthetic disease model makes onset depend on them.
- **The truth comparison.** The labels follow clinical rules on measured results; the hidden truth is the simulated body. On the same rows, the model's risk separates true onsets from members who never get diabetes at least as well as it separates label events. The sharpest test is among members the labels call negative: the model still ranks those with an unlabelled true onset well above those never diabetic, so the score cannot be the labels agreeing with the features by construction. The table also shows the labels' own noise: some label events are never truly diabetic, and about half of the true onsets in a window are not labelled (not tested in time). The counts are in `docs/study/too_good_dev_7b.md`.
- **Not rerunning the choice.** J3 drops `demo_observable_days`, but the design keeps the settings 6c and 6d chose (set, C, leaves, rows per leaf) rather than rerunning their grids. A rerun would be a fresh choice on the same folds, and the 6d grid was so flat near the top (runner-up gaps of 0.0001 and 0.0007) that it can pick a different, equally good setting by noise; the first version of this step did exactly that, and the review caught it as a departure from the signed design.
- **Platt recalibration.** Fitted on the out-of-fold predictions (each from a model that never saw that row), then applied to the final model fitted on all rows. It moves the logit by a slope and an intercept: the order of the risks, and so the AUROC, is unchanged.
- **Thresholds after recalibration.** The operating threshold is chosen on the recalibrated out-of-fold risks, because those are the risks the final, recalibrated model will produce. It is then fixed as a number.
- **The reference.** The pass criterion compares the test AUROC with the mean of the five fold AUROCs, recorded now, before anyone sees the test set.
- **The logit spread.** The final model is fitted on all development rows, the out-of-fold models on four fifths each, so its risks could be a little more spread out than those the recalibration was fitted on. The freeze measures the ratio; near 1 means the recalibration carries over.
- **Fingerprints.** Each saved model's predictions on the development rows are saved and hashed. The freeze reloads each model at once and checks it, and step 7c does the same before scoring: the model is loaded, not refitted, and must reproduce its saved predictions within 1e-9, proof that the model scored on the test set is the one frozen here.
- **The validation plan and its signature.** Written by code from the frozen record, dated, signed by the user before step 7c: the guide's defence against the claim that results were chosen after the fact (16.2). The signature is a separate record (`configs/validation_signoff.yaml`) with the hashes of the plan and the frozen record, so it is bound to exactly what was read; a test fails if either changes afterwards.

## Questions to test yourself
1. Why is the ablation run before the test set is opened, and what result would have meant a bug?
2. The model's AUROC against the hidden truth is higher than against the labels. What does that tell you about the labels?
3. Why is the Platt recalibration fitted on out-of-fold predictions and not on the final model's predictions on its own training rows?
4. Why is the operating threshold chosen after recalibration?
5. What does the reload check in step 7c protect against?
6. Why does the freeze keep the 6c and 6d settings instead of rerunning their grids after a feature is dropped?
7. Why must a rerun of the freeze refuse to overwrite an existing one?
8. Why is the signature stored with hashes of the plan, instead of a name typed into the plan?
