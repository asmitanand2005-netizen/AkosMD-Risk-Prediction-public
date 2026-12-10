# Study notes: step 6c, logistic regression

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/models/logistic.py` | `Prepare` (fill, clip, splines), the model, out-of-fold predictions, the forward fit, the shuffled labels, the choice of settings |
| `configs/models.yaml` (`logistic:`) | Knots, the distinct-value minimum, the clipping quantiles, the C grid, the core feature sets, the shuffle seeds |
| `scripts/run_logistic.py` | The grid, the chosen model beside the rule, the forward check and the shuffle test; writes `docs/study/logistic_6c.md` |
| `tests/models/test_logistic.py` | Hand-built rows for every piece, including the "change the rest of the validation fold" test |
| `scripts/plant_model_bugs.py` | 18 new planted bugs (30 in all), all caught |

## How a row becomes model inputs
1. **Fill:** a missing value gets the training fold's median. The `_missing` indicator from Phase 5 enters beside it, so the model can tell a filled value from a measured one.
2. **Clip:** a continuous column (10 or more distinct values) is clipped at the 1st and 99th percentiles of its measured training values. Kiosk slopes reach -133 mmHg/year (outside review 4, C5); without clipping, one such value would decide a linear term or the outer spline knot.
3. **Spline:** 4 knots at quantiles of the measured values, cubic pieces. Quantile knots put the same number of members in each piece; evenly spaced knots would waste pieces on the sparse tails. Knots come from measured values only: a slope missing for 57% of rows would otherwise put its knots on the filled median, where they coincide.
4. **Linear terms:** 0 or 1 flags and small counts, and any continuous column whose knots still coincide, enter as one standardised term. Flags are not clipped: a flag set for 0.4% of rows would be clipped to 0 at its 99th percentile.

Every one of these limits is learnt on the training fold only. The test `test_a_validation_row_depends_on_nothing_else_in_its_fold` changes every other row of a validation fold (labels flipped, values tripled) and checks that one row's prediction does not move.

## Key ideas
- **Splines:** a logistic model is linear in its inputs. A spline turns one number into a few curved pieces, so the model can learn that risk rises steeply above an HbA1c of 6% and little below it, and still be explained piece by piece.
- **L2 penalty and C:** the penalty shrinks coefficients towards zero; a smaller C means a stronger pull. It matters when events are few (585 diabetes events against about 100 inputs). C is chosen by the folds.
- **No class weights:** with an unpenalised intercept and no weights, the fitted risks average to the event rate, so a predicted 2% means about 2 in 100. Weighting the rare class would push every risk up.
- **The core set:** a smaller candidate set (about 10 features per task, each with its indicator), chosen against the full set by the folds (design 4). For diabetes the core set wins by a hair; for hypertension the full set wins clearly, because no single feature dominates.
- **Choosing on the same folds flatters slightly.** Twelve settings were tried and the best mean kept; the gap to the runner-up bounds the flattery. Phase 7's test set gives the honest number.
- **The shuffle test, and what to score it against.** Every label is shuffled, the model is fitted on the shuffled labels and each validation fold is scored against *its shuffled labels*. Nothing links the features to those labels, so the mean AUROC should be about 0.5; if anything from the validation rows leaks into the fit, the model recalls their labels and lifts the score. The first version scored against the *true* labels, and the independent review showed why that fails: a model fitted on noise still leans at random on HbA1c, and against the true labels that lean alone swings a single shuffle anywhere from 0.36 to 0.72. In the reviewer's experiment a model fitted on all rows (a planted leak) looked the same as the clean one against the true labels, but scored about 0.56 against 0.50 for the clean one against the shuffled labels.
- **Choosing settings:** the highest mean AUROC wins (G7). The report prints the gap to the runner-up, which is far below the fold-to-fold spread: the choice between, say, C = 0.03 and 0.1 is noise, and it hardly changes the model.
- **Too good?** The diabetes model's AUROC is about 0.93. HbA1c alone reaches about 0.90, and the report prints the strongest single features beside the model so the score can be read against them. The rule scores less because it throws away how far into the prediabetic range a member is. Phase 7d investigates further.

## Questions to test yourself
1. Why are the medians, limits and knots fitted inside each training fold, and what would go wrong if they were fitted on all development rows?
2. Why are knots placed at quantiles of the measured values rather than of the filled values?
3. Why must a rare 0 or 1 flag not be clipped at its 99th percentile?
4. Beyond the outer knots the spline is constant. Then why does clipping still matter?
5. Why does the model use no class weights, and what does the mean predicted risk show?
6. Scored against the true labels, one shuffle gave 0.72 for diabetes. Why is that not evidence of a leak, and why does scoring against the shuffled labels catch a leak that this misses?
7. The diabetes model beats the rule by a wide margin. What would you check before believing it?
