# Study notes: step 6d, LightGBM

## What was built
| File | What it does |
|---|---|
| `docs/design/phase6d_lightgbm.md` | The design note: the margin (H1), early stopping (H2), the grid (H3), monotone constraints (H4), reproducibility (H5) |
| `src/akosmd_risk/models/boosting.py` | The settings, the fit with early stopping and refit, out-of-fold predictions, the forward fit, the grid and the margin |
| `src/akosmd_risk/models/checks.py` | Shared by 6c and 6d: fold scores, the shuffle test, the too-good flags |
| `configs/models.yaml` (`checks:`, `lightgbm:`) | The shared check settings and every LightGBM setting |
| `scripts/run_lightgbm.py` | Reruns 6c's choice, runs the LightGBM grid, applies the margin; writes `docs/study/lightgbm_6d.md` |
| `tests/models/test_boosting.py` | Hand-built rows for every piece |
| `scripts/plant_model_bugs.py` | 13 new planted bugs (43 in all), all caught |

## How LightGBM is fitted inside one fold
For validation fold k, the four other folds are the training rows. Fold k + 1 (wrapping round) is the inner fold:
1. Fit on the three training folds that are not the inner fold, adding trees one at a time.
2. After each tree, measure the log loss on the inner fold; stop when it has not improved for 200 trees. The best tree count is the one with the lowest inner log loss.
3. Refit on all four training folds with the best count times 1.1 (a little more data supports a few more trees; guide 14.3).
4. Predict fold k, which none of these steps has seen.

Early stopping is itself learning from data: the tree count is chosen by looking at labels. If it looked at fold k, the score on fold k would be flattered. That is why the inner fold is a different fold; a test changes fold k's other rows and checks that one row's prediction does not move.

## Key ideas
- **Gradient boosting:** many small trees, each fitted to the errors the previous trees left. Few leaves and many rows per leaf keep each tree simple, so the model cannot learn from a handful of members.
- **Missing values:** LightGBM learns at every split which side a missing value goes, so no filling is needed. The `_missing` indicators are still in the file, which does no harm.
- **Monotone constraints:** where the direction is clinically certain (a higher HbA1c cannot lower diabetes risk, all else equal), the model is forbidden to say otherwise. With 585 diabetes events, a dip in risk at a higher value is far more likely noise than biology, and a clinician would not trust it.
- **The margin (H1):** a more complex model must earn its place. LightGBM must beat logistic regression by at least 0.01 AUROC on average and on at least 4 of the 5 folds. The folds are paired (the same rows for both models), so "wins on most folds" shows the gain is not one lucky fold.
- **The result:** LightGBM is slightly better on both tasks but misses the margin on both, so logistic regression goes to Phase 7. For diabetes HbA1c and fasting glucose carry almost everything, and a spline already captures their shape. For hypertension the gain is consistent (every fold) but below 0.01: a real but small improvement, and the borderline case the margin exists to decide.
- **Calibration:** with no class weights, the mean predicted risk matches the event rate on the folds. In the hypertension forward check LightGBM predicts a higher mean risk (about 0.36) than the latest year's event rate (about 0.31), though on its own training rows it matches. The cause is a shift in the features, not the model: the latest year's members have been observed longer (`demo_observable_days`) and have fewer missing labs, so the model meets feature values it saw less often in training. The report names the most shifted features; step 7b checks calibration on the test period, which is later still, and asks whether `demo_observable_days` (which grows with calendar time by construction) belongs in the model.
- **The forward check's early stopping:** it stops early on the earlier-period rows of the highest training fold (same period, different members), not on the latest earlier period; a later stopping set would be stricter but smaller.

## Questions to test yourself
1. Why must early stopping use a fold other than the one being scored?
2. Why refit on all four training folds after early stopping, and why times 1.1?
3. What does a monotone constraint forbid, and why only for some features?
4. LightGBM beat logistic regression on all 5 hypertension folds but is not chosen. Defend that, and say what would change your mind.
5. Why might gradient boosting gain little over a spline logistic regression when one feature dominates?
6. The shuffle test for LightGBM includes its early stopping. Why does that matter?
