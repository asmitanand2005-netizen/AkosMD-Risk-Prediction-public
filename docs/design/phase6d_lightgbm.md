# Step 6d design note: LightGBM and the margin over logistic regression

The Phase 6 design (`docs/design/phase6_models.md` section 5, signed off 22 Oct 2026) fixes the frame: missing values left to LightGBM, settings tuned by the grouped cross-validation, early stopping on an inner fold, no class weights, and a margin over logistic regression "decided in 6d's design note". This note settles the details, H1 to H5. **Signed off by the user on 23 Oct 2026: every recommendation accepted**, and in Phase 7 LightGBM is scored beside logistic regression as a pre-declared secondary model. They were built as recommended, and each is one setting in `configs/models.yaml`, so a different choice changes the config, not the code.

## H1. The margin LightGBM must beat logistic regression by
Guide 14.1: "Each step must beat the previous one on validation data by a meaningful margin to justify its added complexity." Logistic regression is easier to explain to a doctor and to check; LightGBM must earn its place.

| Option | Rule |
|---|---|
| **Recommended** | Mean out-of-fold AUROC at least **0.01** higher than step 6c's chosen logistic regression, **and** higher on at least **4 of the 5** folds |
| Looser | Any mean gain larger than twice its standard error over the folds |
| Stricter | 0.02 (the top of the guide's 14.4 range for what tuning adds) |

Why 0.01: guide 14.4 says tuning alone adds 0.005 to 0.02 AUROC, so a gain below 0.01 is within what fiddling with settings buys. Why 4 of 5 folds: a mean can be carried by one lucky fold; the folds are paired (the same rows), so winning on most of them shows the gain is not one fold's noise. If LightGBM misses the margin, logistic regression stays the main model for that task and Phase 7 evaluates it; LightGBM is still reported.

## H2. Early stopping on an inner fold
For outer fold k, the training rows are the other four folds. Fold k + 1 (wrapping round) is the inner fold: LightGBM is fitted on the other three, and stops when the log loss on the inner fold has not improved for 200 rounds (at most 5,000). It is then refitted on all four training folds with the best round count times 1.1 (guide 14.3: a little more data supports a few more rounds), and predicts fold k. The inner fold is a whole fold, so it is grouped by member like everything else; fold k is never seen. Other option: no refit (fit on three folds only), which handicaps LightGBM against logistic regression fitted on four.

## H3. The settings tried
A small grid, scored like step 6c's: the number of leaves (7, 15, 31) by the minimum rows in a leaf (100, 400), on each candidate feature set (all features, step 6c's core set): 12 settings. The rest are the guide's 14.3 values (learning rate 0.03, 70% of features and 80% of rows per tree, L1 0.1, L2 1.0). Why not Optuna with 50 to 200 trials (guide 14.4): it is not installed, it costs ten times as much, and the guide expects tuning to add only 0.005 to 0.02; a grid that size is enough to show whether LightGBM beats logistic regression at all. The highest mean AUROC wins (G7); a tie goes to the smaller set, then fewer leaves, then more rows per leaf.

## H4. Monotone constraints
Guide 14.3: where the clinical direction is certain, the model may not let risk fall as the value rises, all else equal. Recommended:
- Diabetes: `lab_hba1c_last`, `lab_hba1c_max`, `lab_fpg_last`, `lab_fpg_max`, `kiosk_bmi_last`, `demo_age` (risk rises).
- Hypertension: `kiosk_sbp_index`, `kiosk_dbp_index`, `kiosk_sbp_mean_90`, `kiosk_dbp_mean_90` (risk of losing control rises with the current pressure).
Other option: none. Why: a clinician distrusts a model whose risk dips at a higher HbA1c, and with 585 diabetes events a dip is more likely noise than biology.

## H5. Reproducibility
Seed 42, `deterministic` on, row-wise histograms forced and 4 threads fixed, so a rerun gives the same numbers. No class weights (guide 14.5): the predicted risks stay on the scale of the event rate.

## Checks (as step 6c)
Hand-built tests of each piece (the inner fold, the refit rounds, the constraints, a validation row that depends on nothing else in its fold), planted bugs, the shuffle check scored against the shuffled labels, the forward-chaining check, and the too-good flags (guide 12.5).
