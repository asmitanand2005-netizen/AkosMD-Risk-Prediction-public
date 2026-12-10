# Phase 8 design: explanations and the model cards (on paper)

**Signed off on 2 Nov 2026 by the user: every recommendation of K1 to K9 accepted, including the review's changes to K4, K6 and K8.**

Written before any Phase 8 code. The user accepted the first version's recommendations on 24 Oct 2026; the independent review then changed K4 (groups), K6 (the check) and K8 (the reference risk), which the user accepted on 2 Nov 2026 (section 9). Nothing here changes a model: the models, recalibrations and thresholds are those frozen in step 7b and tested once in step 7c. The numbers come from `scripts/explanation_options_evidence.py` (a prototype; it writes `docs/study/explanation_options_8.md`), run on development rows only, except the 113 review samples, counted in `docs/study/error_samples_7d.md`; the floor of 0.01 and the flag line of 0.25 are design choices.

## 1. What Phase 8 must deliver

- **Explanations** (guide Part 17): which features matter most across members and in which direction (global), and for each member the top three to five factors in plain language (local), with the date of the data behind them.
- **The Phase 8 check** (CLAUDE.md): the explanations make clinical sense. This needs a concrete test declared in advance, or "makes sense" becomes whatever the plots happen to show (section 6).
- **A model card per task** (guide 17.7, Appendix B), every number from code.

Words used here: a feature's **contribution** for one member is how much it moves that member's predicted log-odds away from the **base value**, the mean log-odds over the development rows (for LightGBM, its TreeSHAP expected value). Contributions plus the base add up to the member's log-odds exactly. **SHAP values** are contributions defined by Shapley's rule; for an additive model they reduce to the simple form in section 3.

## 2. Which models are explained (K1)

| Option | What happens |
|---|---|
| **The main models; LightGBM only as a rough cross-check** (recommended) | Logistic regression is what the model card describes and what would be deployed, so its explanations are the ones reviewed. LightGBM's global ranking is shown beside it |
| Both models, fully | Twice the review work for a model that cannot be deployed (the 6d margin) |

The cross-check is rough: it shows whether the strongest signals are shared by two model types trained on the same data, so the ranking is not one model's quirk; it does not show the signal is real. The two quantities also differ: LightGBM's values are path-dependent TreeSHAP, not the interventional contributions of section 3; its monotone constraints force the direction of six diabetes and four hypertension features; and the diabetes logistic regression has only 10 features, so its top 10 is its whole model. The two models share 7 of their top 10 features for diabetes and 9 of 10 for hypertension.

## 3. How the contributions are computed (K2)

- **Logistic regression is additive in its inputs.** Each feature reaches the log-odds only through its own expanded columns (its median fill, clipping and spline pieces, or its standardised value) plus its missing indicator, a separate input that enters linearly. A feature's contribution is the sum, over these columns, of the weight times the column minus its mean over the development rows. For an additive model that is exactly its interventional SHAP value with the development rows as the background (treating features as independent, which is what "interventional" means); grouping a feature with its indicator, or features into a group, keeps it exact.
- **The evidence checks it two ways.** Base plus contributions equals the log-odds within 1.8e-15 on every development row. Additivity alone cannot catch an expanded column credited to the wrong feature, so the contributions are also compared with the slow definition (each feature replaced by its value in 200 background rows, for 20 rows): largest gap 3.7e-15 (diabetes) and 9.3e-16 (hypertension). Step 8b keeps this as a unit test and takes the column ownership from the spline transformer, checking the counts.
- **LightGBM computes its own TreeSHAP values** (`pred_contrib=True`); base plus contributions equals its log-odds within 1.2e-14.
- **The scale.** The frozen Platt recalibration is a straight line on the log-odds scale (slope a, intercept b), so a contribution on the scale of the reported risk is a times the raw one, and the base becomes a times it plus b. Step 8b takes the raw log-odds from the model directly, not from the clipped logit of its risk (which would break the identity below a risk of 1e-6; the smallest development risk is far above that).
- **No new package.** The `shap` package would add a dependency and, for a pipeline with splines, an approximation where the exact answer is one line of algebra.
- Contributions are in log-odds, so members see **direction and rank**, never "this factor adds 3%" (guide 17.2).

## 4. Background and rows (K3)

- **Background: the development rows**, the population the model learnt from; the base value is their mean log-odds. On the risk scale it is not a typical risk: for diabetes the base is 0.00046 while the mean recalibrated risk is 0.00484 and the median 0.00026 (hypertension: 0.292, 0.312 and 0.291). Arrows are relative to the base.
- **Global summaries on the development rows**; the check (section 6) is repeated on the test rows, which are already open and only read.
- **Local explanations for the review samples of step 7d** (113 in `docs/study/error_samples_7d.md`), so the error review sees what drove each risk.

## 5. Groups and reason texts (K4, K5)

Related features are summed into a group before ranking (guide 17.2). Groups, revised after the review (a missing indicator joins its feature):

| Group | Features |
|---|---|
| Blood sugar | `lab_hba1c_*`, `lab_fpg_*`, `lab_prediabetic_last`, `lab_diabetic_ever` (the range flags come from the same results) |
| Glucose testing | `lab_glucose_tests_n`, `lab_days_between_glucose_tests` (how often tested: a suspicion signal) |
| Kidney function, Cholesterol | `lab_egfr_last`; `lab_chol_last` |
| BMI and weight | `kiosk_bmi_last`, `kiosk_weight_change_365` |
| Kiosk BP | `kiosk_sbp_*`, `kiosk_dbp_*` |
| Kiosk visits | `kiosk_visits_n`, `kiosk_days_since_prev` |
| Pulse | `kiosk_pulse_last` |
| Home BP levels | `home_sbp_mean_30`, `home_dbp_mean_30`, `home_sbp_sd_30`, `home_share_high_30`, `home_morning_evening_sbp_90` |
| Home BP monitoring | `home_has_data_90`, `home_sessions_n_30`, `home_days_measured_30`, `home_days_since_last`, `home_manual_share_90` |
| BP medicines | `rx_bp_*` |
| Other medicines | the other `rx_*` |
| Age, Sex, Family history | `demo_age`; `demo_male`; `demo_fam_*` |
| Raised-sugars consult, Consults, Other diagnoses | `dx_prediabetes`; `dx_consults_n`; the other `dx_*` |

Home BP monitoring is split from Home BP levels so that "you measure often" is never presented as "your BP is high" (the two have different declarations in section 6). Group sizes in the evidence: diabetes is dominated by Blood sugar (1.839); hypertension by Kiosk BP (0.382), Home BP levels (0.360) and Home BP monitoring (0.242).

**Reason texts (K5)**: each group gets a plain-language template filled with the member's values and dates (guide 17.3), for example "Latest HbA1c 6.1% and fasting glucose 112 mg/dL (12 Aug 2025), in the prediabetes range; HbA1c rising 0.2% per year". A value that was not measured shows as "not measured in the last N days", never as the filled median. The wording never implies cause (guide 17.6): factors are "associated with higher predicted risk", not "due to". How monitoring groups are worded is part of the templates the user approves in step 8b.

## 6. The Phase 8 check: clinical sense, declared in advance (K6)

The expected direction of every feature in the main models is declared here before any model contribution's direction is computed. This is not fully blind: step 6c printed the single-feature AUROC of five features per task, step 7d showed results by age, and the top-15 list was known when these were written.

**Families.** A feature is judged alone only when no other feature in its model measures the same quantity. Otherwise its family is judged: the sign of the rank correlation between the family's summed contribution and the family's anchor (rows where the anchor was measured); the members' own signs are reported, not judged. With a last value in the model, a slope's own contribution can point either way (a rising path, or regression to the mean after a noisy low reading), so slopes are declared "ambiguous given the last value".

| Family | Members (those in the model) | Anchor (higher means higher risk) |
|---|---|---|
| Blood sugar | `lab_hba1c_last`, `lab_hba1c_slope_year`, `lab_fpg_last`, `lab_fpg_slope_year`, `lab_prediabetic_last` | `lab_hba1c_last` and `lab_fpg_last` (both must match) |
| Kiosk BP | `kiosk_sbp_*`, `kiosk_dbp_*` | `kiosk_sbp_mean_90` and `kiosk_dbp_mean_90` |
| Home BP levels | the five Home BP levels features | `home_sbp_mean_30` |
| BMI and weight | `kiosk_bmi_last`, `kiosk_weight_change_365` | `kiosk_bmi_last` |
| BP refills | `rx_bp_days_since_last`, `rx_bp_blocks_dispensed_180` | `rx_bp_days_since_last` |
| BP treatment changes | `rx_bp_classes_180`, `rx_bp_class_added_180`, `rx_bp_new_start_180` | `rx_bp_classes_180` |

**Mechanism in the generator.** The data are synthetic, so a feature can only carry signal if the generator gives it a path (`docs/design/phase2_disease_model.md` sections 6 and 8; Phase 5 design section 7). That column is declared too: a mismatch on a feature without a mechanism reads as "no signal in the synthetic data", a recorded cause, and the feature is checked again on real data.

**Diabetes** (onset comes from the hidden glycaemia; its decline is faster with family history, BMI, age and male sex):

| Feature | Expected: higher value means | Why | Mechanism in the generator |
|---|---|---|---|
| `lab_hba1c_last`, `lab_fpg_last` | higher risk | glycaemia is the path to diabetes | yes, direct |
| `lab_hba1c_slope_year`, `lab_fpg_slope_year` | ambiguous given the last value; reported | rising glycaemia, but regression to the mean after a noisy reading | yes (declines), offset by measurement noise |
| `lab_prediabetic_last` (flag) | higher risk | prediabetes is the main precursor | yes, direct |
| `kiosk_bmi_last` | higher risk | obesity (Asian cut-offs) | yes |
| `demo_age` | higher risk | incidence rises with age | yes |
| `demo_fam_hx_diabetes` (flag) | higher risk | inherited risk | yes |
| `dx_prediabetes` (flag) | higher risk | a clinician noted raised sugars | indirect (inferred from notes after raised results) |
| `demo_male` (flag) | no expectation | small and inconsistent sex differences in Indian data | yes, small |

**Hypertension** (loss of control comes from adherence lapses; the BP trend rises with age, male sex, family history and BMI; there is no glycaemia or kidney term):

| Feature | Expected: higher value means | Why | Mechanism in the generator |
|---|---|---|---|
| Kiosk and home BP levels and means (`kiosk_sbp_index`, `kiosk_dbp_index`, `kiosk_sbp_mean_90`, `kiosk_dbp_mean_90`, `kiosk_sbp_max_365`, `home_sbp_mean_30`, `home_dbp_mean_30`), `home_share_high_30` | higher risk | closer to the 140/90 line, less margin | yes |
| `kiosk_sbp_sd_365`, `home_sbp_sd_30` | higher risk | unstable BP | indirect (lapses move BP) |
| `kiosk_sbp_slope_year` | ambiguous given the last value; reported | rising BP, or regression to the mean | weak (personal rise; lapses) |
| `home_morning_evening_sbp_90` | higher risk | a morning surge | none (a fixed device offset) |
| `rx_bp_classes_180`, `rx_bp_class_added_180` | higher risk | harder-to-control hypertension | yes (a second drug after a high reading; a lapse loses both) |
| `rx_bp_new_start_180` | higher risk | not yet stable | yes (the effect builds over a month) |
| `rx_bp_days_since_last` | higher risk | a longer gap since the last refill suggests poor adherence | yes, diluted (about 40% of refills happen outside AkosMD) |
| `rx_bp_blocks_dispensed_180` | lower risk | more supply dispensed, better adherence | yes, diluted the same way |
| `rx_nsaid_n` | higher risk | NSAIDs raise BP | none |
| `rx_glucose_lowering`, `dx_diabetes`, `lab_hba1c_last` | higher risk | diabetes makes control harder | none (only through age and BMI) |
| `demo_age`, `kiosk_bmi_last`, `demo_fam_hx_hypertension` | higher risk | established risk factors | yes |
| `kiosk_weight_change_365` | higher risk | weight gain | weak |
| `lab_egfr_last` | lower risk | better kidney function | none (an age and sex proxy) |
| `lab_chol_last`, `rx_statin`, `kiosk_pulse_last`, `demo_male` | no expectation | weak or inconsistent links to control | none, except sex (yes) |
| Measurement intensity: `home_has_data_90`, `home_sessions_n_30`, `home_days_measured_30`, `home_days_since_last`, `home_manual_share_90`, `kiosk_visits_n`, `kiosk_days_since_prev`, `dx_consults_n` | no clinical expectation; reported | how often a member is measured, not how ill they are | two opposite paths: home measuring falls during a lapse, while a label needs readings in the window to see a loss of control (step 7d found the labels catch more true losses among home BP users); the manual share has none |

The hypertension model's largest single contribution is `home_sessions_n_30` (0.244). Declaring it "no clinical expectation" now, with the reason, is more honest than finding a story for it after seeing its direction.

**The check**, for each task's main model:
1. **Direction**: every judged unit (a feature judged alone, or a family) whose mean absolute contribution on the recalibrated log-odds scale is at least 0.01 (the development ranking) must show its declared sign. Units below the floor, and features declared "no expectation" or "ambiguous", are reported with their direction, not judged. Every declared feature's direction is reported, judged or not, with the mean contribution of rows where it was missing against rows where it was measured. Diabetes has 6 units, 5 above the floor (`dx_prediabetes` is 0.000); hypertension has 24, 18 above it. For a spline feature, the share of its 5th to 95th percentile range where the contribution curve slopes against the declaration is also reported; above 0.25 it is a flag, treated like a mismatch.
2. **Perturbation** (guide 16.5, deferred from Phase 7), on the test rows where the feature was measured, for each feature judged alone: a continuous value moved by plus and minus one development standard deviation, then passed through the frozen preparation, which may clip it (the share of rows where clipping absorbed the shift is reported); a 0 or 1 flag flipped; a count moved by one, never below 0. The mean change in risk must have the declared sign. For an additive model this largely repeats check 1; it is kept because the guide asks for it and it reads the effect on the risk scale at each member's own values.
3. **Agreement**: each judged unit's direction on the test rows matches its direction on the development rows.

**When the check passes.** It passes when no judged unit mismatches, or when every mismatch and flag has a cause shown by code (a generator mechanism, a label effect, or "no signal in the synthetic data" for a feature without a mechanism), recorded in DECISIONS.md and signed off by the user. An unexplained mismatch, or a bug in the explanation code, blocks it until resolved. A bug traced to the frozen model or its features goes to the user as a fix PR on `main`; Phase 8 never changes a model.

## 7. What is not done, and why (K7)

| Guide item | Here |
|---|---|
| SHAP interaction values (17.1) | Logistic regression is additive on the log-odds scale: no interactions there by construction. LightGBM's would need the `shap` package; LightGBM is not deployed |
| Partial dependence and ICE plots (17.1) | On the log-odds scale they have the same shape as the contribution curve for an additive model; on the risk scale the logistic link alone makes curves differ by baseline |
| Risk tiers and a suggested action (17.4) | A single frozen operating threshold and no tiers or suggested actions: there are no agreed AkosMD care pathways yet |
| Data freshness (17.4) | Each local explanation shows "data as of" (the latest available time among its inputs); a factor whose data fall outside its window shows as "not measured". No separate low-confidence flag: the out-of-distribution detector is not built |
| Clinician display tested with 5 to 10 users, feedback capture (17.4) | Needs real users and a product; listed in the model card as not done |
| Member-facing output (17.5) | Out of scope for version 1, as the guide advises |

**The reference risk (K8)**, revised: the guide's card shows "Typical for age/sex: 6%". Recommended: the **median** recalibrated risk of development members in the same age band and sex. The mean would overstate "typical": for diabetes it is more than 18 times the median (0.00484 against 0.00026). The card says that the factor arrows are relative to the whole development population's mean log-odds, not to this band.

## 8. The model cards and the steps (K9)

- One card per task, `docs/model_card_diabetes.md` and `docs/model_card_hypertension.md`, with Appendix B's sections, Monitoring included (not deployed; what would be monitored; no retraining triggers set). The numbers come from code: the frozen record, the step 7c report, the step 7d report and step 8b's explanations; the fixed text (intended use, out-of-scope uses, ethics) comes from a reviewed template. Regulatory status: a research prototype on synthetic data, not a medical device. Version 1 is the freeze of 23 Oct 2026.
- **Plots**: the summary plot and the dependence plots of the top features (guide 17.1 asks clinicians to review them) need `matplotlib`, pinned in the lock file; each plot is also given as a table of binned values, so every number is in the text.
- **Steps** (adjusting CLAUDE.md's draft): 8a this design; 8b explanations, reason texts, the reference risk and the clinical-sense check (the Phase 8 check); 8c the model cards.

## 9. Decisions for you

The user accepted the first version on 24 Oct 2026. The review changed K4, K6 and K8 (marked); the user accepted the changed versions on 2 Nov 2026. K1, K2, K3, K5, K7 and K9 are only reworded or clarified.

| # | Question | Recommendation | Other options |
|---|---|---|---|
| K1 | Which models | The main models; LightGBM's ranking as a rough cross-check | Both fully |
| K2 | Method | Exact additive contributions for logistic regression, checked against the slow definition; LightGBM's own TreeSHAP; no `shap` package; recalibrated log-odds scale; direction and rank for members | Add the `shap` package |
| K3 | Background and rows | Development rows as background and for the global summaries; the check repeated on test rows; local explanations for the 113 review samples | Test rows only |
| **K4 (changed)** | Groups | As section 5: Blood sugar merges the HbA1c, fasting glucose and range-flag groups; Home BP is split into levels and monitoring | The first version's groups |
| K5 | Reason texts | Templates with the member's values and dates, "not measured" when missing, non-causal wording, approved by the user in 8b | Group names only |
| **K6 (changed)** | The Phase 8 check | As section 6: families for overlapping features, slopes ambiguous, a floor of 0.01, the generator mechanism column, every feature reported, a defined perturbation, and an exit rule | The first version's check |
| K7 | Left out | As section 7, with tiers, actions and freshness stated | Add the `shap` package for interactions |
| **K8 (changed)** | Reference risk | The median development risk for the member's age band and sex | The mean (the first version) |
| K9 | Cards, plots, steps | One card per task from code, with Monitoring; `matplotlib` pinned for the plots, with tables; steps 8a, 8b, 8c | Tables only, no plots |

## 10. Questions to test yourself

1. Why is a logistic regression's SHAP value just its weights times the centred columns, and what assumption does that rest on?
2. Why can additivity not catch a column credited to the wrong feature, and what check can?
3. Why can a slope's contribution point the "wrong" way when the last value is also in the model?
4. Why declare the generator's mechanisms, and what does a mismatch on a feature without one tell you?
5. The hypertension model's largest contribution is the number of home BP sessions. Why might that be a property of the labels rather than of the members' blood pressure?
6. Why is the base value not a typical member's risk, and why use the median for the reference risk?
7. Two different models agree on 9 of their top 10 features. What does that tell you, and what does it not?
