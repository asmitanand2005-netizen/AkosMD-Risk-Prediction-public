# Study notes: step 7a, the evaluation module

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/evaluation/metrics.py` | Every measure of the report: AUROC, AUPRC, Brier score, calibration slope and calibration-in-the-large, observed over expected, the calibration table with Wilson intervals, the threshold table and the two ways of choosing a threshold, net benefit, the two-category NRI |
| `src/akosmd_risk/evaluation/bootstrap.py` | The member-level bootstrap and its percentile intervals |
| `src/akosmd_risk/evaluation/report.py` | The whole report for one task (`evaluate_task`) and its markdown (`render_task`), shared by 7a (development) and 7c (test) |
| `configs/evaluation.yaml` | J3's dropped feature, the bootstrap, the comparator rule, the risk bands, the operating-threshold rules, the table thresholds, the decision-curve ranges, the pass criteria |
| `scripts/evaluate_development.py` | A thin wrapper: the development out-of-fold predictions into `evaluate_task`; writes `docs/study/evaluation_dev_7a.md` |
| `tests/evaluation/test_metrics.py` | Every measure on an example worked out by hand |
| `scripts/plant_eval_bugs.py` | 29 planted bugs, all caught |

## Key ideas
- **Discrimination and calibration are different questions.** AUROC asks whether events get higher risks than non-events (the order). Calibration asks whether a predicted 3% means about 3 in 100 (the level). A model can rank perfectly and still be badly calibrated.
- **AUPRC beside the event rate.** For diabetes the event rate is 0.0047, which is what AUPRC would be for a model that knows nothing; an AUPRC near 0.09 is about 19 times that.
- **Calibration slope.** Regress the label on the logit of the predicted risk. A slope of 1 is ideal. Above 1, the risks are too bunched together (the model is too cautious); below 1, too spread out (overconfident). The development diabetes slope is about 1.18, which is why step 7b recalibrates.
- **Calibration-in-the-large.** Keep the logit fixed (an "offset") and fit only an intercept: it is how much every logit would have to move for the risks to average to the event rate. 0 is ideal; above 0, risks are too low overall.
- **The Newton solver.** These two regressions are small, so the module solves them itself (a few lines of Newton's method) instead of adding a statistics package. A test checks the slope against scikit-learn's. When there is no answer (complete separation, where every event has a higher risk than every non-event, or risks that are all equal), it returns NaN instead of a huge number or a crash, and the report counts the resamples where that happened.
- **Risk bands.** Tenths of risk are equal in size, so for diabetes the top tenth holds most of the events and the operating threshold sits inside it. Fixed risk bands (0.01, 0.02, 0.05 and so on) double as the histogram of risks and show calibration where decisions are made.
- **Wilson interval.** The usual "p plus or minus 1.96 standard errors" interval breaks when a group has very few events (it can go below 0). Wilson's interval stays inside 0 to 1, and the top tenths of diabetes risk have only a handful of events.
- **Thresholds and workload.** "Alerts per true case" (the guide's number needed to evaluate) turns a threshold into workload: at the diabetes operating threshold, about 29 repeat tests per new case found.
- **Net benefit.** True positives per member, less false positives per member weighted by t / (1 - t). Choosing a threshold t says how many false alarms one true case is worth; the decision curve shows whether acting on the model beats acting on everyone or no one at each t.
- **NRI with one threshold.** Among events, the share the model moves up past the rule, less the share it moves down: simply the sensitivity difference. Among non-events: the specificity difference. The development report shows the trade: the model catches fewer events than the rule (which flags 47% of check-ups) but clears far more non-events.
- **Member-level bootstrap.** A member with several index dates has related outcomes. Resampling rows would treat them as independent and make intervals too narrow; resampling members keeps them together. A test shows the member bootstrap is much wider when a member's rows repeat.
- **Every measure gets an interval**, including sensitivity, specificity and PPV at the operating threshold and the NRI: on the test set they are estimates too. The threshold itself stays fixed in every resample.
- **One code path for development and test.** `evaluate_task` builds the whole report from scores and a fixed threshold; the 7a script only feeds it development predictions. Step 7c will feed it the test predictions, so the one look at the test set runs only tested code.
- **What the interval leaves out.** The models are held fixed while resampling, so the interval reflects which members happened to be sampled, not how the model would change if refitted on other data.

## Questions to test yourself
1. A model has AUROC 0.93 and calibration slope 1.18. What is good and what is wrong about it?
2. Why is AUPRC always read beside the event rate?
3. What does calibration-in-the-large measure that the slope does not?
4. Why use a Wilson interval for each tenth of risk?
5. Why does the bootstrap resample members, and why must the model and the rule be scored on the same resample?
6. Explain the NRI against the rule at the operating threshold in terms of sensitivity and specificity.
7. Which numbers in the development report are met "by construction", and why?
