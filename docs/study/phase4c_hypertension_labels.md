# Study notes: step 4c, the hypertension labels

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/labels/bp.py` | BP readings (a systolic and a diastolic row of one moment) and home sessions (readings within 2 minutes of a session's first reading). Shared with the vitals features of step 5d |
| `src/akosmd_risk/labels/hypertension.py` | Kiosk readings as candidate index dates (D9), inclusion, the at-risk checks (diagnosed, treated, controlled at T; D4, D7, D16) and the label from the outcome rule in (T, T + 182 days] (4.3, D15, D20) |
| `src/akosmd_risk/checks/hypertension_truth.py` | The truth months of design 7.3: truly controlled in the index month, truly uncontrolled in a window month |
| `scripts/hypertension_label_report.py` | Writes `docs/study/hypertension_labels_4c.md`, the truth report, from code |
| `tests/labels/test_hypertension.py`, `test_hypertension_pipeline.py` | Hand-built members (design section 8 test 8) and the integration test |

## Key ideas
- **Loss of control, not persistence (D16).** A member already uncontrolled at T is not "predicted" to be uncontrolled a few weeks later: the index reading, the 90-day kiosk mean and the outcome rule over the last 90 days must all say controlled. Otherwise the model would mostly learn "high BP stays high", which the care team already sees.
- **No phenotype, a window per index date.** Uncontrolled BP comes and goes, so each index date's label comes from its own window. Nothing before T can help complete it: a high reading 20 days before T and one 10 days after are not a pair.
- **Two routes, two thresholds.** Kiosk: two readings of 140/90 or more at least 7 days apart. Home: 8 sessions in 14 days averaging 135/85 or more (home readings run lower). Home and kiosk values are never pooled.
- **Sessions, not readings (D15).** A home cuff often takes 2 or 3 readings per sitting; counting sittings stops one sitting from looking like several days of evidence. Sessions are anchored to their first reading, so a session never lasts more than 2 minutes.
- **Manual entries left out (D8).** Typed home readings are not used for the label; a reading with no entry mode counts as a device reading. The report shows the label with manual entries included.
- **Checked against an independent implementation.** On 20,000 members (seed 42) the step 4c code and the step 4a evidence prototype agree on the status, reason and label of all 179,170 candidate kiosk readings.
- **The truth report has no pass mark (D17).** PPV against the construct is well below 0.90, as the evidence showed before sign-off. For each positive with no truly uncontrolled month, the report measures how many standard deviations of measurement noise its completing evidence needed; none needed more than 3. Kiosk-route ones are the regression-to-the-mean warning of design 4.1 (a true BP a little under 140/90 plus one noisy reading). Home-route ones come mostly from the diastolic side: the home threshold (85) is 5 below the clinic one, but the synthetic home diastolic runs only about 2 to 4 below the truth, so a true diastolic of 86 to 89 can complete the home route.

## Questions to test yourself
1. Why is the hypertension index time the kiosk reading's sync time, not its measurement time?
2. Why must a member be controlled at T, and what would the model learn without that rule?
3. Why can't a high reading before T pair with one after T?
4. Why do home and kiosk readings have different thresholds, and why are they never averaged together?
5. What is a session, and why is it anchored to its first reading?
6. Why is PPV against the truth well below 0.90, and why is that not a reason to change the rule now (D17)?
7. Members with a home cuff have more ways to be labelled: where does the report show whether that biases the labels?
8. What does "the noise needed, in standard deviations" measure, and why was the first, looser check not informative?
