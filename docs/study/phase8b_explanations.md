# Study notes: step 8b, explanations and the Phase 8 check

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/explain/contributions.py` | Each feature's exact contribution to a member's log-odds: for logistic regression, the weights times the feature's own expanded columns minus their development mean; LightGBM's own TreeSHAP values; the recalibrated scale; a slow brute-force check |
| `src/akosmd_risk/explain/groups.py` | The K4 groups, each member's top five factors, and the K8 reference risk (the median development risk by age band and sex) |
| `src/akosmd_risk/explain/check.py` | The Phase 8 check (K6): units and families, declared directions, the 0.01 floor, the curve flag, the perturbation on test rows, development against test agreement |
| `src/akosmd_risk/explain/reasons.py` | Plain-language reason texts from templates (K5), approved by the user with four fixes |
| `src/akosmd_risk/explain/freshness.py` | "Data as of" (K7): the latest available time, at or before the index time, among the sources the model reads |
| `configs/explanations.yaml` | Groups, families, the declared directions (checked against the design by a test), the reason templates |
| `scripts/explain_models.py` | Writes `docs/study/explanations_8b.md`: exactness, rankings, the check (with each family member reported), the reference risk, and all 113 review samples explained (it stops if any sample has no test row) |
| `scripts/mismatch_causes_8b.py` | Writes `docs/study/mismatch_causes_8b.md`: the causes of the check's mismatches, against the hidden truth, on development rows: by fifths, within age bands, the refill gap's mechanism and an adjusted HbA1c and eGFR comparison |
| `scripts/plant_explain_bugs.py` | 49 planted bugs in the explanation code, all caught |

## Key ideas
- **Why logistic regression needs no SHAP package.** It is additive on the log-odds scale: each feature reaches the log-odds only through its own columns. So a feature's contribution is just its weights times its columns minus their average, and that is exactly its Shapley value with the development rows as background. The slow definition (swap the feature with background values, average the change) agrees to within about 1e-15.
- **Additivity is not enough.** Contributions can add up to the right total and still credit a column to the wrong feature. Only the slow definition catches that; a test plants exactly that mistake.
- **Declared before looking.** Every feature's expected direction was written in the design before any model direction was computed. Otherwise "makes clinical sense" becomes whatever the plots happen to show.
- **Families and the floor.** Features measuring the same thing (the last HbA1c and its slope) are judged together against an anchor; a slope alone can point either way once the last value is in the model. Tiny features are reported, not judged, so noise cannot fail the check.
- **A mismatch is a question, not a verdict.** Three hypertension units pointed the "wrong" way. Code then showed why: a longer BP refill gap truly goes with less loss of control in a cohort selected as controlled. The mechanism is in the cause report: the longer the gap, the more members are in a true treatment lapse at the index date (2% in the shortest fifth, 47% in the longest); a member who is off treatment yet still controlled had a lower true BP at joining and loses control less often, and within each lapse status the gap's link mostly disappears. HbA1c and eGFR show no clear link with a true loss of control after adjusting for age, sex, BMI, the diabetes flags and the kiosk BP means (every 95% interval holds 0), because the generator gives them no path. The user signed off each cause; nothing about the model changed. One open point: for eGFR the label leans the opposite way to the truth (see `docs/NEXT.md`).
- **A family member's own sign is reported, never judged.** Inside the BP refill family, a longer gap and more refilled months both point to lower risk: two collinear features can share the family's effect in odd ways, which is why the design judges the family, not its members.
- **Agreement is a weak check for a single feature.** For a feature judged alone in an additive model, its contribution is a fixed curve of its own value, so the direction on test rows can only differ from the development rows if the test values fall on another part of a curve that changes direction. It almost always agrees; it means more for families, whose sum mixes several features.
- **Dates are UTC.** Step 7d wrote each index date as the UTC date of the index time; matching it on the Indian date first lost 14 of the 113 samples (an index time after 18:30 UTC is the next day in India). The script now matches on the UTC date and stops if any sample is missing.
- **Reproducible, but not to the bit across machines.** Rebuilt on the laptop, every cohort and the split matched exactly, but floating-point details differ between processors, so the models agree with the signed freeze only to within 3e-5. The models are now committed so every machine uses the same ones.

## Questions to test yourself
1. Why is a logistic regression's SHAP value its weights times the centred columns, and what assumption does that rest on?
2. Why can additivity not catch a column credited to the wrong feature, and what can?
3. Why judge the HbA1c slope only as part of the Blood sugar family?
4. Why was "longer refill gap, higher risk" wrong for this cohort, and would you expect the same on real data?
5. Why show the median, not the mean, as "typical for your age and sex"?
6. Why does a reason text say "associated with a higher predicted risk" and never "because of"?
7. Why does a longer refill gap go with less loss of control among members controlled at the index date, and what single table in the cause report shows it?
8. Why is "the test direction agrees with the development direction" a weak check for a feature judged alone?
