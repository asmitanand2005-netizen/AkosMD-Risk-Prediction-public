# Study notes: step 6b, the rule baselines

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/models/data.py` | `development_rows`: the development rows (through the split loader) with their label and features; the one way Phase 6 code gets rows |
| `src/akosmd_risk/models/folds.py` | 5 folds grouped by member and stratified by label; the forward-chaining check |
| `src/akosmd_risk/models/baselines.py` | The rules and their scores (AUROC, AUPRC; sensitivity, specificity and PPV for 0 or 1 rules) |
| `configs/models.yaml` | The fold settings and the rule cut-offs |
| `scripts/run_baselines.py` | Scores the rules fold by fold and writes `docs/study/baselines_6b.md` |
| `tests/models/test_baselines.py` | Hand-built rows for every piece, a hand-worked AUROC, and the guard that keeps Phase 6 away from the test set |
| `scripts/plant_model_bugs.py` | 12 planted bugs, all caught (6c and 6d add theirs) |

## The baselines
| Task | Rule | Why |
|---|---|---|
| Diabetes | Prediabetic range at the last glucose sampling day (HbA1c 5.7 to 6.4% or fasting glucose 100 to 125 mg/dL) | What a doctor already looks at: prediabetes is the main road to diabetes |
| Diabetes | Partial Indian Diabetes Risk Score: age bands (below 35: 0, 35 to 49: 20, 50 and over: 30) plus 10 for a recorded family history | The standard Indian screening score; AkosMD records no waist or physical activity, so it is partial |
| Hypertension | High-normal index reading (systolic 130 or more, or diastolic 85 or more) | A controlled member near the line is likelier to cross it |

## Key ideas
- **A baseline is the bar to beat** (guide 14.1). A model that cannot beat a one-line rule is not worth its complexity.
- **Same folds for everyone.** Every Phase 6 model is scored on the same five member-grouped folds, so differences are not luck of the split. The spread between folds shows how much a score moves by chance.
- **Development only.** `development_rows` goes through the split loader, and a test fails if any other file in `src/` or `scripts/` names the split, cohort or feature files. It is a text scan: it catches the plain mistake, not a file name built from pieces. `development_rows` also refuses a feature file holding a label-table column.
- **AUROC for a 0 or 1 rule.** A rule with two values has a ROC curve with one corner; its AUROC is the average of sensitivity and specificity. It is still comparable with a model's AUROC.
- **AUPRC and the event rate.** With 0.47% diabetes events, an AUPRC of 0.010 is about twice the event rate: useful information, but far from a precise test. PPV at the rule is 1%.
- **The forward-chaining check** validates on the 12 months before the test period with members chosen by fold, not by who appears in that period (that would repeat the outcome bias of the split design's first draft).
- **Synthetic caution.** The prediabetic rule catches 99% of synthetic onsets because the simulator moves every onset through the prediabetic range; real data will be messier.

## Questions to test yourself
1. Why must the model and the baseline be scored on the same folds?
2. A 0 or 1 rule has sensitivity 0.988 and specificity 0.534. What is its AUROC, and why?
3. Why is an AUPRC of 0.010 not as bad as it looks for diabetes?
4. Why does the forward-chaining check choose its validation members by fold?
5. Why is the IDRS here called partial, and what does each missing part cost?
6. What would it mean if logistic regression in 6c did not beat the prediabetic rule?
