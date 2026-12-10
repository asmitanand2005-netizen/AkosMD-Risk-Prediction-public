# Study notes: step 8c, the model cards

## What was built
| File | What it does |
|---|---|
| `docs/model_card_diabetes.md`, `docs/model_card_hypertension.md` | One card per task in the sections of guide Appendix B (name and version, intended use, out-of-scope uses, target, data, features, model, performance, subgroups, robustness, limitations, ethics, monitoring, regulatory status, change history), plus the explanations and a list of the files each card was built from |
| `docs/figures/model_card_*.png` | The summary plot (mean absolute contribution by feature) and four dependence plots per task; each has a table of the same numbers in the card |
| `src/akosmd_risk/cards/sources.py` | Checks the sources by fingerprint before a card is written; reads the reports' markdown tables exactly |
| `src/akosmd_risk/cards/render.py` | Assembles a card: `load_inputs` reads the records and configs, `render_card` writes the markdown. It types no number itself |
| `src/akosmd_risk/cards/plots.py` | The plots, and the binned table beside each dependence plot (quantile bins; one bin per value for flags and small counts; missing rows in their own bin) |
| `configs/model_cards.yaml` | The fixed words a person writes and reviews: intended use, out-of-scope uses, the label rules in words, the user's signed readings, the mismatch causes, ethics, monitoring, regulatory status, change history. No results |
| `src/akosmd_risk/explain/dates.py` | Each main value's measurement date in the reason texts ("latest HbA1c 5.7% on 4 Feb 2024"), moved here from step 8b by the user's decision of 3 Nov |
| `scripts/make_model_cards.py` | Writes both cards and the plots; refuses if a source fails its check |
| `scripts/plant_card_bugs.py` | 33 planted bugs in the dates, sources, plots and cards, all caught |
| `configs/frozen_lock_7b.txt` | The lock file as it was at the freeze, kept so the freeze stays checkable after matplotlib was added |

## Key ideas
- **A model card is the document a regulator or client asks for first** (guide 17.7). It says what the model is for, what it must never be used for, how it was tested and where it is weak. Ours says plainly that version 1 is a research prototype on synthetic data.
- **Copy, do not recompute, the test results.** The test set was opened once (step 7c) and its predictions stayed on the cloud machine. So the card copies the tables from the step 7c and 7d reports, cell for cell. To make the copy trustworthy, the 7c report's fingerprint must equal the one recorded when the test set was opened, and the frozen record must be the one the validation plan was signed with.
- **A card that silently goes stale is worse than none.** Each card lists the fingerprint of every file it was built from, and a test rebuilds every section but Explanations from today's sources and compares it byte for byte with the committed card, so a changed source or a hand edit fails. Rerun `scripts/make_model_cards.py` and the test passes again.
- **Words and numbers live apart.** The template holds only words: the label rules' numbers are placeholders such as `{pair_max_gap_days}`, filled from `configs/labels.yaml`, and a test fails if any other number is typed there. The horizon in the title comes from the label settings, the threshold from the frozen record, the results from the reports.
- **Limitations are written by code too.** A failed pass criterion, a failed judged stress test, a failed sensitivity gap and every "counts only" subgroup appear in Limitations automatically, beside the user's signed readings of them.
- **A date must belong to the value beside it.** The measurement date is taken from the very row the feature read (same visible rows, same window, same "latest" rule), and the code checks the row's value equals the feature's value. eGFR and BMI are computed from the row, so there a value must have a date. A planted bug that dated BMI by its height (an earlier visit) is caught.
- **Why "on 4 Feb 2024" and not "(4 Feb 2024)".** The group's details are already in brackets; nested brackets read badly.
- **Adding a package after a freeze.** Matplotlib was pinned for the plots, which changed the lock file the freeze recorded. Nothing the models compute uses it, so the frozen lock file is kept as `configs/frozen_lock_7b.txt`; a check confirms it is the recorded one and that none of its pins changed. While doing this we found the lock had been missing `cloudpickle`, which joblib needs; it is pinned now.
- **What the dependence plots showed.** Read alone, the frozen diabetes model's HbA1c and fasting glucose curves fall before they rise: lower values at the bottom of the range get a higher contribution. Over the 5th to 95th percentiles the curve slopes the wrong way over more than the check's flag share (the card prints both shares). The Phase 8 check never flagged it, because both features are judged only as members of the Blood sugar family, by the direction of the family's rank correlation (which passes), and no curve is read for a family member. On development rows the event rate rises with every tenth of HbA1c and of fasting glucose, and below an HbA1c of about 5.3% there are almost no events, so nothing anchors the spline there and the risks are tiny either way: a fitting artefact of the frozen model, not a pattern in the data. Phase 8 changes no model; the user accepted it on 3 Nov 2026 as a fitting artefact for version 1, and the card says so in its limitations.

## Questions to test yourself
1. Why does the card copy the test results from the step 7c report instead of recomputing them, and what makes that copy trustworthy?
2. What would go wrong if a card did not list the fingerprints of its sources?
3. Name three sections of guide Appendix B and say what our card writes in each, and where each number comes from.
4. Why must a measurement date come from the row the feature read, and how does the code check it?
5. Why are the label rules' numbers in the template checked against the signed label design, while the results are not allowed in the template at all?
6. What is a dependence plot, and why does an additive model's dependence plot show a single curve?
7. Why is a quantile binning better than equal-width bins for the table beside a dependence plot?
8. The HbA1c curve falls before it rises. Is that a clinical finding or a fitting artefact, how would you tell, and why did the Phase 8 check not flag it?
9. Adding matplotlib changed the lock file the freeze recorded. Why is that acceptable here, and how is the freeze kept checkable?
10. What does the card say the model must never be used for, and why is each of those out of scope?
