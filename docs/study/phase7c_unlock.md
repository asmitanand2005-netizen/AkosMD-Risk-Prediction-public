# Study notes: step 7c, the single look at the test set

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/evaluation/unlock.py` | The only Phase 7 code that opens the test set: every check before the unlock (`preconditions`, `git_problems`, `data_problems`), the unlock record, the test rows (only once the record exists), scoring with the frozen models, the pass criteria (`judge`) and the subgroups |
| `scripts/evaluate_test.py` | The single run: checks, reload, record, score in memory, then write the report, the test predictions (for 7d) and the final record; a failure after the unlock is written into the record |
| `splits.lock_problem` | One lock check shared by the loader and the pre-unlock checks |
| `tests/evaluation/test_unlock.py`, guard tests in `tests/splits` | Hand-built files and rows only; no test touches the real test set |
| `scripts/plant_eval_bugs.py` | 61 planted bugs (21 for this step), all caught |
| Outputs | `docs/study/test_report_7c.md`, `configs/unlock_7c.yaml` (the record: commit, hashes, results) |

## Key ideas
- **Why only once.** Every look at the test set is a chance to adjust something until it looks good. Opening it once, after a signed plan, is what lets the result be trusted (guide 16.3). The code enforces it: the record is written before any test row is read, a second run is refused, and only one script may call the functions that read test rows.
- **Check everything before the unlock.** The review found that a typo in a path or a stale lock would only have been noticed after the unlock, spending the one look with nothing to show. Every check that could stop the run now happens first, reading identifiers and file schemas but no label or feature value.
- **Rehearse before the real thing.** The whole run was rehearsed on development rows standing in for the test rows, with opening the test set blocked, so the real run took the path already exercised.
- **Nothing fitted on test rows.** The models are loaded, not refitted, and must reproduce their saved development predictions; the recalibration and every threshold come from the frozen record.
- **The result.** Both main models pass every criterion of the plan. Diabetes: AUROC 0.935 (0.915 to 0.950), above its development reference, and still flagged as too good (above the guide's 0.92) for step 7d. Hypertension: 0.696 (0.683 to 0.709). Calibration holds for both after the frozen recalibration.
- **Subgroups, and what failed.** Every judged hypertension subgroup passes on its own, but two dimensions fail the sensitivity-gap rule: members with home BP data are caught far more often than those without (0.45 against 0.21), and get more of the alerts than their share of events (guide 18.4), and the age bands differ by 0.18. The guide says to investigate before fixing (18.3): is it data (members without home readings give the model less to see), labels, or the model? Nothing is changed after the unlock; step 7d investigates and the model card reports it.
- **Diabetes subgroups are described, not judged**, as the plan says (the user's reading of 23 Oct 2026). With 121 test events, most groups have intervals too wide to judge anyway.
- **The secondary model.** LightGBM was scored beside logistic regression as declared; it cannot replace it. On diabetes it is no better (the paired difference is within noise). On hypertension it is better by about 0.006 AUROC with an interval above 0, the same small, real edge it had on development (0.008), which the signed margin of 0.01 judged too small to justify the more complex model.

## Questions to test yourself
1. Why is the unlock recorded before any test row is read, rather than after the report is written?
2. What checks run before the unlock, and why can none of them read a label?
3. The diabetes test AUROC is higher than the development reference. Why is that not a problem for the pass criterion, and why is it still a too-good flag?
4. Every hypertension subgroup passes, yet two dimensions fail. What does the sensitivity gap measure that the per-group criteria do not?
5. Members with home BP data get more alerts than their share of events. Why might that be, and why must it be investigated before anything is changed?
6. If you now changed the hypertension model to close the gap, what would you have to report about the test set?
7. LightGBM beats logistic regression on the hypertension test set. Why does that not overturn the decision made in step 6d?
