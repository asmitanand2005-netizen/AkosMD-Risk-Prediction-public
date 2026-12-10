# Study notes: step 3g, the full adapter run (Phase 3 check)

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/adapters/akosmd_v0/run.py` | Runs the five file adapters in order, builds the five canonical tables, the row log and the reconciliation summary |
| `scripts/run_adapter.py` | Writes `data/canonical/` (parquet tables, `_row_log.csv`, `_summary.csv`); `--check-key` compares every line with the synthetic answer key afterwards |
| `tests/adapters/test_full_run.py` | The Phase 3 check on a test export: `validate()`, rows in = used + dropped, every line against the key, the adapter never reads the hidden truth |
| `docs/study/adapter_run_3g.txt` | The check on 20,000 members, printed by the script |

## Key ideas
- **The Phase 3 check has three parts.** The canonical tables pass `validate()` with zero problems; for every raw file, rows in = rows used + rows dropped, each drop with a named reason; and every raw line's fate agrees with the answer key written by the generator.
- **The answer key is for checking only.** The adapter reads raw files and `configs/adapter/` only. A test runs it on a folder with the hidden truth removed and gets identical output. The `--check-key` comparison runs after the adapter has finished.
- **Rows can disappear only with a reason.** The summary counts drops per file and reason, so anyone can see where every row went.
- **Real data later.** When AkosMD's real exports arrive, a new adapter folder is written for their format; the canonical tables, and everything built on them, stay the same. Real data has no answer key, so the reconciliation and `validate()` remain the checks.
- **What the reviews changed.** The independent reviews found two leaks of future information (a glucose unit decided from results released later in the month; a lab amendment visible together with its original), diagnosis patterns that would have coded "T2DM ruled out" or "Father - T2DM" as diabetes, and several shapes of real data that would have failed `validate()` without a reason. Each fix has a test, and each test was proved by planting the bug and seeing it fail.

## Questions to test yourself
1. What are the three parts of the Phase 3 check, and what would each catch?
2. How does the test prove the adapter never reads the hidden truth?
3. What replaces the answer key when the real data arrives?
4. Pick one drop reason from the summary and explain the rule behind it and where it comes from in the guide.
5. Which review finding would have caused the most damage if missed, and why?
