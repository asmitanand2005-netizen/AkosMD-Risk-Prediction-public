# Study notes: step 6a, the member-and-time split (the Phase 6 check)

## What was built
| File | What it does |
|---|---|
| `configs/splits.yaml` | The settings you accepted (G1 to G4): 40% of members drawn to the test side, the test periods, no held-out client for synthetic data, the population chunks, and the locks |
| `src/akosmd_risk/splits.py` | The member draw, the assignment of each index date to a set, the check, the hash, and the loader that keeps the test set locked |
| `scripts/make_population.py` | Builds the 212,500-member population as five chunks of 42,500 (seeds 42 to 46), each through the generator, the adapter, the cohorts and the features, then joins them |
| `scripts/make_splits.py` | Writes `data/splits/<task>_split.parquet` and `docs/study/splits_6a.md`; with `--lock`, records the test rows' hash in `configs/splits.yaml` |
| `tests/splits/test_splits.py` | Hand-built members for every rule, the check on broken splits, the hash, the loader, and the split of the adapted export |
| `scripts/plant_split_bugs.py` | 15 planted bugs, all caught |

## How the split works
1. **Every member is drawn once.** A hash of the member ID alone puts about 40% of members on the test side. The draw never looks at records, outcomes or other members, so it cannot select by outcome (the problem found in the design's first draft).
2. **Then time.** Development keeps the development-side members' index dates before the test period. The test set keeps the test-side members' index dates in the test period (the last 12 labelled months).
3. **Everything else is unused.** A development member's later rows and a test member's earlier rows are not used anywhere, because they are close copies of the rows that member has in the other set.
4. **The check** (the Phase 6 check): no index date twice, no member in two sets, every development index date before every test one, no test index date before the test period. `make_splits.py` refuses to write a split that fails it.
5. **The lock.** The hash of the test rows' identifiers (set, member and index time, sorted, so row order does not matter; labels and features are not in it) is recorded with the date, and `make_splits.py` refuses to write a split whose test rows differ from a recorded lock. The loader returns development rows only; Phase 7 unlocks once, and the hash must match. A test fails if any file in `src/` or `scripts/` other than `splits.py` passes `unlock=True`.

## Why chunks
One 170,000-member run was killed for running out of memory (about 14 GB, in the export step). Each member is simulated, adapted, labelled and described independently, so chunks with their own seeds give the same kind of population; member IDs are hashes of (seed, member number), and the join checks that no two chunks share one. Each chunk's adapter run is checked against its own answer key. A fifth chunk (seed 46) was added after the first four gave 90 diabetes test events, short of the 100 the design aimed for. Chunk 42 uses the seed of the 20,000-member export of Phases 2 to 5, so its first members are largely the same people (about 8,000 of them land on the test side). No model was fitted on them; those phases tuned the generator, adapter, labels and features against population-level figures, so the test set is not biased by it.

## What the report shows
`docs/study/splits_6a.md`: index dates, events, members and label rate per set; the development label rate beside the rate of every index date before the test period (close rates show the draw did not select by outcome); the label rate by period and set; and the missing share of `lab_days_between_glucose_tests` by period and set (it falls year by year, a clock, as Phase 5 warned).

## Questions to test yourself
1. Why is the member draw a hash of the member ID and not a random number drawn at run time?
2. A member has index dates in 2023 and 2025 and is drawn to development. Which of them are used, and where?
3. Why does the check compare the latest development index date with the earliest test one, and not just the member sets?
4. What does the hash protect against, and why is it computed on sorted rows?
5. Why does the development label rate need to match the rate of every index date before the test period?
6. Why can the population be generated in chunks with their own seeds, and what does the join check?
