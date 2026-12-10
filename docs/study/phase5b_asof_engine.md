# Study notes: step 5b, the as-of engine

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/features/asof.py` | The building blocks: the pairs (only member and index time, F1), rows visible at the as-of time inside a closed window (F3), lab samples at their version visible at T, home sessions from visible device readings, the aggregations with minimum points and span (F5), missing indicators (F4) |
| `src/akosmd_risk/features/catalogue.py` | Loads and checks `configs/features.yaml` (version, unique names, known fields and tasks); `build_features` computes every catalogue feature of a task for a cohort, with its catalogue version and hash; `completeness` gives each feature's share missing, minimum, median and maximum, without reading labels |
| `configs/features.yaml` | The catalogue, empty until steps 5c to 5f add the features |
| `src/akosmd_risk/labels/bp.py`, `hypertension.py` | `latest_synced`, the one tie rule shared by the cohort and the features: kiosk readings synced together give one index date, the latest reading (F11) |
| `tests/features/test_asof.py` | Each rule on hand-built rows |
| `scripts/plant_asof_bugs.py` | Plants 33 bugs in the engine, one at a time, and runs the feature tests on each; all 33 are caught |
| `tests/conftest.py` | The adapted synthetic export, now shared by the label and feature tests |

## Key ideas
- **Two times, two jobs.** `available_time` decides whether a row can be seen at T; `event_time` decides which window it falls in. A row released one second after T is invisible, however old it is.
- **One version per sample.** An amended lab result is two rows of one sample. At T the engine keeps the version released last before T, so a correction released later is not seen, and the sample is counted once.
- **Sessions are built after filtering.** Home sessions are built from the readings visible at T, so a sitting that straddles T cannot pull a later reading in.
- **Minimum span, not just points.** A slope from two results ten days apart is huge and meaningless; trends need both enough points and enough time between the first and last.
- **Missing is not zero.** A feature with no data is missing and gets a `_missing` flag. Features marked `never_missing` in the catalogue (counts, which are 0 when nothing happened; 0 or 1 flags; age) get no flag, and the engine refuses one of them if it comes back missing. Filling missing values waits for Phase 6, inside cross-validation.
- **The engine only sees identifiers.** `build_features` hands every calculator just (member, as-of time), and the members table without `left_at`; a label in the cohort table cannot reach a feature, and a test checks exactly that. With a gap, the index time is after the as-of time, so calculators never see it.
- **Planted bugs test the tests.** A test suite that passes says little until you have watched it fail. The planter breaks one rule at a time and checks that some test notices.

## Questions to test yourself
1. A lab result was collected 30 days before T and reported one second after T. Is it in a 730-day feature? Why?
2. Why is "last" chosen by collection time, not by release time? What goes wrong otherwise?
3. What would happen to a home session that starts 30 seconds before T if sessions were built before filtering?
4. Why does the engine refuse a catalogue feature that has no calculator?
5. What is the gap parameter for, and how does it change the as-of time?
6. Two kiosk readings were synced at the same moment. Which one is the hypertension index reading, and why must the cohort and the features use the same rule?
7. Why does a count need no `_missing` flag, while a last HbA1c does?
