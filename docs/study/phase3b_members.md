# Study notes: step 3b, members

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/adapters/base.py` | Reading raw files as text, converting local times to UTC, and the row log (one disposition per raw row) |
| `src/akosmd_risk/adapters/akosmd_v0/members.py` | `members.csv` to the canonical members table |
| `src/akosmd_risk/adapters/akosmd_v0/reference.py` | Loads the adapter's settings and reference tables from `configs/adapter/` |
| `configs/adapter/akosmd_v0.yaml`, `city_names.csv` | Settings (test-account pattern and others) and city spellings |
| `tests/adapters/` | One test per rule on hand-made rows, plus a check against the step 2e answer key and hidden truth |

## Key ideas
- **Raw files are read as text.** Nothing is guessed by pandas: every field stays a string until a rule converts it, so a strange value cannot slip through as a wrong number or date.
- **The row log.** Every raw row ends up used or dropped with a reason. The first rule that drops a row names the reason. The log is the adapter's own account; the answer key is only used by the tests to check it.
- **Dates only.** `joined` becomes the start of that Indian day, which is never after the real joining time. `exit_date` becomes the end of that Indian day, never before the real leaving time. Both are checked against the hidden truth.
- **Blank is unknown, not no.** A blank family history becomes null. Treating it as "no" would make members who were never asked look lower risk.
- **Reference tables, not code.** City spellings live in a CSV you can read and extend. An unknown spelling is kept as written and reported, rather than dropped.
- **Separate settings for each source format.** The test-account pattern lives in the adapter's settings, so the real data's adapter can use its own.

## Questions to test yourself
1. Why are raw files read with every field as text?
2. Why is `exit_date` read as the end of the day but `joined` as the start?
3. Why must a blank family history stay unknown?
4. What does the row log contain, and why may the adapter never read the answer key?
5. What happens to a city spelling the reference table does not know, and why not drop it?
