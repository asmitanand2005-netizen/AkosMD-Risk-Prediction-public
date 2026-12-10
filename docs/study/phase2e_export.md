# Study notes: step 2e, the raw export

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/synth/export.py` | Turns the clean care tables into six AkosMD-shaped raw files with deliberate mess, an answer key, and the hidden truth files |
| `src/akosmd_risk/synth/hashrand.py` | Random numbers tied to each row (a hash of seed, purpose, member and row), so a row's mess never depends on other rows |
| `scripts/make_synthetic.py` | Runs the whole generator and writes `data/raw/` (raw files) and `data/raw/_truth/` (hidden truth and answer key) |
| `tests/synth/test_export.py` | The answer key, lossless clean rows, each kind of mess, the truth file, reproducibility |
| `tests/synth/test_pipeline.py` | Integration: every care row reaches a raw file, and the rows to keep can fill the Phase 1 canonical tables |

The old draft generator (`synth/generator.py`) is deleted; its formats and lists of test names live on in `export.py`.

## Key ideas
- **Mess with an answer key.** Every raw row is listed in `_truth/export_key.csv`: the clean row it came from, the mess applied, and what the adapter should do (keep, fix, drop with a reason, or superseded). Phase 3 can then prove "rows in = rows out + rows dropped, each with a reason" exactly, one test per kind of mess.
- **Different systems, different formats.** Labs use `dd-mm-yyyy`, kiosks ISO 8601 with `+05:30`, home cuffs epoch milliseconds in UTC, the pharmacy `yyyy/mm/dd`. All are Indian time except the epoch times. The adapter must convert each one to UTC.
- **Dangerous mess, not just untidy mess.** Some mess silently changes meaning if missed: glucose in mmol/L labelled mg/dL, HbA1c in mmol/mol, swapped systolic and diastolic, device clocks reset to the year 2000, a wrong lab value corrected days later. These are the ones that create wrong labels or features.
- **Amended reports and the two-timestamp rule.** A prediction made between the wrong value and its correction must see the wrong value, because that is all anyone knew then. The key marks the first value "superseded", not "drop".
- **Row-keyed random numbers.** The care layer gives each member a random stream; the export instead hashes (seed, purpose, member, row) for each random number. It is fast on millions of rows and keeps the same guarantee: adding members never changes existing rows (tested).
- **Opaque IDs.** No raw ID contains the generator's member number, and nothing in the raw files names why an event happened. Those would be leaks a model could learn from.
- **The truth file.** `monthly.parquet` holds every member's true values after treatment for every month enrolled. It is built with the same shared formula the care layer uses, and a test checks that they agree. Phase 4 uses it to measure how well labels find true onsets.
- **Dates only for joining and leaving.** `exit_date` is the last working day, so the adapter must read it as the end of that day, or events on that day would look like events after leaving (tested).
- **Two reviewers, not one.** An independent agent reviewed this step, and a second agent checked each suggestion against the code and judged it better, worse or no different. Two of the findings mattered most: amended reports could not be stored under the Phase 1 key (so `available_time` joined the `lab_results` key), and the planned "24 hours from upload" rule would have thrown away about 245,000 genuine late uploads (so it now drops only readings timed after their upload or before joining).

## Questions to test yourself
1. Why does every raw row need an entry in the answer key, and how will Phase 3 use it?
2. Which kinds of mess could silently produce a wrong label if the adapter missed them? Why?
3. Why is the first value of an amended report "superseded" rather than "dropped"? Which rule from CLAUDE.md does this protect?
4. How do row-keyed random numbers keep existing rows unchanged when members are added?
5. Why must IDs be opaque? Give an example of how a model could cheat with a non-opaque ID.
6. Why must `exit_date` be read as the end of the day?
7. How is `monthly.parquet` kept consistent with the care layer, and what will Phase 4 use it for?
8. Why do the raw files use different time formats, and what must the adapter do with each?
9. Why did `available_time` have to join the `lab_results` key, and why does that still catch duplicates?
10. Why is a reading uploaded two days late kept, but a reading timed after its upload dropped?
