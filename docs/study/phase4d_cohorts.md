# Study notes: step 4d, the final cohorts

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/labels/cohort.py` | The one-per-period lottery, the flow table (every step in the design's order), event counts with a 95% interval and the members needed for 500 events, the three follow-up options of D20, the description of dropped versus kept index dates, the cut-off comparison and the metformin report |
| `scripts/make_cohorts.py` | Builds both final cohorts (`data/cohorts/`, not committed) and writes the report `docs/study/cohorts_4d.md`, every number from code |
| `configs/labels.yaml` | Gains `cohort_hash_key`, the fixed key of the lottery |
| `tests/labels/test_cohort.py` | Periods, the lottery, the flow table, event counts, follow-up options, the reports, and the integration test on an adapted export |

## Key ideas
- **One index date per member per period.** A member with more check-ups or kiosk visits would otherwise count many times, and the model would learn mostly about frequent visitors (guide 3.3 step 6). Diabetes keeps one per Indian calendar year, hypertension one per half-year.
- **A lottery fixed in advance.** The chosen index date has the smallest hash of (member, index time, a key in config). The draw is reproducible (CLAUDE.md rule 4) and one member's choice never changes when other members' data change, which the leakage tests rely on.
- **The flow table is the cohort's audit trail.** Every step, in the order the design applies it, says how many index dates it removed and how many index dates and members are left; an index date is counted under the first reason that applies. A reason no step knows makes the table fail.
- **Events decide the member count.** Label events are counted in the final cohort, with a 95% interval from the spread between members (members are independent; one member's events are not). Diabetes needs far more members than hypertension for 500 development events, which is the member-count decision recorded in DECISIONS.md (14 Oct 2026).
- **Censoring is measured, not assumed.** The report shows the label rate under the three follow-up options of D20 and how dropped index dates differ from kept ones (guide 3.6), and what a uniform "window plus 90 days" rule would have dropped instead of the cut-off rule.
- **What a cohort file may give the model.** Phase 5 takes only member_id, index_time and label; the other columns (onset, completion, route, flags) describe the outcome and are for Phase 7 analysis, never features (step 4e tests it).
- **Checked against an independent implementation.** On 20,000 members (seed 42) the lottery chooses exactly the index dates the step 4a prototype chose, for both tasks.

## Questions to test yourself
1. Why one index date per member per period, and why a lottery rather than the first or the last?
2. Why must one member's draw not depend on other members' data?
3. Read the diabetes flow table: which step removes the most index dates, and why?
4. How is the 95% interval of the event count computed, and why from the spread between members?
5. Why does option b of D20 raise the label rate of the latest period most, and why does it change which index dates the lottery picks?
6. What does the metformin report show, and why does the guide ask for it?
