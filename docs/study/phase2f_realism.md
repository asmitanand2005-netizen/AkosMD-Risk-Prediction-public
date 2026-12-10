# Study notes: step 2f, the realism report (Phase 2 check)

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/synth/realism.py` | Measures a generated population against every target and writes the report as Markdown |
| `scripts/realism_report.py` | Pools four fresh 40,000-member body-only runs for the body targets, runs the full pipeline at 20,000 members on two seeds for everything else, and writes `docs/study/realism_report_2f.md` |
| `src/akosmd_risk/synth/targets.py` | Now also holds the population targets and the 500-events rule, so each target is defined once |
| `tests/synth/test_realism.py` | Every target appears in the report with the value the metric functions computed; verdict rules; population targets at 20,000 members |

## Key ideas
- **The phase check is a generated document.** CLAUDE.md asks for a report showing prevalence, incidence and value spreads in believable ranges. Every number in it is printed by code from the generated data; a test checks that the printed numbers equal the metric functions' results, so nothing can be typed by hand.
- **Allowing for sampling error (revised 14 Oct 2026).** A rate from a few hundred events wobbles from run to run. The first version judged single runs and failed by chance; the revised check pools four fresh seeds and calls a rate outside only if its whole 95% interval lies beyond the accepted limit. The rule was written down and committed before rerunning, so it could not be bent to fit the result.
- **Three verdicts.** "ok" is inside the range. "Accepted near-miss" is outside, but only for targets you accepted by name, on the named side, by at most the named amount. "Outside" is a failure. Body targets are pooled over four fresh seeds; for everything else two seeds are run and the worse verdict is shown.
- **Measured like the studies.** Body targets are measured study-style (one lab, one visit), and BP control survey-style, because that is how the Indian sources measured them. Comparing against hidden truth would be comparing different things.
- **Events for modelling are a separate question.** The report counts true new diabetes onsets and true episodes of uncontrolled BP. At 20,000 members diabetes falls short of 500 events; those are true onsets, not label events; the member count is decided after step 4a from real label counts.
- **Value spreads and plausibility.** Percentiles of measured HbA1c, glucose, BP and BMI let you judge whether the data looks like an Indian working population. Every clean value must also lie inside the guide's physiological limits.

## Questions to test yourself
1. Why must every number in the report come from code, and how does the test check it?
2. What is the difference between "accepted near-miss" and "outside", and who decides which targets may be near-misses?
3. Why pool fresh seeds for the body targets instead of judging one run?
4. Why are the body targets measured "study-style" rather than from the true values?
5. Why is a shortfall in events per task not counted as a failure of the Phase 2 check?
6. What would you look at in the value-spread table to judge whether the data is believable?
7. Why must a check's rule be written down before the data it judges are generated?
8. Why did judging at 40,000 members on the old seeds not prove anything?
