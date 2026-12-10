# Study notes: step 2c, the body (hidden blood sugar and blood pressure)

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/synth/body.py` | Simulates every member's hidden glycaemia (HbA1c scale), fasting glucose and blood pressure month by month from age 18; finds diabetes and hypertension onset dates; keeps the months inside the window. Shared formulas `fpg_from_glycaemia` and `dbp_from_sbp` for the care layer |
| `src/akosmd_risk/synth/body_metrics.py` | A "simulated study" on the hidden bodies, measured the way the cited cohorts measured people, plus the hidden-truth figures for information |
| `src/akosmd_risk/synth/targets.py` | Every realism target, defined once, and the named accepted near-misses |
| `scripts/calibrate_body.py` | Tunes body parameters towards all targets at once |
| `scripts/check_body_calibration.py` | Re-checks the body on four seeds; output saved in `docs/study/calibration_check_2c.txt`, the only source for numbers in the docs |
| `scripts/estimate_sample_size.py` | Members needed for 500 events, using the targets |
| `tests/synth/test_body.py` | Structure, reproducibility, onset rules, shared formulas, simulated-study mechanics, effect directions, calibration tolerance |
| `tests/synth/test_pipeline.py` | Integration test: the body lines up with the population and covers every enrolled month |

## Key ideas
- **Trend plus wander.** Blood sugar = a slow personal trend + a slow wander (about 1.5 years) + a fast wander (about 4 months). Wanders are Ornstein-Uhlenbeck processes: they drift away and are pulled back.
- **The decline.** At a random moment a decline can start and push blood sugar up; risk factors raise the chance of it starting; it can also stop. This copies the Whitehall II picture: flat for years, then a sharp rise. It replaced a "steady speed-up" model that calibration proved could not work.
- **Onset is a rule, not a choice.** Diabetes starts the first month the 3-month average HbA1c reaches 6.5% OR fasting glucose reaches 126; hypertension at 140/90. Tests check the exact month for every member.
- **Stable random streams.** Each calendar month's random shocks have their own named stream, so adding members, or an older member, never changes anyone else.
- **Measure like the studies.** Every target came from cohorts that measured people with one test per visit at a central lab. The metrics run the same kind of simulated study on the hidden bodies, with research-based single-lab test variation (HbA1c 2%, fasting glucose 5.7%). Comparing a measured test with the hidden truth instead had made the model look far too predictable.
- **Single tests mislead.** In the simulated study only 42% to 48% of measured cases are diabetic again at the next visit, and about three quarters are triggered by fasting glucose alone. That is why Phase 4 labels, and diagnosis in step 2d, need confirmation.
- **Accepted near-misses.** Even after one round of rework, the model cannot hit every target at once when measured this way. You chose to accept small misses; they are named in `targets.py` with their side and size, and every other target must stay inside its range.
- **Hand-set risk factors.** Calibration made BMI weak and age useless, so both effects were set by hand to the design's assumptions and checked on the hidden truth (family history about x 2.2 to x 2.7, BMI x 1.9 to x 2.6, age x 1.8 to x 2.0).
- **A limitation to remember.** Against confirmed cases, the baseline HbA1c alone gives an AUROC of 0.92 to 0.94 in this synthetic population. A model may look slightly too good here for reasons that belong to the simulator; Phase 7 must check against these figures before calling it leakage.
- **Testing the tests.** Sixteen deliberate bugs were planted in the body, including one (removing the cap) that first slipped through until a test forced the cap to matter. All sixteen are caught.
- **What the reviews caught.** Two independent reviews found: unstable random streams, a joining yardstick different from the onset rule, teenage diabetes, measured-vs-truth comparisons, noise acting as a hidden tuning knob, hand-typed numbers that did not match code, a near-zero age effect and tolerances loose enough to hide drift. All were fixed or are documented as accepted.

## Results
See `docs/study/calibration_check_2c.txt` (four seeds, 40,000 members each) and design section 10.

## Questions to test yourself
1. What is an Ornstein-Uhlenbeck process, and why are there two of them here?
2. Why does the decline model let people with normal HbA1c develop diabetes, when the steady speed-up model did not?
3. Why is the onset date never chosen in advance, and why does that matter for leakage?
4. What are common random numbers, and why do they make calibration fairer?
5. Why must realism metrics compare measured tests with measured outcomes, the way studies do?
6. Why were OGTT-based incidence targets wrong for our HbA1c-defined groups?
7. Why does a realistic diabetes rate mean we need about 194,000 members for 500 events, and what does that imply for AkosMD's real data?
8. Why does the simulated study use single-lab test variation while the care layer will use lab-to-lab variation?
9. Why are only 42% to 48% of single measured cases confirmed at the next visit, and what does that mean for Phase 4 labels?
10. Why were the BMI and age effects set by hand instead of left to calibration?
11. How do the named near-misses differ from a general tolerance, and why does that matter?
12. Why might a model trained on this synthetic data look slightly too good, and how should Phase 7 tell that apart from leakage?
