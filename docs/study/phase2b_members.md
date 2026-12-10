# Study notes: step 2b, the member population

## What was built
| File | What it does |
|---|---|
| `configs/synthetic.yaml` | All population settings in one place, with pseudonymous client codes (`CL01` to `CL06`) and their sector |
| `src/akosmd_risk/synth/config.py` | Loads the config and refuses bad values (shares above 1, weights not summing to 1, missing keys) before anything is generated |
| `src/akosmd_risk/synth/rng.py` | Gives every random draw its own named stream (layer plus purpose), all derived from the one seed |
| `src/akosmd_risk/synth/population.py` | Draws every member: sex, age, joining and leaving dates, height, BMI and its yearly change, family history, employer, city |
| `tests/synth/test_population.py` | Checks structure, reproducibility and every share or rate against the design |
| `tests/synth/test_pipeline.py` | The integration test: runs the generator so far and checks its output fits the Phase 1 `members` contract |

## Key ideas
- **Vectorised drawing.** Every member is drawn at once with numpy arrays instead of a Python loop, so 100,000 members take under a second.
- **Age is right-skewed.** `21 + Gamma(2.5, 4)` gives many people in their late 20s and a long tail into the 50s, like a real IT workforce. A normal distribution would be symmetric and would need clipping on both sides.
- **Leaving is an exponential waiting time.** With a constant 15% yearly rate, the time until someone leaves follows an exponential distribution with mean 1 / 0.15 = 6.7 years. Anyone whose leaving time falls after the window simply has no `left_at` (still enrolled).
- **Measuring the leaving rate correctly.** The test divides the number who left by the total *person-years* observed, not by the number of members. Members who joined late or left early contribute less time.
- **Named random streams.** Every draw (age, BMI, joining date...) has its own stream. So adding a member, adding a new attribute or changing another layer never re-rolls existing values. Tests prove it, and golden values pin the exact output so that, for example, a numpy upgrade cannot silently change every file.
- **Truncation, not clipping.** An age above 60 or a BMI outside 13 to 50 is redrawn. Clipping would pile all those values up exactly on the boundary, an artificial spike that real data never shows. Truncating a normal distribution shifts its mean slightly, which is why the BMI floor is 13 and not 15 (15 would push the mean from 24.0 to 24.13).
- **BMI before joining.** The body layer simulates everyone from age 20, so it needs BMI back then. Running each member's own yearly change backwards for up to 40 years gave impossible values, so before joining everyone gains the same 0.2 per year (an assumption).
- **Indian time window.** The window starts at midnight in India, which is 18:30 the previous day in UTC. Defining it in UTC would let exported Indian times fall outside it.
- **Statistical tests need tolerances.** A share of 35% drawn for 50,000 people will not be exactly 35%. The standard error is about 0.21 percentage points, so a tolerance of 1 point is almost five standard errors: wide enough not to fail by chance, narrow enough to catch real mistakes. Across the tests, tolerances are 4.4 to 6.4 standard errors.
- **Testing the tests.** Seven deliberate bugs were planted one at a time, including the one the independent review said would slip through (every layer getting the same stream). Each made a test fail.
- **What the independent review caught.** Impossible BMI at age 20; nothing checking birth date against age; a stream test that proved nothing; members changing when the member count changed; the UTC window; config holes. All were fixed before the PR.

## Questions to test yourself
1. Why is the age drawn from a Gamma distribution and not a normal one?
2. If the leaving rate is 15% a year, why is the average stay 6.7 years?
3. Why does the leaving-rate test divide by person-years and not by members?
4. Why do client codes like `CL01` replace names like "Infosys-like"?
5. What could go wrong if all layers shared one random stream?
6. How was the tolerance of 1 percentage point chosen for the 35% share test?
7. Why does redrawing values below 15 raise the average BMI, and why does a floor of 13 fix it?
8. Why must each member get a fixed block of candidate draws, rather than redrawing failures at the end of the stream?
9. What are golden values, and what accident do they protect against?
