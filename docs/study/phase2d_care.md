# Study notes: step 2d, the care layer

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/synth/care.py` | Month by month for each member: check-ups and lab tests, kiosk and home BP, teleconsults, diagnosis with confirmation, treatment, medicine taken on and off, pharmacy orders, leaving |
| `src/akosmd_risk/synth/care_metrics.py` | Care targets, measured like the surveys they come from |
| `scripts/check_care.py` | Runs the care checks on several seeds; output saved in `docs/study/care_check_2d.txt` |
| `tests/synth/test_care.py` | Timing rules, confirmation, medicines, lapses, targets |
| `tests/synth/test_pipeline.py` | Integration test: everything the care layer produces converts to the five Phase 1 canonical tables and passes `validate()` |

## Key ideas
- **Body vs care.** The body holds untreated values; care subtracts the medicine actually working that month. Tests see treated values through the same shared formulas the body uses.
- **Scheduled events.** A check-up result can schedule a follow-up teleconsult, which schedules a repeat test, which may schedule a diagnosis. A priority queue (heap) keeps them in time order.
- **Confirmation before diagnosis.** One abnormal test is not enough, for diabetes or for hypertension. Without it, step 2c's numbers showed most single positives would be false, and the first version of this step diagnosed 20% of members with hypertension.
- **Medicine taken on and off.** Each treated member switches between taking and lapsed each month. Lapses stop refills and lower home-monitoring engagement, so the data contains the signal the hypertension model should learn, and the bias Phase 4 must watch.
- **Measured like a survey.** "Controlled among treated" is judged from one simulated survey visit, as NFHS and IHCI measured it, not from the hidden truth.
- **Per-member random streams.** One member's care never changes another's, which also makes the work easy to split across processor cores later.
- **The integration test earns its keep.** Converting care output to canonical tables found duplicate timestamps, diastolic above systolic, and a diastolic of 29 mmHg. None of them were caught by the care tests alone.
- **Testing the tests.** Seventeen deliberate bugs were planted. Those that slipped through (ordering during a lapse, the adherence chain at low adherence, a second drug without a consult, full event rates in the leaving month) each got a stronger test; now every one is caught, except one guard that became redundant after the leaving-month fix.
- **An independent review changed a decision.** A first draft widened the BP control target to fit the simulator. The reviewer called that tuning the target instead of the model, so the original target stays and the miss is recorded honestly as a named near-miss.
- **Fields to drop before export.** The care tables hold truth-level fields (why an event happened, adherence, lapses) that a model must never see; design section 7a lists them for step 2e.

## Questions to test yourself
1. Why does the care layer subtract treatment from the body's values rather than changing the body?
2. How does the event queue make a follow-up, a repeat test and a diagnosis happen in the right order?
3. Why must diagnosis need confirmation, and what happened to hypertension diagnoses without it?
4. Why do lapses lower home-monitoring engagement, and how could that mislead a model in Phase 4?
5. Why is BP control measured with a simulated survey visit instead of the true monthly BP?
6. Why was widening the control target withdrawn, and what is a named near-miss?
7. What did converting care output to canonical tables catch that the care tests did not?
8. Why does a separate random stream per member make parallel processing safe?
9. Why does "treated" mean prescribed rather than taking that month, when comparing with NFHS?
10. How do the probabilities of starting and ending a lapse set the long-run share of months taking?
