# Study notes: step 5e, the medication features

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/features/meds.py` | The 11 medication features of design sections 4 and 5, all read from pharmacy dispensings |
| `configs/features.yaml` | Their 11 catalogue entries; each drug group is a list of drug classes in `concept`, never an ATC prefix |
| `src/akosmd_risk/synth/care.py` | F12's generator change: a short steroid course after some acute allergic rhinitis and back pain consults (`acute_steroid_order`, 0.2, an assumption, in `configs/synthetic.yaml`) |
| `tests/features/test_meds_features.py` | Hand-built members per feature, the banned-drug test (guide 8.6) and the class-not-prefix test |
| `tests/synth/test_care.py` | The steroid orders follow the right consults, and they re-roll nothing else |
| `scripts/plant_asof_bugs.py` | 20 more planted bugs, in the medication features (122 in all) |

## The features
| Feature | Tasks | In one line |
|---|---|---|
| `rx_statin` | both | Any statin dispensed in 365 days |
| `rx_bp_treated` | diabetes | Any dispensing on D7's BP list (C02, C03, C07, C08, C09) in 180 days |
| `rx_glucose_raising_n` | diabetes | Dispensings of the F12 classes (thiazide, thiazide-like, beta-blocker, systemic glucocorticoid, antipsychotic, calcineurin inhibitor) in 365 days |
| `rx_classes_n` | diabetes | Distinct drug classes dispensed in 365 days, after removing A10 drugs and strips |
| `rx_bp_classes_180` | hypertension | Distinct classes among the BP dispensings in 180 days |
| `rx_bp_days_since_last` | hypertension | Days since the last BP dispensing, over all visible history |
| `rx_bp_blocks_dispensed_180` | hypertension | How many of the six 30-day blocks before T hold a BP dispensing |
| `rx_bp_new_start_180` | hypertension | 1 when no BP dispensing was delivered 181 to 360 days before T |
| `rx_bp_class_added_180` | hypertension | 1 when a BP class in the last 180 days was not dispensed in the 180 days before; missing when nothing was |
| `rx_nsaid_n` | hypertension | NSAID dispensings in 365 days |
| `rx_glucose_lowering` | hypertension | Any glucose-lowering (A10) dispensing in 365 days |

## Key ideas
- **Dispensings, not prescriptions.** Only pharmacy order lines count. A teleconsult prescription says what a doctor advised, not what the member received, and it is timed at the consult.
- **A line counts once.** A combination brand (Telma-AM) is one order line with one row per molecule. Counts of dispensings count distinct lines, so Telma-AM is one dispensing, but it adds two classes to a class count.
- **Classes, never prefixes.** Drugs are picked by the class `drugs.classify` looks up from the ATC code. A prefix would undo the class fixes: N05A also matches lithium, a mood stabiliser, and M01A also matches glucosamine, which is not an NSAID. The one exception is D7's signed-off list of BP prefixes, read from `configs/labels.yaml` exactly as the labels read it, so a feature and a label cannot disagree on who is treated.
- **The diabetes ban (guide 8.6).** A10 drugs and strips sit on the causal path of a diabetes diagnosis: a member is on metformin because someone already suspected diabetes. For every diabetes feature they are removed before anything is computed, in one place (`_rx`). A test checks that every diabetes feature is identical with or without them, and another checks the removal itself, because a strip has no drug class and no feature today could count one, so only the direct test would catch a broken removal.
- **New start and class added need two periods.** Both split the 360 days before T at 180 days. A delivery exactly 180 days before T is recent, exactly 360 is earlier, 361 is in neither. "Class added" is missing when there was no earlier BP dispensing: with nothing before, every class is new, and that is "new start", not "intensified".
- **A new molecule is not a new class.** Losartan after telmisartan is a switch within the ARB class (0); ramipril after telmisartan adds an ACE inhibitor (1).
- **Steroids in the generator (F12).** Before this step, no synthetic member was ever dispensed a steroid, so the steroid part of `rx_glucose_raising_n` was never exercised. Now some acute allergic rhinitis and back pain consults are followed by a Wysolone, Omnacortil or Dexona order. As decided in Phase 2 (section 8), steroids have no effect on the body, so the feature should carry no signal on synthetic data.
- **Adding data without re-rolling anything.** The steroid orders draw from new row hashes keyed on (member, the consult's number among that member's allergic rhinitis and back pain consults), not from the member's care stream, and they are appended after every other order. So every existing row keeps its values and its row number within the member, which the export's mess draws depend on. A test runs the generator at rate 0 and 0.2 and checks that every other table, and every other order, is identical. At seed 42 (20,000 members) the cohorts and flow tables are byte-identical to `main`, the adapter reports 0 validate() problems and 0 answer-key disagreements, and only the prescriptions table grows.

## Questions to test yourself
1. Why are teleconsult prescriptions left out of every medication feature?
2. Telma-AM 40 is one order line with telmisartan and amlodipine. What does it add to `rx_bp_classes_180`, and what to a count of dispensings?
3. Why would selecting antipsychotics by the prefix N05A be a bug? What does the class lookup do differently?
4. Why are A10 drugs and strips banned from diabetes features but allowed (`rx_glucose_lowering`) for hypertension?
5. A strip has no drug class, so no current feature could count one. Why is the removal still tested directly?
6. Why is `rx_bp_class_added_180` missing, not 0, when there was no earlier BP dispensing?
7. Deliveries 29 and 30 days before T: how many 30-day blocks? And one exactly 180 days before T?
8. Why do the steroid orders use row hashes and a separate order-ID prefix instead of the member's random stream and ID counter? What would have changed otherwise?
9. Steroids have no effect on synthetic glucose. What should a model learn from `rx_glucose_raising_n` on synthetic data, and what would it mean if it seemed to help?
