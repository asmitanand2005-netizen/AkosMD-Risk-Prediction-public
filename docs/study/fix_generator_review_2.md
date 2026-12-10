# Fix: generator changes after outside review 2 (21 Oct 2026)

Files: `src/akosmd_risk/synth/care.py` (`bp_add_options`, `_truth_dx`, the PCOS treatment time), `src/akosmd_risk/synth/config.py` (`_check_measurement_care`), `src/akosmd_risk/synth/rng.py` (docstring), `src/akosmd_risk/synth/realism.py` (the BMI limitation), `tests/synth/test_golden.py` (new), `tests/synth/test_care.py`, `tests/synth/test_export.py`, `tests/synth/test_population.py`, `tests/synth/test_realism.py`. Decisions: `DECISIONS.md`, 21 Oct 2026. Design: `docs/design/phase2_disease_model.md` sections 2 and 7a; `docs/design/phase4_labels.md` 7.4.

## What changed and why

1. **The second BP drug makes clinical sense.** Before, the add-on brand was one draw from six brands whatever the member already took, so a member on Telma 40 (telmisartan) could be given Telma-AM 40 (telmisartan plus amlodipine): the same molecule twice. Or an ARB with Cardace (ramipril, an ACE inhibitor), a pairing guidelines advise against. Now the draw is from the add-on brands that repeat no molecule and pair no ARB with an ACE inhibitor (`bp_add_options`, which reads molecules and classes from `configs/drug_dictionary.csv`). It is still one draw, so the member's later care draws stay in step. A follow-up PR (21 Oct, your decision) also blocks a second ARB: losartan then Telma-AM 40 gave two ARBs. The rule is now "no second RAAS blocker" (`RAAS_BLOCKERS`).
2. **Noise settings are checked.** A correlation outside [-1, 1] made `sqrt(1 - r * r)` fail with NaN readings; a negative SD silently flipped the noise. Now `check_config` refuses them. The white-coat and home offsets are shifts in either direction, so a negative value is allowed.
3. **The docs said something false.** "Adding a new attribute cannot re-roll existing ones" is true of the body and the export, but the care layer takes every draw for one member from one stream in time order. One added draw shifts all of that member's later draws. The docs now say so, and the golden checksums catch it.
4. **Golden checksums.** SHA-256 digests of everything the body, care and export make for 300 members (seed 42). They are compared only when numpy, pandas, PyYAML and tzdata are the locked versions, because an upgrade may legitimately change random numbers or formatting; otherwise the test is skipped and says which version differs.
5. **Stream names cannot collide.** A stream is keyed by the CRC32 of its name. Two names with one CRC32 would share random numbers without any error. A test records every name the generator uses, adds the member streams up to 100,000 members, and checks that the CRC32s are distinct.
6. **Truth file times.** A diagnosis known at joining was drawn 1 to 5 years before joining, which could fall before the true onset (diagnosed before having the disease). The truth file now maps such a draw into [onset, joining), keeping its share of the range. The care rules still use the drawn time, so no event moves. A PCOS member on metformin who is later diagnosed with diabetes now gets `dm_treat_at` at her diagnosis (before: only if a second drug was added, and then at that drug).
7. **The BMI sentence.** The realism report said BMI raises true risk less than Indian studies show. The true ratio (BMI 28 or more against below 23) is inside the target; the measured one falls short because single-test false positives, which do not depend on BMI, dilute it. The sentence now prints both spans from the code.

## How it was checked

- Seed 42 at 20,000 members, before and after: only `pharmacy_orders.csv` (product names) and the truth `members.csv` change. The adapter reports 0 validate() problems and 0 answer-key disagreements. Canonical tables other than prescriptions, both cohorts, the flow tables, the features and the four study reports are byte-identical, so no label changed.
- 24 planted bugs, all caught. One first slipped past (mapping from the joining end instead of the onset end, still inside the range); a hand-worked test of `_truth_dx` now catches it.
- An independent review, each suggestion judged by a second agent (DECISIONS.md, 21 Oct 2026).

## Questions to test yourself

1. Why is "one random draw from a shorter list" different from "draw from the full list and redraw if it clashes", for reproducibility?
2. Why does adding one draw in the care layer change a member's later events, but adding one in the export does not?
3. Why are the golden checksums skipped on other package versions instead of failing? What would go wrong either way?
4. What is a CRC32 collision, and how likely is one among 100,000 member stream names?
5. Why is the diagnosis time mapped only in the truth file and not in the care rules?
6. Why does a single-test false positive weaken a measured risk ratio towards 1?
7. Why did no label change even though prescriptions changed? Which label rules read BP drug classes?
