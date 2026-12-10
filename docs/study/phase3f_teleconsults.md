# Study notes: step 3f, teleconsults and ICD inference

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/adapters/akosmd_v0/teleconsults.py` | `teleconsults.csv` to the canonical diagnoses table, filling in missing ICD-10 codes |
| `configs/adapter/dx_text_icd.csv` | Ordered, whole-word text patterns to ICD-10 codes, each with its meaning |
| `tests/adapters/test_teleconsults.py` | Each kind of text, the safety rule for sugars, agreement with the answer key and with the doctors' codes |

## Key ideas
- **About a quarter of notes have no ICD code.** The adapter infers one from the doctor's text and marks it `icd_inferred`, so later phases can choose whether to trust inferred codes (a step 4a decision).
- **When in doubt, do not code.** A text with negation, doubt or family wording ("T2DM ruled out", "Father - T2DM", "No HTN") or a look-alike condition ("Pulmonary hypertension", "Type 1 DM") is left uncoded and reported. A false E11 or I10 would become a false label; a missing code only means a person reads the text. The first version got this wrong, and the review caught it.
- **Order and whole words.** PCOS and raised or borderline sugars are checked before any diabetes wording, so "Raised sugars" can never become E11. Patterns match whole words only, so "fever" does not match inside another word.
- **A doctor's code is never replaced;** only format is repaired ("E11 9" to "E11.9"), and an unreadable code is re-inferred from the text.
- **Repairing format, not meaning.** "E119" gets its dot back ("E11.9"); the text is never changed.
- **Unknown text is kept with a null code** and reported, so the pattern table can grow when real notes arrive.
- **Time order.** A note cannot close before its consult; such rows are dropped, because the contract requires available time on or after event time.

## Questions to test yourself
1. Why are sugar-related patterns tried before diabetes patterns?
2. Why mark inferred codes instead of treating them like the doctor's codes?
3. What would go wrong if "fever" matched inside "Fevergrass"?
4. Why keep a consult whose text no rule recognises?
5. Why is leaving "T2DM ruled out" uncoded safer than coding it, and what does it cost?
