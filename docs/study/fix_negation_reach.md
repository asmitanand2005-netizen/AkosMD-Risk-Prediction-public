# Fix: how far a negation reaches in a diagnosis text (22 Oct 2026)

Files: `configs/label_texts.yaml` (the negations, history words, sentence ends, template answers), `src/akosmd_risk/labels/lists.py` (negated words are blanked out instead of blocking the item), `tests/labels/test_texts.py`, `scripts/plant_text_bugs.py`, `docs/design/phase4_labels.md` (section 2.1). Decisions: `DECISIONS.md`, 21 Oct 2026 (your option B) and 22 Oct 2026.

## What changed and why

1. **A negation stops at the comma (your option B).** Before, "No DM, HTN" negated both diseases, and "No HTN, T2DM" hid a diabetic. Now a disease after a comma is a finding: "No DM, HTN" is hypertension and "No HTN, T2DM" is diabetes. For diabetes this is the safer side: a wrongly read diabetes only excludes a member, while a missed one lets a prevalent diabetic become a new case.
2. **A negation hides only the words it reaches.** The negation's matched words are blanked out and the rest of the item is still read. So "K/C/O T2DM with no diabetic retinopathy" is a known case again (before, the whole item was blocked).
3. **History words are free, but the window has stop words.** "No past history of DM/HTN" put 16 characters between "No" and "DM", one more than the 15 allowed, so it read as both diseases. Words such as "past", "history", "of", "h/o" and "known" now do not count against the 15 (they never cross a new line: "Smoking: No" on one line must not negate the next). The window stops at "but", "for", "k/c/o", "kco", "known" or the other disease unless the two are joined by "/", "&", "or", "and" or "nor": "No history of HTN but DM since 5 yrs" is diabetic, "No HTN/DM" negates both.
4. **Templates without commas.** "HTN: No DM: Yes" read as hypertension only. An answer (yes, no, nil, negative and so on) followed straight by the next label now gets a comma, so each answer is its own item. "DM: No complications" has no label after "No", so it is left alone and stays diabetes, and a label never starts with two disease words ("H/o: No HTN DM: 5 yrs" is a negated HTN, then the label "DM").
5. **Decimal points.** "K/C/O HTN on Amlo 2.5, DM" was split into two sentences at "2.5", so the known-case word never reached DM. A dot between two digits no longer ends a sentence.

No synthetic text changes group (a test pins all 23), so at seed 42 the cohorts and flow tables are byte-identical. Ten planted bugs in `scripts/plant_text_bugs.py` are all caught.

## Known limits (judged 22 Oct 2026, not changed)
- "No DM on OHA" and "Not diabetic on insulin" read as a known diabetic: only the negated words are blanked, so "on OHA" is still read. The cautious side (the member is excluded); a test pins it.
- Over-reading, the cheap side for diabetes: "No comorbidities like DM/HTN/CAD", "Neither DM nor HTN", "No medical history of DM", "No diabetes mellitus or hypertension" (HTN read; the 15 characters), "No T1DM" (type 1 read). "No treatment for DM" now reads as diabetes, which is usually right (an untreated diabetic).
- Dash templates are not split: "DM - No HTN - Yes" gives diabetes only.

## Open for you
Option B read literally makes a pure list such as "No DM, HTN, CAD" or "No h/o DM, CAD, HTN" negate only its first item. Keep it, or keep a list rule for "No h/o ..."?

## Follow-up: negative past-history lists (your decision of 22 Oct 2026, PR #50)
Testing main showed "No h/o DM, HTN", "Nil DM, HTN", "Denies DM, HTN" and "No DM, HTN, CAD" read as hypertensive. In Indian notes these mean "none of these", so a new negation, `negated_list`, blanks a whole list when it starts with a history marker ("No h/o", "No history of", "No k/c/o", "Not a k/c/o", "Nil/Denies h/o", or "Nil" or "Denies" straight before a disease word), or when it is a "No" list of three or more items that are disease words only. The list continues past a comma only when its first item names a disease (so "Not a known case of anything, DM" and "No h/o surgery, T2DM" keep the diabetes) and only into items made of disease words alone, so "No h/o HTN, URTI, T2DM", "No h/o HTN, Dx: T2DM" and "No h/o HTN, DM, on Glycomet" keep the diabetes; an item with an affirming word still counts ("No h/o DM, HTN on Telma" counts the hypertension). Inside the first item it stops at "but", "for", "except", "other than", "apart from", "besides", "however" or "only" ("No h/o any illness except DM" is diabetic). A bare two-item "No DM, HTN" still follows option B. `dx_diabetes` now means any diabetes, codes and text alike.

7. Why does "No h/o DM, HTN" negate both diseases while "No DM, HTN" counts the hypertension? What does the history marker tell the reader?
8. Why must a list continue only from a first item that names a disease? Give the text that would hide a diabetic otherwise.

## Questions to test yourself
1. Why is reading "No HTN, T2DM" as diabetic the safer error for the diabetes task? What is the cost on the hypertension side of reading "No DM, HTN" as hypertension?
2. Why blank out the negated words rather than block the whole item? Give a text where the two differ.
3. Why are history words exempt from the 15-character window, why must they not cross a new line, and why does the window stop at "but" and at the other disease?
4. "DM: No complications" and "DM: No HTN: Yes": why does the template rule split one and not the other?
5. Why can a decimal point end a sentence by mistake, and which label rule (D13) does that affect?
6. Why does no synthetic number change, and what would you check on real data before trusting the new rules?
