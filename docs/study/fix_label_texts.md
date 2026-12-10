# Fix: label text rules after outside review 3 (16 Oct 2026)

Files: `configs/label_texts.yaml` (the rules and the reading order in its header), `src/akosmd_risk/labels/lists.py` (`text_groups`), `src/akosmd_risk/labels/diabetes.py` (`member_phenotype`, the D13 tie), `tests/labels/test_texts.py`, `tests/labels/test_diabetes.py`. Decisions: `DECISIONS.md`, 16 Oct 2026; design 2.1 "Revised 16 Oct 2026".

## What changed and why

A diagnosis note is now read in three levels: the **text**, its **sentences** (split at full stops and semicolons) and each sentence's **items** (split at commas and new lines; no negation crosses a new line). Before, there were only two levels: the whole text and its clauses.

1. **Negations block only what they reach.** A negation such as "no ... DM" is matched on the sentence. Its match covers some items; only those are blocked. "No DM, HTN": the hypertension negation's match runs from "No" to "HTN", so both items are blocked and nothing is added (PR #24's decision). "Known diabetic, no diabetic foot": the negation covers only the second item, so the first still says known diabetic. Before, a negation anywhere hid the disease from the whole text, which missed known diabetics: the costly error for the diabetes task, because they then enter the cohort and can become false new cases.
2. **Trailing negations.** Intake templates write "DM: No", "HTN - nil". These count only at the end of an item, so "DM no complications" is still diabetes.
3. **Known-case carry.** "K/C/O HTN, DM" puts the carry word in the first item and the diabetes in the second. The carry walks forward item by item and stops at the first blocked item (negated, family history, doubt, look-alike). Without it, D13 could not date the onset at joining for the commonest Indian comorbidity wording. It must not over-reach either: "Known smoker, DM" and "K/C/O HTN, DM - newly detected" stay mentions, because dating a genuinely new case at joining loses a true positive.
4. **Secondary hypertension across a comma.** "HTN, secondary to CKD" is a look-alike (I15 wording, excluded by D4b), so it must not count. "HTN with secondary polycythaemia" is ordinary hypertension with a complication, so it must count.
5. **Smaller ones.** Dotted abbreviations ("D.M.", "H.T.N") are closed up before splitting at full stops, the final dot becoming a comma; runs of spaces become one space (a long run once made a pattern take 30 seconds); NIDDM is a diabetes word; "Pre HTN" with a space is a look-alike; "steroid induced" needs a glucose word next to it.
6. **The D13 tie.** Two rows of one consult share an event time. The code took "the first row", which depended on the order rows arrived in. Now a known-case row wins the tie.

## How it was checked

- Every new rule has tests in both directions (what must match, what must not); each rule has at least one test that fails on the old code, and the others are guards that pass on both.
- `test_no_synthetic_text_changes_group` pins the groups of the generator's 23 texts, so no synthetic number changes.
- An independent reviewer planted bugs in a copy of the code; a second agent judged each finding. Two regressions were fixed that way: a known-case list written one disease per line, and "K.C.O. DM" with a final dot.
- One end-to-end test rebuilds the reviewer's member ("K/C/O HTN, DM" on a consult a month after joining) and checks that the onset is now dated at joining.

## Questions to test yourself

1. Why is a missed known case worse than an extra exclusion for the diabetes task, and which way does each rule here err?
2. "No DM, HTN" adds no hypertension, but "Known diabetic, no diabetic foot" keeps diabetes. Walk through how the same negation rule gives both answers.
3. Why does "DM: no, HTN: yes" need a special guard, and what would go wrong without it?
4. Why is a bare trailing "-" a negation for GDM but not for diabetes or hypertension?
5. Why is "HTN, secondary to CKD" left out of hypertension, and which signed-off decision does that protect?
6. What does it mean for a result to "depend on row order", and why is that a reproducibility problem (rule 4)?
7. Why did no synthetic number change, and how was that shown rather than assumed?
8. Name the four known limits recorded with this fix (plus the GDM-on-insulin one) and say which phase each one matters in.
9. Why is a new line an item separator rather than a sentence end? Give one text that each choice would get wrong.
10. Why does the final dot of "K.C.O." become a comma rather than disappear?
