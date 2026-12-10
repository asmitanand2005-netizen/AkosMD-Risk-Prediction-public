# Study notes: step 4b, the diabetes labels

## What was built
| File | What it does |
|---|---|
| `configs/labels.yaml` | The signed-off settings (window 395 days, lookback 455 days, pair gaps, age 21, extract date) and the code and drug lists of design 2.1 |
| `configs/label_texts.yaml` | The diagnosis-text groups (known case, mention, type 1, gestational, steroid-induced, pregnancy, hypertension) and their blocking patterns (family history, negation, doubt, look-alikes) |
| `src/akosmd_risk/labels/lists.py` | Loads both files and applies them to canonical rows: code roles, text groups, dispensing lines |
| `src/akosmd_risk/labels/diabetes.py` | Check-ups (D1), inclusion, the five exclusions at T (3.2), the member phenotype (3.3, D11, D12, D13) and the label of every candidate index date (3.3, D20) |
| `src/akosmd_risk/checks/diabetes_truth.py` | Measures the labels against the hidden truth: truth groups, PPV, sensitivity, NPV, the noise band, the treatment flags of 7.4. A separate package, so the label code can never import it |
| `scripts/diabetes_label_report.py` | Writes `docs/study/diabetes_labels_4b.md`, the truth report, from code |
| `tests/labels/` | The lists, the texts, 50 hand-built members (design section 8 tests 5 to 7), the integration test on an adapted export, the truth code |

## Key ideas
- **Two kinds of time.** Everything decided at the index time T (who is included, who is excluded) uses only rows with `available_time` at or before T, and for lab results the version visible at T. The phenotype and the label use everything visible by the extract date, at the final version. A test plants each mix-up and sees it fail.
- **Onset is a fact about the member.** The phenotype table has one row per member: the first event of the earliest qualifying pair (D11). An index date is labelled 1 when that onset falls in (T, T + 395 days]. Built once, it cannot disagree with itself between index dates.
- **Undecided is not negative.** An abnormal result in the window whose confirmation would come after leaving or after the extract is dropped, not labelled 0. So is every index date whose window runs past the extract (D20).
- **Lists live in config, tested against the design.** A test checks `configs/labels.yaml` holds exactly the lists you signed off, so a silent edit fails CI.
- **Checked against an independent implementation.** On 20,000 members (seed 42) the step 4b code and the step 4a evidence prototype, written separately, agree on the status, reason and label of all 40,466 candidate index dates. The 4b code runs in about 2 seconds.
- **The truth report has no pass mark (D17).** It reads every case the design asks to explain: the five B1 cases are each a single diabetic result older than the 455-day lookback, never confirmed (the D3 boundary working as designed); the one C or D positive outside the noise band is a prediabetic member whose HbA1c read about 3.5 standard deviations high, confirmed by a fasting glucose 2 standard deviations high 23 days later, a tail event of the test noise that a clinician reading the results would also call diabetes.

## Questions to test yourself
1. Why does the exclusion at T read `available_time`, but the phenotype read rows visible by the extract date?
2. What is a lab "version", and which version does each part of the code use?
3. Why is onset dated at the first event of a pair rather than the confirmation? What does that choice force on the follow-up rules?
4. A member has an abnormal HbA1c 20 days before the window ends and leaves a month later. Why is the index date dropped rather than labelled 0?
5. Why do glucometer strips exclude a member but never start a label?
6. Why is the truth-checking code in a separate package, and how does a test enforce that?
7. What does it mean that two independent implementations agree on 40,466 index dates, and what would it not prove?
8. Read the B1 table in the truth report: why are those members not excluded, and should they be?
