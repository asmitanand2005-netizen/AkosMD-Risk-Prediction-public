# Outside review 1b: second pass on Phases 1 and 3 (contract and adapter), received 16 Oct 2026

Snapshot reviewed: the original bundle 1 (commit b9c21a0, before PR #35), with a prompt listing the first review's findings as already found.
Status: NOT YET JUDGED. A judge must reproduce each item against the current code (after #35) before anything changes.
Saved from the outside reviewer's answer; see docs/NEXT.md for where it stands.

| # | Sev | Claim | Where |
|---|---|---|---|
| 1 | High | An amendment chain returning to an earlier amended value (final 8.5, amended 5.8, amended 6.2, amended 5.8) drops the last 5.8 as duplicate, so 6.2 is seen as latest. The duplicate key includes status but cannot tell a resend from a new version within an amendment chain. Extend test_a_chain_of_amendments_keeps_every_version. | labs.py duplicates (step 2) |
| 2 | Medium | Labs never call outside_membership: samples after leaving or before birth are used, then validate() reports event_after_leaving; they also feed the lab-month unit verdict. A sample taken before leaving but reported after must stay usable. | labs.py after the time checks |
| 3 | Medium | Members dedupe on trimmed refs but the conflict lookup uses raw refs: "AK1" and " AK1 " raise KeyError. | members.py duplicate handling |
| 4 | Medium | The adapter omits the contract's EARLIEST_BIRTH (1900) check; an 1890 row is used and a corrected 1990 row for the same ref is dropped as duplicate. | members.py bad_dates |
| 5 | Medium | A blank lab_partner becomes "" (validate: blank_string); blank partners also pool into one lab for the unit verdict. Make it null and exclude unknown labs from the lab-month inference. | labs.py lab |
| 6 | Medium | validate() line consistency ignores units_per_pack: components of one line may disagree on pack size. | schema.py shared columns |
| 7 | Medium | Duplicate column names crash validate() (AttributeError), against "never raises on bad data". | schema.py column checks |
| 8 | Low | The reconciliation test is partly circular (dropped = rows_in - used); nothing checks that each used row produced canonical rows. | run.py summary, test_full_run.py |
| C1 | Challenge | Duplicates run before time_order, so a valid copy can be dropped as duplicate of an impossible copy (reported before collected) that wins as earliest. Pick the earliest temporally valid copy. Same for kiosk syncs, home uploads, consult closures. | labs.py, vitals.py, teleconsults.py |
| C2 | Challenge, possible leak | A later conflicting amendment drops the whole sample, including a version visible days earlier: adding day-3 data changes the day-2 view (future information changes the past). Preserve earlier unambiguous history. Check against the Phase 5 change-the-future rule and phase3_adapter.md. | labs.py conflicting_result |

Reviewer also checked and found correct: pharmacy times, late home uploads, Indian lab-months and the 45 wait, _never_visible, kiosk scale kept on bad BP, 88 schema tests pass on the snapshot.
