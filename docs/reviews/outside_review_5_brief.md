# Outside review 5: brief for the reviewer (Phase 5, the as-of features, complete)

You are reviewing Phase 5 of a project that predicts, for members of an Indian corporate wellness programme, (1) type 2 diabetes onset within 395 days of an annual check-up and (2) loss of blood pressure control within 182 days among treated hypertensive members who are controlled at that date. All data so far is synthetic, shaped like the real exports. Phase 5 turns canonical tables into features "as of" each prediction time T. The bundle you are given holds the design, the configs, all feature code, its tests, the planted-bug scripts, the latest feature report and the project's decision log since Phase 5 began.

## What Phase 5 must guarantee
- **No information from after T.** Every clinical row has `event_time` (when it happened) and `available_time` (when our systems could first see it). A feature at T may use only rows with `available_time <= T`. `members.left_at` (leaving) is never read.
- **The Phase 5 check.** Changing any data released after a cut time C leaves every feature at or before C identical (`tests/features/test_change_the_future.py`).
- **Correctness against the signed-off design** (`docs/design/phase5_features.md`, decisions F1 to F14), with missing values kept missing and given indicators, never imputed here.

## What we would like you to look for
1. **Leaks.** Any path by which a feature can see a row released after its as-of time, `left_at`, the label, or any cohort column other than member and index time. Include indirect paths: shared helpers, ordering and tie rules, sessions or visits built across T, the gap, data-derived "now" or extract times.
2. **The Phase 5 check itself.** Could `test_change_the_future.py` pass while a real leak exists? Look at what the future version changes, which late rows it adds and to whom, the cut times and as-of times chosen, the gap runs, and the guard tests. Name a concrete leak it would miss, if there is one.
3. **Each feature against its design row and catalogue entry** (`configs/features.yaml`): windows and their closed bounds, minimum points and spans, units, missing versus zero, the Indian calendar for days and hours, versions of amended lab results, kiosk visits (10 minutes) and home sessions (2 minutes), drug classes rather than ATC prefixes, the diabetes ban on A10 drugs and strips, and the diagnosis code lists and text groups shared with the labels.
4. **Tests that would pass on wrong code.** Weak, tautological or hand-computed expectations that mirror the code; planted bugs that are caught for the wrong reason.
5. **Readiness for Phase 6** (member and time split, then models): features that act as a calendar clock, a client or lab-package proxy, a pure product of a generator setting, or a suspicion or treatment signal; anything the model builders must know before they start.

## Already known, please do not re-report
- Outside review 4's items (saved in `docs/reviews/outside_review_4_features.md`) and how each was settled (decision log, 21 and 22 Oct 2026). Deferred there: date-only lab collection times (real-data adapter), kiosk slope extremes (clipping in Phase 6), the days-between missing indicator as a clock (reported per split period in Phase 6).
- The two diabetes history flags (`dx_gdm_history`, `dx_steroid_dm_history`) are always 0 on synthetic data; only hand-built tests exercise them.
- `dx_diabetes` means "any diabetes" in both codes and text (decided 22 Oct 2026). Negative past-history lists ("No h/o DM, HTN", "No DM, HTN, CAD") negate every disease in them, while a bare two-item "No DM, HTN" counts the second disease (decided 21 and 22 Oct 2026); please review the text reader against these decisions, not against them as choices.
- The change-the-future test cannot see a bug that changes what a feature reads before C; those are covered by the family tests and `scripts/plant_asof_bugs.py` (its docstring explains the split).
- Synthetic-only simplifications listed in design section 7 (features driven by generator settings).

## How to answer
A table, most severe first, with one row per finding:

| # | Severity (High, Medium, Low) | Claim, with a concrete failing input or scenario | Where (file and function) | Suggested fix |

Then, separately, any challenges to design choices (not bugs), each in one or two sentences. Please say plainly where you looked and found nothing. Every claim will be reproduced against the code by a second reviewer before anything changes, so a concrete scenario matters more than a long list.
