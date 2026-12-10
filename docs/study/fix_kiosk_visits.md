# Fix: kiosk readings within 10 minutes are one visit (22 Oct 2026)

Files: `src/akosmd_risk/features/vitals.py` (`_visits`, `kiosk_visits_n`, `kiosk_days_since_prev`), `src/akosmd_risk/labels/bp.py` (`session_numbers` gains a `limit`), `configs/features.yaml` (`visit_minutes: 10`), `tests/features/test_vitals_features.py`, `scripts/plant_asof_bugs.py`, `docs/design/phase5_features.md`. Decision: `DECISIONS.md`, 22 Oct 2026 (your decision of 21 Oct).

## What changed and why

1. **A visit, not a moment.** Before, every distinct kiosk event time was a visit, so a recheck three minutes after a high reading counted as a second visit. Now a member's kiosk readings within 10 minutes of a visit's first reading are one visit. The grouping is the one home sessions use (anchored at the first reading, not chained), with 10 minutes instead of 2, through the same helper. Readings at 0, 6 and 12 minutes are two visits, because 12 is more than 10 minutes after 0.
2. **Days since the previous visit.** A visit is timed at its first reading, and the index reading's own visit is skipped. Before, a recheck four minutes before the index reading was "the previous visit", which gave a gap of minutes.
3. **The minutes are a setting.** `visit_minutes: 10` sits in the catalogue's thresholds, so changing it is a config change with its own catalogue hash.
4. **No label changes.** The labels never count visits: every kiosk reading is a hypertension index date (the lottery picks one per period), control uses the 90-day mean of readings, and the kiosk route needs two high readings 7 days apart. Whether those rules should use visits is asked separately.

## How it was checked

- Tests for 3, 10 and 11 minutes, the anchored grouping, a weight row inside a visit, and a recheck before the index reading.
- Six planted bugs for the new rule, all caught. One old bug is retired because it is no longer a bug (rows of one moment are one visit anyway). 97 in all.
- Seed 42: the diabetes visit count's maximum falls from 16 to 13 (features report). By an ad hoc comparison of the feature files, 1,019 diabetes and 951 hypertension rows of the visit count, and 90 of days since the previous visit, change.

## Questions to test yourself

1. Why is a recheck minutes later one visit clinically, and which features did double counting inflate?
2. Readings at 0, 6 and 12 minutes: why two visits and not one? What would a "chained" rule give, and why is anchoring safer?
3. Why does `kiosk_days_since_prev` skip the index reading's own visit? Give the gap it would report otherwise.
4. The helper is shared with the labels' home sessions. How do you know the labels did not change?
5. Why did the summary figures of the hypertension features barely move although 951 rows changed?
6. The labels count readings, not visits. Name the three label rules that use kiosk readings and say whether a recheck could change each.

## Follow-up: the slope through visit means (22 Oct 2026)

`kiosk_sbp_slope_year` now fits visit means instead of single readings: each visit's systolic readings are averaged and timed at its first reading, and the minimum 3 points and 90-day span count visits. Your other decision keeps the labels reading-based. At seed 42 the extremes did not move (-133 and 72 mmHg/year), so they are not recheck artefacts (about 2% of seed-42 kiosk moments come within 10 minutes of the previous one); clipping in step 6c is still needed.

7. Visits 180, 90 and 1 days before T of 120, 124 and a pair 160 then 128 three minutes apart: what slope does the visit rule give, and what did the reading rule give? Why do they differ?
8. The extreme slopes stayed after this change. What does that tell you, and why is "the fix did not change the extremes" a useful result rather than a failure?

