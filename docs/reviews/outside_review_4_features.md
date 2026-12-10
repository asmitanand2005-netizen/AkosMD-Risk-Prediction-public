# Outside review 4: Phase 5 features (engine, lab and vitals features), received 16 Oct 2026

Snapshot reviewed: bundle 4 (commit b9c21a0, after 5d). Status: NOT YET JUDGED. A judge must reproduce each item against the current code first.

Reviewer's summary: no leakage found (every calculator reads through visible_rows or lab_samples; only member_id and as_of reach calculators; left_at dropped); formulas right (CKD-EPI 2021, slopes, sample SD, BMI median height); catalogue matches the design; report counts reconcile.

| # | Sev | Claim | Where |
|---|---|---|---|
| 1 | Low | age_years reads the birth month and day in UTC but the sample day in IST; if an adapter stores an IST date of birth converted to UTC (30 Apr 18:30 UTC), birthdays fall a day early (eGFR, and D10's age-21 cut). Fix: convert birth to the same zone, or validate() that birth_date is 00:00 UTC. | labels/diabetes.py age_years |
| 2 | Low | home_sessions_at anchors sessions after the window cut, so a reading just outside the window regroups the readings inside (W0-10s, W0+60s, W0+130s: one session in the 30-day window, two over all history). Fix: build sessions from all visible readings, then keep sessions whose start_time is in the window. | features/asof.py home_sessions_at |
| 3 | Low | Four glucose features ignore their catalogue concept (they read labels.yaml); the concept is documentation only. Read it from the entry, or test that it equals labels.yaml. | features/labs.py _loincs users |
| 4 | Low | Two catalogue tests use bare pytest.raises(ValueError); add match= so the right check is proven. | tests/features/test_asof.py |
| 5 | Medium (real data) | Date-only collection times would merge same-day results of one LOINC into "versions". Flag midnight event_times per lab partner in the adapter; ask AkosMD. | asof.lab_samples, adapter |
| 6 | Low | No home, kiosk-index, days-since or eGFR feature is tested with a gap; add one gap-15 test per family. | tests/features |

Challenges: one-calendar-day rules (prediabetic, days-between anchor) vs a sampling episode of 7 days; lab_glucose_tests_n always includes the index day's own tests, so it measures the lab package (exclude the index day for F6's intent); lab_days_between missing for 48% (first-year index dates) so its indicator is a calendar clock (name in design section 7); session anchoring as a stated design choice; kiosk slope 3 points over 90 days reaches 130 mmHg/year (180-day span or Phase 6 winsorising: the design should say).
