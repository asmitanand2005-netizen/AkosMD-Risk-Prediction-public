"""Columns of the label tables that must never be used as features (design section 8, test 4).

Phase 5 builds every feature from the canonical tables as of the index time. From a label table it
takes only the identifiers, to know whose features to build and when, and the label as the target.
Every other column either describes the outcome (onset, completion, route, flags, glucose tested in
the window) or repeats a cohort decision, so it is never taken from the label table. Phase 5 reads a
cohort file only through an allow-list (IDENTIFIERS and TARGET) and tests that; this list documents why
every other column is left out, and a test fails if a label table gains a column not listed here.
Features with the same meaning (age at T, the index systolic) are computed afresh from the canonical
tables as of T; index_time is used only as the as-of time.
"""

IDENTIFIERS = ("member_id", "index_time")
TARGET = "label"

BANNED_FEATURE_COLUMNS = frozenset({
    TARGET,
    # cohort bookkeeping
    "status", "reason", "period", "sampled", "day", "n_tests", "collected_at", "age",
    # diabetes exclusions at T and the member phenotype (outcome side)
    "excl_known_diabetes", "excl_glucose_lowering", "excl_phenotype_met", "excl_diabetic_result", "excl_other_diabetes",
    "onset_time", "confirmed_time", "rule", "known", "onset_at_joining", "flagged", "glucose_tested_in_window",
    # hypertension index reading and outcome
    "reading_time", "available_time", "sbp", "dbp", "entry_mode", "high", "completed_time", "kiosk_completed_time",
    "home_completed_time", "route", "cuff_before",
})
