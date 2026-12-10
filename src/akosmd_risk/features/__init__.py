"""Phase 5: as-of features (docs/design/phase5_features.md, signed off 15 Oct 2026).

Every feature describes a member using only what AkosMD could see at the index time T. The engine takes
only (member_id, index_time) pairs, never a label or any other cohort column, and reads only the
canonical tables.
"""
