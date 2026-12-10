"""Step 7b: the signed validation plan and the frozen record have not changed since the user signed them
(`configs/validation_signoff.yaml`; guide 16.2: the plan is fixed before the test set is opened)."""
from pathlib import Path

import yaml

from akosmd_risk.evaluation.freeze import file_sha256

ROOT = Path(__file__).resolve().parents[2]
SIGNOFF = ROOT / "configs" / "validation_signoff.yaml"


def test_the_signed_plan_and_frozen_record_are_unchanged():
    record = yaml.safe_load(SIGNOFF.read_text(encoding="utf-8"))
    assert record["signed_by"] and record["signed_on"]
    assert file_sha256(ROOT / "docs" / "validation_plan_7.md") == record["sha256"]["validation_plan"]
    assert file_sha256(ROOT / "configs" / "frozen_7b.yaml") == record["sha256"]["frozen_record"]
