"""The frozen models committed in data/models (the laptop rebuild of 2 Nov 2026; the user's decision): their saved
predictions are the rebuild record's, and every number of the rebuild record agrees with the signed step 7b freeze
to within a small relative tolerance (the rebuild differs only in floating-point detail: the same cohorts, split and
settings; the processor's arithmetic differs in the last bits)."""
from pathlib import Path

import yaml

from akosmd_risk.evaluation.freeze import file_sha256

ROOT = Path(__file__).resolve().parents[2]
SIGNED = yaml.safe_load((ROOT / "configs" / "frozen_7b.yaml").read_text(encoding="utf-8"))
REBUILD = yaml.safe_load((ROOT / "configs" / "frozen_rebuild_8.yaml").read_text(encoding="utf-8"))
TOLERANCE = 1e-4      # relative; the largest difference found on 2 Nov 2026 was 2.8e-5


def numbers(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from numbers(v, (*path, k))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, x


def test_the_committed_model_files_are_the_rebuild_records():
    for task, f in REBUILD["tasks"].items():
        for role in ("main", "secondary"):
            files, digests = f[role]["files"], f[role]["sha256"]
            assert (ROOT / files["model"]).exists(), files["model"]
            assert file_sha256(ROOT / files["dev_predictions"]) == digests["dev_predictions"], (task, role)
            assert file_sha256(ROOT / files["oof_predictions"]) == digests["oof_predictions"], (task, role)


def test_the_rebuild_agrees_with_the_signed_freeze():
    signed = dict(numbers(SIGNED))
    rebuilt = dict(numbers(REBUILD))
    assert signed.keys() == rebuilt.keys()
    for path, a in signed.items():
        b = rebuilt[path]
        assert abs(a - b) <= TOLERANCE * max(abs(a), 1e-12), (path, a, b)
    assert SIGNED["sha256"] == REBUILD["sha256"]          # the same settings files and lock
    for task in SIGNED["tasks"]:
        assert SIGNED["tasks"][task]["sha256"]["cohort_file"] == REBUILD["tasks"][task]["sha256"]["cohort_file"]
