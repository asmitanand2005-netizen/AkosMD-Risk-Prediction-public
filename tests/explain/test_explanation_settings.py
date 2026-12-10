"""Step 8b: the declarations in configs/explanations.yaml are exactly the signed design's (docs/design/
phase8_explanations.md section 6), so a typo in the settings cannot change what the Phase 8 check judges."""
import re
from pathlib import Path

from akosmd_risk.explain.groups import settings

ROOT = Path(__file__).resolve().parents[2]
DESIGN = (ROOT / "docs" / "design" / "phase8_explanations.md").read_text(encoding="utf-8")
WORDS = {"higher risk": "higher", "lower risk": "lower", "ambiguous": "ambiguous", "no expectation": "none",
         "no clinical expectation": "none"}


def design_declarations(task: str) -> dict[str, str]:
    """Every backticked feature in the task's declaration table, with its expected direction."""
    start = DESIGN.index("**Diabetes** (onset" if task == "diabetes" else "**Hypertension** (loss")
    block = DESIGN[start:DESIGN.index("\n\n", DESIGN.index("| Feature |", start) + 1)]
    out = {}
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4 or not cells[0].count("`"):
            continue
        expected = next(v for k, v in sorted(WORDS.items(), key=lambda kv: -len(kv[0])) if cells[1].startswith(k))
        for f in re.findall(r"`([a-z0-9_]+)`", cells[0]):
            out[f] = expected
    return out


def test_declarations_match_the_signed_design():
    s = settings()
    for task in ("diabetes", "hypertension"):
        ours = {f: d["expected"] for f, d in s["declarations"][task].items()}
        assert ours == design_declarations(task), task


def test_families_match_the_design_and_settings_values():
    s = settings()
    assert s["floor"] == 0.01 and s["flag_share"] == 0.25 and s["range_percentiles"] == [5, 95]
    for fam, spec in s["families"].items():
        assert f"| {fam} |" in DESIGN
        assert set(spec["anchors"]) <= set(spec["members"])
