"""Write one Markdown file holding a review brief and the files an outside reviewer needs (outside review 5:
Phase 5). The bundle is a snapshot for another AI model; it is not committed.

Usage:  python scripts/make_review_bundle.py --out <file.md>
"""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIEF = "docs/reviews/outside_review_5_brief.md"
FILES = [
    "CLAUDE.md",
    "docs/design/phase5_features.md",
    "configs/features.yaml", "configs/labels.yaml", "configs/label_texts.yaml", "configs/atc_classes.csv",
    "src/akosmd_risk/features/__init__.py", "src/akosmd_risk/features/asof.py", "src/akosmd_risk/features/catalogue.py",
    "src/akosmd_risk/features/labs.py", "src/akosmd_risk/features/vitals.py", "src/akosmd_risk/features/meds.py",
    "src/akosmd_risk/features/history.py",
    "src/akosmd_risk/labels/bp.py", "src/akosmd_risk/labels/lists.py", "src/akosmd_risk/labels/diabetes.py",
    "src/akosmd_risk/labels/banned.py", "src/akosmd_risk/schema.py", "src/akosmd_risk/drugs.py",
    "tests/conftest.py", "tests/labels/label_builders.py",
    *sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "tests" / "features").glob("test_*.py")),
    "scripts/plant_leakage_bugs.py", "scripts/plant_asof_bugs.py", "scripts/plant_future_bugs.py",
    "scripts/make_features.py",
    "docs/study/features_report.md",
    "docs/reviews/outside_review_4_features.md",
]
DECISIONS_FROM = "- **2026-10-15** Step 5a drafted"     # the decision log from the start of Phase 5
FENCE = {".py": "python", ".yaml": "yaml", ".csv": "csv", ".md": "markdown"}


def bundle() -> str:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    parts = [(ROOT / BRIEF).read_text(encoding="utf-8"),
             f"\n# The bundle (commit {commit}): {len(FILES) + 1} files\n"]
    for name in FILES:
        text = (ROOT / name).read_text(encoding="utf-8")
        parts.append(f"\n## File: {name}\n\n````{FENCE.get(Path(name).suffix, '')}\n{text.rstrip()}\n````\n")
    log = (ROOT / "DECISIONS.md").read_text(encoding="utf-8")
    start = log.index(DECISIONS_FROM)
    parts.append(f"\n## File: DECISIONS.md (from the start of Phase 5)\n\n````markdown\n{log[start:].rstrip()}\n````\n")
    return "".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    text = bundle()
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}: {len(text):,} characters")


if __name__ == "__main__":
    main()
