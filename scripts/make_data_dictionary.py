"""Refresh the generated tables in docs/data_dictionary.md from schema.py.

Usage:  python scripts/make_data_dictionary.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.data_dictionary import update  # noqa: E402

DOC = ROOT / "docs" / "data_dictionary.md"


def main() -> None:
    old = DOC.read_text(encoding="utf-8")
    new = update(old)
    if new == old:
        print(f"{DOC.relative_to(ROOT)} already up to date")
        return
    DOC.write_text(new, encoding="utf-8", newline="\n")
    print(f"updated {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
