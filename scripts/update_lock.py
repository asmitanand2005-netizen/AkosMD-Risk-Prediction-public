"""Regenerate requirements-lock.txt from the packages installed in this venv.

Run after changing requirements.txt and installing:
    .venv/Scripts/python -m pip install -r requirements.txt
    .venv/Scripts/python scripts/update_lock.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements-lock.txt"

HEADER = """\
# Exact versions for reproducible installs. Do not edit by hand:
# regenerate with  python scripts/update_lock.py
# Install with     python -m pip install -r requirements-lock.txt
"""


def main() -> None:
    frozen = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all",
         "--exclude", "pip", "--exclude", "setuptools", "--exclude", "wheel"],
        check=True, capture_output=True, text=True,
    ).stdout
    pins = sorted((line for line in frozen.splitlines() if line.strip()), key=str.lower)
    LOCK.write_text(HEADER + "\n".join(pins) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(pins)} pins to {LOCK.name}")


if __name__ == "__main__":
    main()
