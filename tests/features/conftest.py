"""The feature tests reuse the hand-built member builders of tests/labels (the adapted export fixture is in
tests/conftest.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labels"))
