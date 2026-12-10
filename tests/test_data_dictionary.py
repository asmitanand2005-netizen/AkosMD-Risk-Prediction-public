"""The data dictionary must match schema.py exactly.

If this fails, run `python scripts/make_data_dictionary.py` and review the diff.
"""
from pathlib import Path

import pytest

from akosmd_risk import data_dictionary

DOC = Path(__file__).resolve().parents[1] / "docs" / "data_dictionary.md"


def test_data_dictionary_is_up_to_date():
    text = DOC.read_text(encoding="utf-8")
    assert data_dictionary.update(text) == text


def test_every_table_has_a_generated_block():
    text = DOC.read_text(encoding="utf-8")
    for name in data_dictionary.sections():
        assert data_dictionary.BEGIN.format(name) in text
        assert data_dictionary.END.format(name) in text


def test_missing_block_is_an_error():
    with pytest.raises(ValueError, match="members"):
        data_dictionary.update("no markers here")
