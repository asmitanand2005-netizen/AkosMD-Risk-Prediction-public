"""Step 8c: the model cards' sources are checked by fingerprint before a card is written, and the reports' markdown
is read exactly (src/akosmd_risk/cards/sources.py)."""
import shutil

import pytest

from akosmd_risk.cards import sources as S

TEXT = """# Report

## Diabetes

12 test index dates of 10 members, 2 events (rate 0.1667).

### Results

| A | B |
|---|---|
| 1 | x |
| 2 | y |

### The secondary model

| A | B |
|---|---|
| 9 | z |

## Hypertension

| A | B |
|---|---|
| 3 | w |
"""


def test_a_section_runs_to_the_next_heading_of_its_level():
    d = S.section(TEXT, "Diabetes")
    assert "### Results" in d and "Hypertension" not in d
    assert S.first_table(S.section(d, "Results"))["A"].tolist() == ["1", "2"]
    assert S.first_table(S.section(TEXT, "Hypertension"))["B"].tolist() == ["w"]


def test_the_main_part_stops_before_the_secondary_model():
    main = S.before(S.section(TEXT, "Diabetes"), "### The secondary model")
    assert [t["A"].tolist() for t in S.tables(main)] == [["1", "2"]]


def test_ambiguous_or_missing_text_is_refused():
    with pytest.raises(ValueError, match="one heading"):
        S.section(TEXT + "\n## Diabetes\n", "Diabetes")
    with pytest.raises(ValueError, match="one heading"):
        S.section(TEXT, "Missing")
    with pytest.raises(ValueError, match="once"):
        S.before(TEXT, "| A | B |")
    with pytest.raises(ValueError, match="no table"):
        S.first_table("no tables here")
    with pytest.raises(ValueError, match="one line"):
        S.paragraph(TEXT, "nothing starts like this")


def test_a_table_comes_back_unchanged():
    block = "| A | B |\n|---|---|\n| 1 | x |\n| 2 |  |"
    assert S.as_markdown(S.first_table(block)) == block


def test_the_real_sources_check_out():
    assert S.source_problems() == []


@pytest.fixture
def copy(tmp_path):
    """A copy of the source files, to break one at a time."""
    for name in (S.FROZEN, S.SIGNOFF, S.UNLOCK, S.FROZEN_LOCK, S.LOCK, S.REPORT_7C, S.MODELS_YAML,
                 S.EVALUATION_YAML, S.SPLITS_YAML):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(S.ROOT / name, tmp_path / name)
    assert S.source_problems(tmp_path) == []
    return tmp_path


def _append(path, text):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(text)


@pytest.mark.parametrize("name, problem", [
    (S.FROZEN, "signed with"),
    (S.REPORT_7C, "step 7c report"),
    (S.FROZEN_LOCK, "frozen_lock_7b.txt"),
    (S.MODELS_YAML, "models.yaml changed after the freeze"),
    (S.EVALUATION_YAML, "evaluation.yaml changed after the freeze"),
    (S.SPLITS_YAML, "splits.yaml is not the one"),
])
def test_a_changed_source_is_caught(copy, name, problem):
    _append(copy / name, "\n# changed\n")
    assert any(problem in p for p in S.source_problems(copy))


def test_a_changed_pin_is_caught_but_an_added_package_is_not(copy):
    _append(copy / S.LOCK, "newpackage==1.0\n")
    assert S.source_problems(copy) == []
    text = (copy / S.LOCK).read_text(encoding="utf-8")
    pin = next(line for line in text.splitlines() if line.startswith("numpy=="))
    (copy / S.LOCK).write_text(text.replace(pin, "numpy==0.0.1"), encoding="utf-8", newline="\n")
    assert any("numpy" in p for p in S.source_problems(copy))


def test_a_test_line_is_found_in_the_real_report():
    from akosmd_risk.cards.render import _test_line
    assert _test_line(S.section(TEXT, "Diabetes")).startswith("12 test index dates of 10 members")
    real = (S.ROOT / S.REPORT_7C).read_text(encoding="utf-8")
    assert "test index dates of" in _test_line(S.section(real, "Hypertension"))

