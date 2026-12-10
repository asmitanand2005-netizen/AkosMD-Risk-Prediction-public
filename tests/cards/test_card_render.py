"""Step 8c: the model cards (src/akosmd_risk/cards/render.py; design section 8, K9; guide Appendix B). A card only
assembles: the test-side tables are the reports' own, the template carries no result, and a card that no longer
matches its sources fails here."""
import dataclasses
import re

import joblib
import pandas as pd
import pytest

from akosmd_risk.cards import sources as S
from akosmd_risk.cards.plots import binned
from akosmd_risk.cards.render import Computed, curve_note, load_inputs, model_features, render_card
from akosmd_risk.explain.groups import group_of, settings

APPENDIX_B = ["Model name and version", "Intended use", "Out-of-scope uses", "Target and horizon", "Training data",
              "Features", "Model", "Performance", "Subgroup performance", "Robustness", "Limitations",
              "Ethical considerations", "Monitoring", "Regulatory status", "Change history"]
TASKS = ("diabetes", "hypertension")


def _frozen():
    import yaml
    return yaml.safe_load((S.ROOT / S.FROZEN).read_text(encoding="utf-8"))


@pytest.mark.locked_env
@pytest.mark.parametrize("task", TASKS)
def test_the_settings_give_the_saved_models_features(task):
    """A saved model loads only with the locked library versions, so this one test reads it."""
    saved = joblib.load(S.ROOT / "data" / "models" / f"{task}_logistic_regression.joblib")
    assert model_features(task, _frozen()["tasks"][task]["main"]["set"]) == [
        c for c in saved["columns"] if not c.endswith("_missing")]


def fake_computed(task):
    """Development-row summaries with made-up numbers (the real ones need the data); the features are the main
    model's own, from the settings, so the card's feature list is real."""
    features = model_features(task, _frozen()["tasks"][task]["main"]["set"])
    imp = pd.Series([0.5 / (i + 1) for i in range(len(features))], index=features)
    v = pd.Series([0.0, 1.0, 1.0, None])
    groups = settings()["groups"]
    return Computed(features=features, importance=imp, groups=pd.Series({"Group A": 0.7}),
                    group_of={f: group_of(f, groups) for f in features},
                    dependence={features[0]: binned(v, pd.Series([-1.0, 1.0, 1.0, 0.2]))},
                    plots={"summary": "figures/x_summary.png", features[0]: "figures/x_first.png"},
                    curves={features[0]: "Declared direction: higher. Not a spline feature, so no curve is read."})


@pytest.fixture(scope="module", params=TASKS)
def built(request):
    task = request.param
    x = load_inputs(task, fake_computed(task))
    return task, x, render_card(x)


def test_every_appendix_b_section_is_there_in_order(built):
    _, _, card = built
    found = re.findall(r"^## (.+)$", card, re.M)
    assert [h for h in found if h in APPENDIX_B] == APPENDIX_B


def test_test_side_tables_are_the_reports_own(built):
    task, x, card = built
    main7 = S.before(S.section(x.report_7c, task.capitalize()), "### The secondary model")
    for heading in ("Guide 15.8, the results row", "Thresholds", "Calibration by tenths of risk", "Subgroups (J8)"):
        assert S.as_markdown(S.first_table(S.section(main7, heading))) in card
    for line in S.first_table(S.section(x.report_7d, "2. Stress tests (J9; guide 16.5)")).itertuples():
        assert (f"| {line.Task} | {line.Model} | {line.Test} |" in card) == (line.Task == task)


def test_settings_come_from_the_frozen_record_and_the_label_settings(built):
    from akosmd_risk.labels.hypertension import WINDOW_DAYS
    from akosmd_risk.labels.lists import settings as label_settings
    task, x, card = built
    main = x.frozen["tasks"][task]["main"]
    assert f"| Operating threshold | {main['operating_threshold']:.4f}:" in card
    assert f"{x.frozen['tasks'][task]['rows']:,} index dates of {x.frozen['tasks'][task]['members']:,} members" in card
    horizon = {"diabetes": label_settings()["diabetes"]["window_days"], "hypertension": WINDOW_DAYS}[task]
    assert f"within {horizon} days" in card.splitlines()[0]


def test_the_example_says_which_dates_are_utc(built):
    _, _, card = built
    example = S.section(card, "One explanation as a clinician would see it")
    assert "(a UTC date; the measurement dates below are Indian days)" in example


def test_the_card_lists_its_sources(built):
    _, _, card = built
    listed = S.first_table(S.section(card, "Sources"))
    assert [(f.strip("`"), h) for f, h in zip(listed["File"], listed["sha256"])] == S.fingerprints()


def test_a_failed_criterion_is_listed_as_a_limitation(built):
    task, x, _ = built
    crit = S.section(S.section(x.report_7c, task.capitalize()), "The pass criteria of the signed plan (J7)")
    row = next(r for r in crit.splitlines() if r.startswith("| Observed over expected |"))
    assert row.endswith("| yes |")
    report = x.report_7c.replace(row, row.removesuffix("| yes |") + "| no |", 1)
    card = render_card(dataclasses.replace(x, report_7c=report))
    assert "- Pass criterion not met: Observed over expected" in card


def test_the_template_mismatch_causes_must_match_the_report(built):
    task, x, _ = built
    t = {**x.template, "tasks": {**x.template["tasks"], task: {**x.template["tasks"][task],
                                                               "mismatch_causes": {"some unit": "a cause"}}}}
    with pytest.raises(ValueError, match="mismatch causes"):
        render_card(dataclasses.replace(x, template=t))


def _words(value):
    """Every string in the template, wherever it sits."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _words(v)
    elif isinstance(value, list):
        for v in value:
            yield from _words(v)


# Numbers the template may hold: placeholders, references (sections, guide parts, decisions, steps, rules, files),
# dates, names ("Type 2", "HbA1c", the Medical Devices Rules 2017, version 1) and the guide's "5 to 10 users".
ALLOWED = [r"\{[a-z_0-9]+\}", r"section \d+(\.\d+)*", r"guide \d+(\.\d+)*", r"\bD\d+(\([a-z]\))?",
           r"step \d[a-z]", r"[Rr]ule \d", r"phase\d_\w+\.md", r"frozen_rebuild_8\.yaml",
           r"\d{1,2} [A-Z][a-z]{2} \d{4}", r"[Tt]ype 2", r"t2dm", r"(?i:hba1c)", r"Rules 2017", r"5 to 10 users", r"[Vv]ersion \d"]
BP_THRESHOLDS = ["135", "85", "140", "90"]   # literals in the label code, checked against it below


def test_the_template_carries_no_typed_number():
    """Every number in the template is a placeholder filled from the label settings, a reference or a date; the home
    and kiosk BP thresholds, literals in the label code, are checked against that code."""
    import yaml
    t = yaml.safe_load((S.ROOT / "configs" / "model_cards.yaml").read_text(encoding="utf-8"))
    for key, value in t.items():
        if key in ("version", "change_history"):
            continue
        for text in _words(value):
            left = text
            for pattern in ALLOWED:
                left = re.sub(pattern, "", left)
            if text in (t["tasks"]["hypertension"]["target"], t["tasks"]["hypertension"]["index_date"]):
                left = re.sub(r"\b(" + "|".join(BP_THRESHOLDS) + r")\b", "", left)
            assert not re.search(r"\d", left), text
    code = (S.ROOT / "src" / "akosmd_risk" / "labels" / "hypertension.py").read_text(encoding="utf-8")
    assert '(stats["sbp"] >= 135) | (stats["dbp"] >= 85)' in code
    assert '(means["sbp"] >= 140) | (means["dbp"] >= 90)' in code
    assert 'r["high"] = (r["sbp"] >= 140) | (r["dbp"] >= 90)' in (
        S.ROOT / "src" / "akosmd_risk" / "labels" / "bp.py").read_text(encoding="utf-8")


def test_the_placeholders_are_filled_from_the_settings(built):
    from akosmd_risk.labels.lists import settings as label_settings
    task, x, card = built
    d = label_settings()["diabetes"]
    assert "{" not in S.section(card, "Target and horizon") and "{" not in S.section(card, "Out-of-scope uses")
    if task == "diabetes":
        assert f"at most {d['pair_max_gap_days']} days apart" in card
        assert f"in the last {d['diabetic_lookback_days']} days" in card
    assert f"Members under {label_settings()['min_age_years']}" in card


def _sections(card: str) -> dict:
    parts = re.split(r"^## ", card, flags=re.M)
    return {p.split("\n", 1)[0]: p for p in parts[1:]}


@pytest.mark.parametrize("task", TASKS)
def test_the_committed_card_matches_its_sources(task):
    """Rerun scripts/make_model_cards.py when this fails: a source changed after the card was written, or the card
    was edited by hand. Every section but Explanations (the one built from development rows, which this test does
    not have) must be exactly what the sources give today."""
    card = (S.ROOT / "docs" / f"model_card_{task}.md").read_text(encoding="utf-8")
    listed = S.first_table(S.section(card, "Sources"))
    assert [(f.strip("`"), h) for f, h in zip(listed["File"], listed["sha256"])] == S.fingerprints()
    committed = _sections(card)
    fresh = _sections(render_card(load_inputs(task, fake_computed(task))))
    assert committed.keys() == fresh.keys()
    for name in committed:
        if name != "Explanations":
            assert committed[name] == fresh[name], name
    for path in re.findall(r"\]\((figures/[^)]+\.png)\)", card):
        assert (S.ROOT / "docs" / path).exists(), path


def test_every_card_figure_is_used():
    used = {p for task in TASKS for p in re.findall(r"\]\((figures/[^)]+\.png)\)",
                                                     (S.ROOT / "docs" / f"model_card_{task}.md").read_text(encoding="utf-8"))}
    on_disk = {f"figures/{p.name}" for p in (S.ROOT / "docs" / "figures").glob("model_card_*.png")}
    assert on_disk == used


def test_the_curve_note_says_when_a_curve_exceeds_the_flag_share():
    note = curve_note("higher", 0.44, True, "Blood sugar", 0.25, [5, 95])
    assert "share of 0.44 (more than the flag share)" in note and "only with its family, Blood sugar" in note
    assert "between percentiles 5 and 95" in note.lower()
    assert "more than" not in curve_note("higher", 0.25, True, None, 0.25, [5, 95])
    assert "judged alone" in curve_note("higher", 0.1, True, None, 0.25, [5, 95])
    assert curve_note("none", None, False, None, 0.25, [5, 95]).endswith("Not a spline feature, so no curve is read.")
    assert curve_note("ambiguous", None, True, None, 0.25, [5, 95]).endswith("no direction to read the curve against.")
