"""Step 8b: plain-language reason texts for a member's top factors (design section 5; K5, approved by the user on
3 Nov 2026; guide 17.3 and 17.6).

Each group has a template in `configs/explanations.yaml` (`reason_texts`): its parts in order, each
[feature, words, format, shown when missing]. A part whose feature is not in the model is left out. A missing value
shows the part's fourth item when it has one ("not measured" and "not recorded" follow the words; a text
such as "no home readings" replaces the part), and is left out otherwise (a
missing slope would only add clutter), never as the median the model filled in. Format "flag" shows the words only
when the flag is 1; "choice:<for 1>|<for 0>" shows one of two words (so women see "female", not nothing). A part
whose words are "/" joins the previous value ("BP 128/82 mmHg"). When none of the group's parts was measured, the
group's `when_none` text is shown ("no home readings in the last 30 days"): the factor then comes from the absence.
The sentence never implies cause: a factor is "associated with a higher (or lower) predicted risk", not "due to".
Step 8c adds each main value's measurement date (`dates`, from explain/dates.py) after the whole value, so a joined
BP reads "last kiosk BP 128/82 mmHg on 12 Aug 2026" (not in brackets: the group's details already are);
a missing value has no date.
"""
from __future__ import annotations

import pandas as pd

LEAD = {"raises": "associated with a higher predicted risk", "lowers": "associated with a lower predicted risk"}


def _is_missing(value) -> bool:
    return value is None or bool(pd.isna(value))


def _number(fmt: str, value) -> str:
    """A value in its format, with no negative zero: a small negative change that rounds to zero ("-0 mg/dL per
    year") is shown as zero ("+0 mg/dL per year")."""
    text = fmt.format(value)
    return fmt.format(0.0) if text == fmt.format(-0.0) else text


def _part(words: str, fmt: str, value) -> str | None:
    """One measured part as text; None when it shows nothing (an unset flag)."""
    if fmt == "flag":
        return words if value == 1 else None
    if fmt.startswith("nonzero:"):          # a count that adds nothing when it is 0 ("0 sessions; no readings")
        return None if value == 0 else f"{words} {fmt.removeprefix('nonzero:').format(value)}"
    if fmt.startswith("choice:"):
        yes, no = fmt.removeprefix("choice:").split("|")
        return " ".join(w for w in (words, yes if value == 1 else no) if w)
    return f"{words} {_number(fmt, value)}" if words else _number(fmt, value)


def describe(group: str, values: pd.Series, templates: dict, in_model: set, when_none: dict | None = None,
             dates: dict | None = None, because: dict | None = None) -> str:
    """The details of one group for one member: its parts, in order, joined with semicolons. `dates` maps a
    feature to its measurement date as text ("12 Aug 2026"), shown as "on <date>" after that part's value.
    `because` maps a feature to {feature, text}: when both are missing, that text says why ("not computed (sex not
    recorded)") instead of the part's own missing text."""
    pieces: list[str] = []
    dated: dict[int, str] = {}                # piece position -> its date
    parts = [p for p in templates.get(group, []) if p[0] in in_model]
    measured_any = any(not _is_missing(values.get(p[0])) for p in parts if p[1] != "/")
    if parts and not measured_any and when_none and group in when_none:
        return when_none[group]
    for feature, words, fmt, *missing_text in parts:
        value = values.get(feature)
        if words == "/":
            if pieces and not _is_missing(value) and pieces[-1][-1].isdigit():
                pieces[-1] = pieces[-1] + "/" + _number(fmt, value)
            continue
        if _is_missing(value):
            if missing_text:
                t = missing_text[0]       # "not measured" follows the words; "no home readings" stands alone
                why = (because or {}).get(feature)
                if why and _is_missing(values.get(why["feature"])):
                    t = why["text"]
                pieces.append(f"{words} {t}" if words and t.startswith("not ") else t)
            continue
        text = _part(words, fmt, value)
        if text:
            pieces.append(text)
            if dates and dates.get(feature):
                dated[len(pieces) - 1] = dates[feature]
    return "; ".join(f"{p} on {dated[i]}" if i in dated else p for i, p in enumerate(pieces))


def reason_text(group: str, direction: str, values: pd.Series, templates: dict, in_model: set,
                when_none: dict | None = None, dates: dict | None = None, because: dict | None = None) -> str:
    """One factor as a sentence: "<Group> (<details>): associated with a higher predicted risk." """
    details = describe(group, values, templates, in_model, when_none, dates, because)
    return f"{group} ({details}): {LEAD[direction]}." if details else f"{group}: {LEAD[direction]}."
