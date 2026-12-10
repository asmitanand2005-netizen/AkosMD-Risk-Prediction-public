"""The signed-off code, text and drug lists of design section 2.1, and the settings of
configs/labels.yaml, applied to canonical rows."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "labels.yaml"
TEXTS = ROOT / "configs" / "label_texts.yaml"


@lru_cache(maxsize=None)
def settings(path: Path = CONFIG) -> dict:
    s = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    tz = s["timezone"]
    s["extract"] = pd.Timestamp(s["extract_date"], tz=tz).tz_convert("UTC")
    s["start"] = pd.Timestamp(s["data_start"], tz=tz).tz_convert("UTC")
    return s


@dataclass(frozen=True)
class GroupRule:
    """One text group of configs/label_texts.yaml, compiled."""
    patterns: list
    item_blocks: list        # each blocks only the item it matches
    sentence_blocks: list    # each matched on the sentence; its matched words are blanked out (22 Oct 2026)
    carry_from: re.Pattern | None = None
    carry_to: re.Pattern | None = None
    carry_not_to: re.Pattern | None = None


@dataclass(frozen=True)
class TextRules:
    groups: dict
    sentences: re.Pattern
    items: re.Pattern
    dots: re.Pattern
    answers: re.Pattern


@lru_cache(maxsize=None)
def text_rules(path: Path = TEXTS) -> TextRules:
    """The groups of configs/label_texts.yaml compiled, with the shared words filled in."""
    t = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    def fill(p: str) -> re.Pattern:
        for _ in range(len(t["words"]) + 1):         # a word may be built from other words ({disease} from {dm})
            before = p
            for word, pattern in t["words"].items():
                p = p.replace("{" + word + "}", pattern)
            if p == before:
                return re.compile(p)
        raise ValueError("a word in configs/label_texts.yaml refers to itself")

    blocks = {name: fill(p) for name, p in t["blocks"].items()}
    on_sentence = set(t["sentence_blocks"])
    groups = {}
    for group, patterns in t["groups"].items():
        names = t["group_blocks"][group]
        carry = t.get("carry", {}).get(group)
        groups[group] = GroupRule(patterns=[fill(p) for p in patterns],
                                  item_blocks=[blocks[b] for b in names if b not in on_sentence],
                                  sentence_blocks=[blocks[b] for b in names if b in on_sentence],
                                  carry_from=fill(carry["from"]) if carry else None,
                                  carry_to=fill(carry["to"]) if carry else None,
                                  carry_not_to=fill(carry["not_to"]) if carry and carry.get("not_to") else None)
    return TextRules(groups=groups, sentences=re.compile(t["sentence_separators"]),
                     items=re.compile(t["item_separators"]), dots=re.compile(t["abbreviation_dots"]),
                     answers=fill(t["template_answers"]))


def _items(sentence: str, separator: re.Pattern) -> list[tuple[int, int]]:
    """The (start, end) of each comma item of a sentence."""
    cuts = [m.start() for m in separator.finditer(sentence)]
    starts = [0] + [c + 1 for c in cuts]
    ends = cuts + [len(sentence)]
    return list(zip(starts, ends))


def _spans(pattern: re.Pattern, sentence: str) -> list[tuple[int, int]]:
    """The (start, end) of every match of the pattern. Every start position is tried, so a match that begins
    inside an earlier match is not missed."""
    spans, pos = [], 0
    while (m := pattern.search(sentence, pos)) is not None:
        spans.append((m.start(), m.end()))
        pos = m.start() + 1
    return spans


def _blank(sentence: str, spans: list[tuple[int, int]]) -> str:
    """The sentence with the characters of the spans turned into spaces. Its length is unchanged, so the items
    cut from the original sentence still line up."""
    chars = list(sentence)
    for a, b in spans:
        chars[a:b] = " " * (b - a)
    return "".join(chars)


def _sentence_groups(sentence: str, rules: TextRules) -> set[str]:
    items = _items(sentence, rules.items)
    texts = [sentence[a:b] for a, b in items]
    found = set()
    for group, rule in rules.groups.items():
        spans = [s for b in rule.sentence_blocks for s in _spans(b, sentence)]
        kept = _blank(sentence, spans)                               # the negated words blanked out
        reads = [kept[a:b] for a, b in items]
        touched = {i for i, (a, b) in enumerate(items) for s, e in spans if a < e and s < b}
        blocked = {i for i, item in enumerate(texts) if any(b.search(item) for b in rule.item_blocks)}
        free = [i for i in range(len(items)) if i not in blocked and reads[i].strip()]
        if any(p.search(reads[i]) for i in free for p in rule.patterns):
            found.add(group)
        elif rule.carry_from is not None:
            for i in free:
                if not rule.carry_from.search(texts[i]):
                    continue
                for j in range(i + 1, len(items)):   # walk forward until the first blocked item or item this group's own negation touched
                    if j in blocked or j in touched:
                        break
                    if rule.carry_to.search(reads[j]) and not (rule.carry_not_to and rule.carry_not_to.search(reads[j])):
                        found.add(group)
                        break
    return found


SPACES = re.compile(r"[^\S\n]+")


def _close_up(m: re.Match) -> str:
    """A dotted abbreviation closed up: "d.m" -> "dm"; a final dot becomes a comma ("k.c.o. dm" -> "kco, dm"),
    since it may end the abbreviation or the sentence, and a comma is the cautious middle."""
    run = m.group(0)
    return run.replace(".", "") + ("," if run.endswith(".") else "")


def text_groups(text) -> set[str]:
    """The text groups a diagnosis text belongs to (configs/label_texts.yaml): per sentence, a group's
    pattern matches an item that none of the group's blocks blocks, or a carry word reaches such an item."""
    if not isinstance(text, str):
        return set()
    rules = text_rules()
    low = SPACES.sub(" ", text.lower())                 # runs of spaces and tabs (not new lines) become one space
    low = rules.dots.sub(_close_up, low)
    low = rules.answers.sub(r"\1,", low)               # "htn: no dm: yes" -> "htn: no, dm: yes"
    found = set()
    for sentence in rules.sentences.split(low):
        if sentence.strip():
            found |= _sentence_groups(sentence, rules)
    return found


def code_in(icd10: pd.Series, entry: dict) -> np.ndarray:
    """Whether each ICD-10 code is on a list of 2.1 (`prefix` entries match the start, `exact` the whole code)."""
    codes = icd10.fillna("").astype(str)
    hit = pd.Series(False, index=codes.index)
    if entry.get("prefix"):
        hit = codes.str.startswith(tuple(entry["prefix"]))
    if entry.get("exact"):
        hit = hit | codes.isin(entry["exact"])
    return (hit & codes.ne("")).to_numpy()


def atc_in(atc: pd.Series, prefixes: list[str]) -> np.ndarray:
    return atc.fillna("").astype(str).str.startswith(tuple(prefixes)).to_numpy() & atc.notna().to_numpy()


def diagnosis_flags(diagnoses: pd.DataFrame) -> pd.DataFrame:
    """One row per diagnosis row, with the 2.1 code and text roles the diabetes and hypertension rules need."""
    codes = settings()["diagnosis_codes"]
    groups = diagnoses["dx_text"].map({t: text_groups(t) for t in diagnoses["dx_text"].dropna().unique()})
    groups = groups.map(lambda g: g if isinstance(g, set) else set())

    def has(group):
        return groups.map(lambda found: group in found).to_numpy(dtype=bool)

    icd = diagnoses["icd10"]
    return diagnoses.assign(
        dm_exclude=code_in(icd, codes["diabetes_exclude"]) | has("dm_known") | has("dm_mention"),  # 3.2 item 1
        dm_rule3=code_in(icd, codes["diabetes_rule3"]),                                            # 3.3 rule 3
        dm_type1=code_in(icd, codes["diabetes_type1"]) | has("dm_type1"),
        dm_recent_other=code_in(icd, codes["diabetes_gestational"]) | has("dm_gestational") | has("dm_steroid"),
        dm_known_text=has("dm_known"),
        dm_any=code_in(icd, codes["diabetes_any"]) | has("dm_known") | has("dm_mention") | has("dm_type1")
        | has("dm_gestational") | has("dm_steroid"),
        htn_known=has("htn_known"),
    )


def dispensing_lines(prescriptions: pd.DataFrame) -> pd.DataFrame:
    """Pharmacy order lines (a combination brand is one dispensing; DECISIONS.md, 13 Oct 2026), each
    with whether any component is glucose-lowering (A10) or in the rule-4 classes (D6)."""
    drugs = settings()["drugs"]
    rx = prescriptions[prescriptions["rx_source"] == "pharmacy_order"]
    rx = rx.assign(a10=atc_in(rx["atc"], drugs["rule3_confirm_atc"]), rule4=atc_in(rx["atc"], drugs["rule4_atc"]))
    return (rx.groupby(["member_id", "rx_line_id"], as_index=False)
              .agg(event_time=("event_time", "min"), available_time=("available_time", "min"),
                   a10=("a10", "any"), rule4=("rule4", "any")))


def diabetes_exclusion_rows(prescriptions: pd.DataFrame) -> pd.Series:
    """3.2 item 2: any A10 row, dispensed or prescribed, or any diabetes supply (strips, lancets)."""
    drugs = settings()["drugs"]
    return pd.Series(atc_in(prescriptions["atc"], drugs["diabetes_exclude_atc"])
                     | prescriptions["product_type"].isin(drugs["diabetes_exclude_product_types"]).to_numpy(),
                     index=prescriptions.index)
