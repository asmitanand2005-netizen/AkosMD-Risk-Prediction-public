"""The negation-reach PR (22 Oct 2026): plant bugs in the diagnosis-text reader and check the text tests catch
every one (tests/labels/test_texts.py). The runner is scripts/plant_leakage_bugs.py's.

Usage:  python scripts/plant_text_bugs.py [--only name1,name2] [--jobs 4]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plant_leakage_bugs import main   # noqa: E402

L = "src/akosmd_risk/labels/lists.py"
T = "configs/label_texts.yaml"

BUGS = {
    "negation crosses a comma again (option A)": (
        T, "\\band\\b|\\bnor\\b)))[^.;,\\n]){0,15}?{dm}'", "\\band\\b|\\bnor\\b)))[^.;\\n]){0,15}?{dm}'"),
    "a negation blocks its whole item": (
        L, "        free = [i for i in range(len(items)) if i not in blocked and reads[i].strip()]",
        "        blocked |= touched\n        free = [i for i in range(len(items)) if i not in blocked and reads[i].strip()]"),
    "no history words before the window": (T, "  filler: '[^\\S\\n]+(h/o|hx|history|past|previous|prior|of|known|k/c/o|kco|any|significant|evidence|a|case|for)\\b'",
                                           "  filler: '[^\\S\\n]+(h/o|hx)\\b'"),
    "history words cross a new line": (T, "  filler: '[^\\S\\n]+(h/o", "  filler: '\\s+(h/o"),
    "the window passes the stop words": (
        T, "((?!\\bbut\\b|\\bfor\\b|\\bk/c/o\\b|\\bkco\\b|\\bknown\\b|{htn}(?!(\\s+mellitus)?\\s*(/|&|\\bor\\b|\\band\\b|\\bnor\\b)))[^.;,\\n]){0,15}?{dm}'",
        "([^.;,\\n]){0,15}?{dm}'"),
    "template answers not split": (L, '    low = rules.answers.sub(r"\\1,", low)', "    pass"),
    "template answers split before any word": (T, "(?=\\s+(?!{dm}\\s+{htn}|{htn}\\s+{dm})[a-z][a-z0-9/ ]{0,20}:)'", "(?=\\s+[a-z])'"),
    "template label may be two diseases": (T, "(?=\\s+(?!{dm}\\s+{htn}|{htn}\\s+{dm})[a-z]", "(?=\\s+[a-z]"),
    "a decimal point ends the sentence": (T, "sentence_separators: '[;]|(?<!\\d)\\.|\\.(?!\\d)'", "sentence_separators: '[.;]'"),
    "no negative history lists": (T, "sentence_blocks: [negation_dm, negation_htn, negated_list, secondary_htn]",
                                   "sentence_blocks: [negation_dm, negation_htn, secondary_htn]"),
    "a two-item No list is a pure list": (T, "[^\\S\\n]*{disease}){2,}(", "[^\\S\\n]*{disease}){1,}("),
    "a history list continues into any item": (T, "(,[^\\S\\n]*{disease_item}[^\\S\\n]*(?=[.;,\\n]|$){not_described})*",
                                               "(,[^.;,\\n]*)*"),
    "a history list continues from any first item": (T, "[^.;,\\n]){0,60}?{disease}((?!", "[^.;,\\n]){0,60}?((?!"),
    "a list item before its describing item is negated": (T, "(?=[.;,\\n]|$){not_described})*", "(?=[.;,\\n]|$))*"),
    "a No list item before its describing item is negated": (T, "(?=[.;,\\n]|$){not_described}'", "(?=[.;,\\n]|$)'"),
    "a list stops only at but or for": (T, "\\b(but|for|except|besides|however|only)\\b|\\bother[^\\S\\n]+than\\b|\\bapart[^\\S\\n]+from\\b)'",
                                        "\\b(but|for)\\b)'"),
    "no any or known before the history word": (T, "([^\\S\\n]+(any|known|past|", "([^\\S\\n]+(past|"),
    "Nil k/c/o starts no list": (T, "|\\b(no|not|nil)[^\\S\\n]+(a[^", "|\\b(no|not)[^\\S\\n]+(a[^"),
    "a No list joins items only by commas": (T, "([^\\S\\n]*(,[^\\S\\n]*((or|and|nor)\\b)?|/|&|\\bor\\b|\\band\\b|\\bnor\\b)[^\\S\\n]*{disease}){2,}",
                                            "([^\\S\\n]*(,)[^\\S\\n]*{disease}){2,}"),
    "a No list may not end with etc": (T, "([^\\S\\n]*,?[^\\S\\n]*\\betc\\b)?", ""),
    "the first list item is read without a bound": (T, "[^.;,\\n]){0,60}?{disease}", "[^.;,\\n])*?{disease}"),
    "a list crosses a new line": (T, "\\b(no|nil|denies|without)[^\\S\\n]+{disease}", "\\b(no|nil|denies|without)\\s+{disease}"),
    "carry passes a negated item": (L, "                    if j in blocked or j in touched:", "                    if j in blocked:"),
}

if __name__ == "__main__":
    main(bugs=BUGS, tests="tests/labels/test_texts.py")
