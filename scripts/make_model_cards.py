"""Step 8c: write the model cards, docs/model_card_diabetes.md and docs/model_card_hypertension.md, with their plots
in docs/figures/ (docs/design/phase8_explanations.md section 8, K9; guide 17.7 and Appendix B).

It refuses to write anything unless the sources check out (src/akosmd_risk/cards/sources.py). The development-row
summaries and plots use the committed models (configs/frozen_rebuild_8.yaml, as step 8b does); everything about the
test set is copied from the reports. Nothing is fitted or changed.

It also stops when the dependence plots whose curve slopes against its declaration over more than the flag share
are not exactly the template's `curve_artefacts` (each card states them as limitations, words the user approved).
After writing, it deletes card figures neither card refers to.

Usage:  python scripts/make_model_cards.py --cohorts <cohorts> --features <features> [--splits data/splits]
                                          [--out docs]
"""
import argparse
import re
import sys
from pathlib import Path

import joblib
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akosmd_risk.cards import plots as P                                          # noqa: E402
from akosmd_risk.cards import sources as S                                        # noqa: E402
from akosmd_risk.cards.render import Computed, load_inputs, model_features, render_card   # noqa: E402
from akosmd_risk.cards.render import curve_note                                   # noqa: E402
from akosmd_risk.explain import contributions as C                                # noqa: E402
from akosmd_risk.explain.check import against_share, units                        # noqa: E402
from akosmd_risk.explain.groups import group_of, grouped, settings               # noqa: E402
from akosmd_risk.models.data import development_rows                              # noqa: E402

TOP_DEPENDENCE = 4          # dependence plots for the main model's largest features (guide 17.1)


def _yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def compute(task: str, model_file: Path, platt: dict, args, figures: Path) -> tuple[Computed, list[str]]:
    """The development-row summaries and plots of the main model, and the dependence-plot features whose curve
    slopes against its declaration over more than the flag share."""
    dev = development_rows(task, args.splits, args.cohorts, args.features)
    saved = joblib.load(model_file)
    e = C.logistic(saved, dev).scaled(platt)
    if e.gap() > 1e-8:
        raise ValueError(f"{task}: the contributions do not add up to the model's log-odds ({e.gap():.1e})")
    s = settings()
    contrib = e.contributions
    imp = C.importance(contrib)
    groups = {n: group_of(n, s["groups"]) for n in contrib.columns}
    out = Computed(features=list(contrib.columns), importance=imp,
                   groups=C.importance(grouped(contrib, s["groups"])), group_of=groups)
    summary = figures / f"model_card_{task}_summary.png"
    P.summary_plot(imp, summary, f"{task}: main model, development rows")
    out.plots["summary"] = summary.relative_to(args.out).as_posix()     # links are relative to the card
    family_of = {m: unit for unit, members in units(list(contrib.columns), s["families"]).items()
                 if len(members) > 1 for m in members}                     # as the Phase 8 check judges them
    spline = set(saved["model"].named_steps["prep"].spline_cols_)
    above = []
    for n in imp.index[:TOP_DEPENDENCE]:
        expected = s["declarations"][task][n]["expected"]
        share = against_share(saved, dev, n, expected, s["range_percentiles"])
        out.curves[n] = curve_note(expected, share, n in spline, family_of.get(n), s["flag_share"],
                                   s["range_percentiles"])
        if share is not None and share > s["flag_share"]:
            above.append(n)
        bins = P.binned(dev[n], contrib[n])
        path = figures / f"model_card_{task}_{n}.png"
        P.dependence_plot(dev[n], contrib[n], bins, path, n)
        out.dependence[n], out.plots[n] = bins, path.relative_to(args.out).as_posix()
    return out, above


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--cohorts", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    args = ap.parse_args(argv)
    problems = S.source_problems()
    if problems:
        raise SystemExit("the sources do not check out: " + "; ".join(problems))
    frozen, rebuild = _yaml(S.FROZEN), _yaml("configs/frozen_rebuild_8.yaml")
    template = _yaml("configs/model_cards.yaml")
    cards = {}
    for task in frozen["tasks"]:
        main_model = rebuild["tasks"][task]["main"]
        computed, above = compute(task, ROOT / main_model["files"]["model"], main_model["platt"], args,
                                  args.out / "figures")
        if computed.features != model_features(task, frozen["tasks"][task]["main"]["set"]):
            raise SystemExit(f"{task}: the model's features are not those its settings give")
        listed = template["tasks"][task]["curve_artefacts"]
        if sorted(above) != sorted(listed):
            raise SystemExit(f"{task}: the curves above the flag share {sorted(above)} are not the template's "
                             f"curve_artefacts {sorted(listed)}; the limitation needs the user's reading first")
        cards[task] = render_card(load_inputs(task, computed))
    for task, text in cards.items():           # written only once both cards are built
        path = args.out / f"model_card_{task}.md"
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path}")
    used = {link for text in cards.values() for link in re.findall(r"\]\((figures/model_card_[^)]+\.png)\)", text)}
    for old in (args.out / "figures").glob("model_card_*.png"):
        if f"figures/{old.name}" not in used:
            old.unlink()
            print(f"deleted {old} (no card refers to it)")


if __name__ == "__main__":
    main()
