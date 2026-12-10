"""Drug classification and the drug dictionary."""
import pandas as pd
import pytest

from akosmd_risk import drugs, schema


@pytest.mark.parametrize("atc, expected", [
    ("A10BA02", "biguanide"),               # metformin
    ("A10BB12", "sulfonylurea"),            # glimepiride
    ("C09CA07", "arb"),                     # telmisartan
    ("C08CA01", "dihydropyridine_ccb"),     # amlodipine
    ("C07AB02", "beta_blocker"),            # metoprolol
    ("C03AA03", "thiazide"),                # hydrochlorothiazide
    ("C03BA11", "thiazide_like"),           # indapamide: its own class, not a thiazide
    ("H02AB06", "systemic_glucocorticoid"), # prednisolone tablets
    ("N05AH03", "antipsychotic"),           # olanzapine
    ("N05AX08", "antipsychotic"),           # risperidone: N05AX is still an antipsychotic
    ("N05AN01", "mood_stabiliser"),         # lithium: longer prefix N05AN beats N05A
    ("M01AE01", "nsaid"),                   # ibuprofen
    ("M01AX17", "nsaid"),                   # nimesulide: no longer prefix, falls back to M01A
    ("M01AX05", "other_antirheumatic"),     # glucosamine: longer prefix M01AX05 beats M01A
    ("C09DX04", "arni"),                    # sacubitril/valsartan
])
def test_classify(atc, expected):
    assert drugs.classify(atc) == expected


@pytest.mark.parametrize("atc", [
    "A10BD02",   # metformin + sulfonylurea combination: must be split, not classified
    "C09DB04",   # telmisartan + amlodipine combination
    "D07AA03",   # prednisolone cream: topical steroids do not raise glucose
    "S01BA04",   # prednisolone eye drops
    None,
])
def test_unclassified(atc):
    assert drugs.classify(atc) is None


# The matching logic itself, on a small made-up map, so these tests do not
# depend on what configs/atc_classes.csv happens to contain.
TOY_MAP = {"N05A": "antipsychotic", "N05AN": "mood_stabiliser", "N05AN01": "lithium_exact"}


@pytest.mark.parametrize("atc, expected", [
    ("N05AH03", "antipsychotic"),     # only the short prefix matches
    ("N05AN02", "mood_stabiliser"),   # two prefixes match; the longer wins
    ("N05AN01", "lithium_exact"),     # three match; the longest (exact code) wins
    ("N05", None),                    # shorter than every prefix
    ("X05AN01", None),                # no prefix matches
])
def test_longest_prefix_wins(monkeypatch, atc, expected):
    monkeypatch.setattr(drugs, "atc_classes", lambda: TOY_MAP)
    assert drugs.classify(atc) == expected


def test_prefix_order_does_not_matter(monkeypatch):
    reversed_map = dict(reversed(list(TOY_MAP.items())))
    monkeypatch.setattr(drugs, "atc_classes", lambda: reversed_map)
    assert drugs.classify("N05AN02") == "mood_stabiliser"


def test_atc_class_map_is_well_formed():
    table = pd.read_csv(drugs.ATC_CLASSES_PATH, dtype=str)
    assert table["atc_prefix"].is_unique
    assert table["atc_prefix"].str.fullmatch(schema.ATC_PATTERN).all()
    assert table["drug_class"].str.fullmatch(r"[a-z0-9_]+").all()
    assert table.notna().all().all()


def test_drug_dictionary_fits_the_schema():
    d = drugs.drug_dictionary()
    assert set(d["product_type"]) <= schema.PRODUCT_TYPES
    mapped = d["atc"].notna()
    assert d.loc[mapped, "atc"].str.fullmatch(schema.ATC_PATTERN).all()
    assert (d["molecule"].notna() == mapped).all(), "molecule and atc must both be set or both empty"
    assert mapped[d["product_type"] == "drug"].all(), "every drug needs an ATC code"
    assert (d.loc[d["strength_mg"].notna(), "strength_mg"] > 0).all()


def test_every_dictionary_drug_has_a_class():
    d = drugs.drug_dictionary()
    atcs = d["atc"].dropna()
    unclassified = sorted(a for a in atcs.unique() if drugs.classify(a) is None)
    assert unclassified == []


def test_combination_components_are_consistent():
    d = drugs.drug_dictionary()
    per_brand = d.groupby("brand_key").agg(brands=("brand", "nunique"), types=("product_type", "nunique"),
                                           molecules=("molecule", "nunique"), rows=("brand", "size"))
    assert (per_brand["brands"] == 1).all()
    assert (per_brand["types"] <= 1).all()
    # A brand listed on several rows is a combination: one row per distinct molecule.
    combos = per_brand[per_brand["rows"] > 1]
    assert (combos["molecules"] == combos["rows"]).all()
    assert {"GLYCOMET-GP 1", "TELMA-AM 40"} <= set(combos.index)
