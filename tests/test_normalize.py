"""Phase 3: name cleaning, combination splitting and DDInter matching."""

import glob

import pytest

from rxreader import config
from rxreader.normalize import (
    SYNONYMS,
    DDInterIndex,
    clean,
    normalize_name,
    split_generic,
    strip_salts,
)

TOY_DDINTER = [
    "Acetaminophen", "Cetirizine", "Fexofenadine", "Azithromycin", "Montelukast",
    "Ketoconazole", "Ketoconazole (topical)", "Esomeprazole", "Vitamin E", "Ascorbic acid",
    "Inulin", "Insulin lispro", "Interferon alfa-2b", "Calcium carbonate", "Magnesium hydroxide",
    "Cefuroxime", "Levamlodipine", "Conjugated estrogens",
]


@pytest.fixture(scope="module")
def toy():
    return DDInterIndex([n.lower() for n in TOY_DDINTER])


def test_clean_drops_notes_and_fixes_spelling():
    assert clean("Ulipristal Acetate [for emergency contraception]") == "ulipristal acetate"
    assert clean("Ketoconazole (Shampoo)") == "ketoconazole"
    assert clean("Magnesium Sulphate") == "magnesium sulfate"
    assert clean("St. John’s Wort") == "st johns wort"
    assert clean(None) == ""


def test_strip_salts_keeps_at_least_one_word():
    assert strip_salts("cetirizine hydrochloride") == "cetirizine"
    assert strip_salts("pantoprazole sodium sesquihydrate") == "pantoprazole"
    assert strip_salts("zinc sulfate") == "zinc sulfate"


def test_normalize_name_applies_synonyms():
    assert normalize_name("Paracetamol") == "acetaminophen"
    assert normalize_name("Pethidine Hydrochloride") == "meperidine"


def test_split_generic():
    assert split_generic("Paracetamol + Caffeine") == ["paracetamol", "caffeine"]
    assert split_generic("Calcium Carbonate [Elemental source] + Vitamin D3") == [
        "calcium carbonate", "vitamin d3"]
    assert split_generic("") == []
    assert split_generic(None) == []


@pytest.mark.parametrize("name, expected, method", [
    ("Ketoconazole", "ketoconazole", "exact"),
    ("Ketoconazole (Cream)", "ketoconazole", "exact"),
    ("Paracetamol", "acetaminophen", "normalized"),
    ("Cetirizine Hydrochloride", "cetirizine", "normalized"),
    ("Azithromycin Dihydrate", "azithromycin", "normalized"),
    ("Montelukast Sodium", "montelukast", "normalized"),
    ("Cefuroxime Axetil", "cefuroxime", "normalized"),
    ("Calcium Carbonate", "calcium carbonate", "exact"),
    ("S-Amlodipine Besilate", "levamlodipine", "normalized"),
    ("Insulin Lispro Protamine", "insulin lispro", "normalized"),
    ("Conjugated Estrogen", "conjugated estrogens", "fuzzy"),
])
def test_match(toy, name, expected, method):
    m = toy.match(name)
    assert m.ddinter_name == expected
    assert m.method == method


@pytest.mark.parametrize("name", [
    "Vitamine C",            # must not become vitamin E
    "Insulin Aspart",        # must not become inulin
    "Interferon alfa-2c",    # must not become alfa-2b
    "Domperidone Maleate",   # not in DDInter at all
])
def test_unsafe_near_misses_are_rejected(toy, name):
    m = toy.match(name)
    assert m.ddinter_name not in {"vitamin e", "inulin", "interferon alfa-2b"}
    if name != "Vitamine C":
        assert m.method == "none"


def test_vitamine_c_maps_to_ascorbic_acid(toy):
    assert toy.match("Vitamine C").ddinter_name == "ascorbic acid"


ddinter_files = glob.glob(str(config.DDINTER_DIR / "*.csv"))


@pytest.mark.skipif(not ddinter_files, reason="DDInter not downloaded")
def test_every_synonym_is_needed_and_valid():
    import pandas as pd

    dd = pd.concat([pd.read_csv(f) for f in ddinter_files])
    index = DDInterIndex(pd.concat([dd.Drug_A, dd.Drug_B]).str.lower().tolist())
    for src, tgt in SYNONYMS.items():
        assert clean(src) not in index.by_base, f"{src!r} is already in DDInter"
        assert clean(tgt) in index.by_base, f"{tgt!r} is not in DDInter"


@pytest.mark.skipif(not ddinter_files, reason="DDInter not downloaded")
def test_handwriting_generics_all_match():
    import pandas as pd

    dd = pd.concat([pd.read_csv(f) for f in ddinter_files])
    index = DDInterIndex(pd.concat([dd.Drug_A, dd.Drug_B]).str.lower().tolist())
    generics = [
        "Azithromycin Dihydrate", "Baclofen", "Cetirizine Hydrochloride", "Clonazepam",
        "Esomeprazole", "Fexofenadine Hydrochloride", "Fluconazole", "Ketoconazole (Cream)",
        "Metronidazole", "Montelukast Sodium", "Paracetamol",
    ]
    missing = [g for g in generics if index.match(g).ddinter_name is None]
    assert not missing
