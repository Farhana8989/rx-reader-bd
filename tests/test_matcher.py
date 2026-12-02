"""Phase 7: drug matcher on a small, fixed brand table."""

import pandas as pd
import pytest

from rxreader.matcher import Matcher, strip_noise
from rxreader.matcher_eval import corrupt
from rxreader.types import OcrGuess as G


@pytest.fixture(scope="module")
def m():
    brands = pd.DataFrame({
        "brand": ["Napa", "Napa Extra", "Napexa", "Rivotril", "Arotril", "Aceta", "Zithrin", "Seclo"],
        "generic": ["Paracetamol", "Paracetamol + Caffeine", "Naproxen", "Clonazepam", "Ramipril",
                    "Paracetamol", "Azithromycin", "Omeprazole"],
        "ingredients": [["paracetamol"], ["paracetamol", "caffeine"], ["naproxen"], ["clonazepam"],
                        ["ramipril"], ["paracetamol"], ["azithromycin"], ["omeprazole"]],
        "ddinter_names": [["acetaminophen"], ["acetaminophen", "caffeine"], ["naproxen"],
                          ["clonazepam"], ["ramipril"], ["acetaminophen"], ["azithromycin"],
                          ["omeprazole"]],
        "products": [40, 6, 3, 5, 2, 8, 6, 30],
    })
    return Matcher(brands)


def test_strip_noise():
    assert strip_noise("Tab. Napa 500mg") == "napa"
    assert strip_noise("Napa Extra", keep_suffixes=True) == "napa extra"
    assert strip_noise("Napa Extra") == "napa"


@pytest.mark.parametrize("guesses, brand", [
    ([G("Nap4", .6), G("Napa", .3)], "Napa"),
    ([G("Rivotnl", .7), G("Rivotril", .3)], "Rivotril"),
    ([G("Tab. Napa Extra 500mg", 1)], "Napa Extra"),
    ([G("napa extro", 1)], "Napa Extra"),
    ([G("Secl0", 1)], "Seclo"),
])
def test_corrects_ocr_errors(m, guesses, brand):
    assert m.match(guesses).brand == brand


@pytest.mark.parametrize("text", ["tablet", "xqzt", "500mg"])
def test_non_drug_words_return_none(m, text):
    assert m.match([G(text, 1.0)]) is None


def test_lower_beams_still_count(m):
    # top reading is wrong, but the 2nd and 3rd agree on the real brand
    best = m.match([G("Zitrom", .4), G("Zithrin", .35), G("Zithrin", .25)])
    assert best.brand == "Zithrin"


def test_ambiguous_reading_is_not_confident(m):
    best = m.match([G("Napxa", 1.0)])   # between Napa and Napexa
    assert best is not None and not best.confident


def test_corrupt_changes_but_keeps_length_close():
    import random
    rng = random.Random(1)
    w = corrupt("rivotril", 0.25, rng)
    assert w != "rivotril" and abs(len(w) - 8) <= 3
