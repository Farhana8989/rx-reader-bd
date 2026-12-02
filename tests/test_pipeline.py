"""Phase 9: detection, interaction safety set and the full pipeline on a synthetic page."""

import pandas as pd
import pytest

from rxreader import config
from rxreader.detect import detect_words
from rxreader.preprocess import estimate_skew, preprocess
from rxreader.types import OcrGuess as G

have_fonts = bool(list(config.FONTS_DIR.glob("*.ttf")))
have_data = (config.PROCESSED_DIR / "brands.parquet").exists() and bool(
    list(config.DDINTER_DIR.glob("*.csv")))


@pytest.mark.skipif(not have_fonts, reason="fonts not downloaded")
@pytest.mark.parametrize("seed", range(5))
def test_detects_every_word_in_reading_order(seed):
    from page_helpers import make_page

    lines = [["Napa", "Seclo", "Rivotril"], ["Clarin", "Simvas", "Ace"]]
    boxes = detect_words(preprocess(make_page(lines, seed=seed)))
    assert len(boxes) == 6
    tops = [b.y for b in boxes]
    assert max(tops[:3]) < min(tops[3:])           # first line before the second
    assert [b.x for b in boxes[:3]] == sorted(b.x for b in boxes[:3])


@pytest.mark.skipif(not have_fonts, reason="fonts not downloaded")
def test_deskew_straightens_the_page():
    from page_helpers import make_page

    page = make_page([["Napa", "Seclo", "Rivotril"]], tilt=4.0)
    assert abs(estimate_skew(preprocess(page))) < 1.0


@pytest.mark.skipif(not have_data, reason="DDInter not downloaded")
def test_all_known_dangerous_pairs_are_caught():
    from rxreader.interactions import InteractionIndex

    idx = InteractionIndex()
    pairs = pd.read_csv(config.EVAL_DIR / "dangerous_pairs.csv")
    assert len(pairs) == 20
    missed = [f"{r.drug_a} + {r.drug_b}" for r in pairs.itertuples()
              if not any(i.level == "Major" for i in idx.check([r.drug_a, r.drug_b])[0])]
    assert not missed, missed


@pytest.mark.skipif(not have_data, reason="DDInter not downloaded")
def test_missing_drug_is_unavailable_not_safe():
    from rxreader.interactions import InteractionIndex

    found, unavailable = InteractionIndex().check(["Domperidone Maleate", "Paracetamol"])
    assert "Domperidone Maleate" in unavailable


class ScriptedReader:
    """Stands in for TrOCR: returns realistic noisy top-k readings in reading order."""

    def __init__(self, script):
        self.script = list(script)

    def recognize_batch(self, crops):
        out, self.script = self.script[:len(crops)], self.script[len(crops):]
        return out


@pytest.mark.skipif(not (have_fonts and have_data), reason="data not downloaded")
def test_end_to_end_on_a_synthetic_prescription():
    from page_helpers import make_page
    from rxreader.pipeline import Pipeline, format_result

    page = make_page([["Maclar", "Simvatin", "Napa"], ["Domin", "tablet"]], seed=1)
    script = [
        [G("Maclor", .6), G("Maclar", .4)],      # clarithromycin
        [G("Sinvatin", .7), G("Simvatin", .3)],  # simvastatin
        [G("Napa", 1.0)],                         # paracetamol
        [G("Domin", .8), G("Domim", .2)],         # domperidone (not in DDInter)
        [G("tablet", 1.0)],                       # not a medicine
    ]
    p = Pipeline(recognizer=ScriptedReader(script))
    p.calibrator = None  # use the matcher's own rule; no fitted calibration in tests
    r = p.read(page)
    assert [w.brand for w in r.medicines] == ["Maclar", "Simvatin", "Napa", "Domin"]
    assert r.words[-1].status == "not_a_medicine"
    pairs = {(i.drug_a, i.drug_b, i.level) for i in r.interactions}
    assert ("clarithromycin", "simvastatin", "Major") in pairs
    assert any("domperidone" in d.lower() for d in r.interaction_data_unavailable)
    text = format_result(r)
    assert "MAJOR" in text and "not medical advice" in text


@pytest.mark.skipif(not (have_fonts and have_data), reason="data not downloaded")
def test_unsure_word_is_not_guessed_and_skips_interactions():
    from page_helpers import make_page
    from rxreader.pipeline import Pipeline

    page = make_page([["Maclar", "Simvatin"]], seed=2)
    script = [[G("Maclar", 1.0)], [G("Sxmvqtn", .5), G("Smvtn", .5)]]  # 2nd word unreadable
    p = Pipeline(recognizer=ScriptedReader(script))
    p.calibrator = None
    r = p.read(page)
    assert [w.brand for w in r.medicines] == ["Maclar"]
    assert not any(i.level == "Major" for i in r.interactions)  # no guessed simvastatin
