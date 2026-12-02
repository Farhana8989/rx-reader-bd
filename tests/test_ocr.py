"""Phase 6: OCR metrics and data splits (no model needed)."""

import pytest

from rxreader import config
from rxreader.metrics import cer, norm, topk_accuracy, word_accuracy
from rxreader.ocr_data import clean_label


def test_norm_ignores_case_and_spaces():
    assert norm("  Napa   Extra ") == "napa extra"


def test_cer():
    assert cer(["napa"], ["napa"]) == 0
    assert cer(["napa"], ["napo"]) == pytest.approx(0.25)
    assert cer(["NAPA"], ["napa"]) == 0


def test_word_and_topk_accuracy():
    assert word_accuracy(["Napa", "Ace"], ["napa", "Aceta"]) == 0.5
    assert topk_accuracy([["Ace", "Aceta"], ["x"]], ["aceta", "napa"]) == 0.5


def test_clean_label():
    assert clean_label("  m-lucas  10 ") == "m-lucas 10"
    assert clean_label("??r??") is None
    assert clean_label("nan") is None


rx_ready = (config.RXHANDBD_DIR / "RxHandBD-ML" / "Train_Label.csv").exists()


@pytest.mark.skipif(not rx_ready, reason="datasets not downloaded")
def test_splits_do_not_leak():
    from rxreader.ocr_data import load_all

    df = load_all()
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        pa = set(df[(df.split == a) & df.path.notna()].path)
        pb = set(df[(df.split == b) & df.path.notna()].path)
        assert not pa & pb, f"{a}/{b} share images"
    assert df[df.split == "test"].unseen.sum() > 0
    assert not df.text.str.contains(r"\?").any()
