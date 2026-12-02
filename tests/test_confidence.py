"""Phase 8: calibration, threshold choice and the second-reader decision rule."""

import numpy as np
import pandas as pd
import pytest

from rxreader.confidence import Calibrator, choose_threshold, ece, fit, FEATURES
from rxreader.fallback import resolve
from rxreader.matcher import Matcher
from rxreader.types import OcrGuess as G


def test_choose_threshold_hits_target_with_max_coverage():
    p = np.array([0.99, 0.95, 0.9, 0.8, 0.6, 0.4])
    y = np.array([1, 1, 1, 0, 1, 0])
    t = choose_threshold(p, y, target=0.97)
    assert t == 0.9                      # top 3 are all right; adding 0.8 drops to 75%
    assert choose_threshold(p, y, target=0.5) == 0.4   # all six together are 67% right


def test_ece_zero_when_perfectly_calibrated():
    p = np.array([0.0] * 10 + [1.0] * 10)
    y = np.array([0] * 10 + [1] * 10)
    assert ece(p, y) == pytest.approx(0.0)


def test_fit_learns_direction_and_roundtrips():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.random((n, len(FEATURES)))
    y = (X[:, FEATURES.index("margin")] + 0.1 * rng.standard_normal(n) > 0.5).astype(int)
    table = pd.DataFrame(X, columns=FEATURES).assign(correct=y)
    cal = fit(table)
    assert cal.coef[FEATURES.index("margin")] > 1
    again = Calibrator.from_dict(cal.to_dict())
    assert np.allclose(again.prob(X), cal.prob(X))


@pytest.fixture(scope="module")
def m():
    return Matcher(pd.DataFrame({
        "brand": ["Napa", "Napexa", "Rivotril", "Seclo"],
        "generic": ["Paracetamol", "Naproxen", "Clonazepam", "Omeprazole"],
        "ingredients": [["paracetamol"], ["naproxen"], ["clonazepam"], ["omeprazole"]],
        "ddinter_names": [["acetaminophen"], ["naproxen"], ["clonazepam"], ["omeprazole"]],
        "products": [40, 3, 5, 30]}))


def test_vlm_agreement_verifies(m):
    assert resolve([G("Napxa", .6), G("Napa", .4)], "Napa", m) == ("napa", "verified")


def test_vlm_can_pick_another_ocr_candidate(m):
    key, status = resolve([G("Napxa", .6), G("Napexa", .4)], "Napexa", m)
    assert status in {"verified", "corrected"} and key == "napexa"


def test_vlm_cannot_introduce_a_new_drug(m):
    assert resolve([G("Napxa", 1.0)], "Seclo", m) == (None, "not_sure")


def test_unreadable_or_empty_is_not_sure(m):
    assert resolve([G("Napa", 1.0)], "UNREADABLE", m)[1] == "not_sure"
    assert resolve([G("Napa", 1.0)], "", m)[1] == "not_sure"
