"""Phase 5: synthetic handwriting generator."""

import random

import numpy as np
import pytest

from rxreader import config
from rxreader.synth import VALID_BRAND, render, surface_text

fonts = sorted(config.FONTS_DIR.glob("*.ttf"))


def test_surface_text_keeps_the_brand():
    rng = random.Random(0)
    for _ in range(200):
        t = surface_text("Napa Extra", rng)
        assert "napa extra" in t.lower()


def test_valid_brand_filter():
    assert VALID_BRAND.match("A-Cold")
    assert VALID_BRAND.match("Napa Extra")
    assert not VALID_BRAND.match("X")             # too short
    assert not VALID_BRAND.match("Brand/With/Slash")


@pytest.mark.skipif(not fonts, reason="fonts not downloaded")
def test_render_is_deterministic_and_readable():
    a = np.asarray(render("Napa", fonts[0], seed=11))
    b = np.asarray(render("Napa", fonts[0], seed=11))
    assert a.shape == b.shape and (a == b).all()
    assert a.ndim == 2 and a.shape[1] > a.shape[0]   # wide, single channel
    assert a.min() < 120 and np.median(a) > 180      # dark ink on light paper


@pytest.mark.skipif(not fonts, reason="fonts not downloaded")
@pytest.mark.parametrize("font", fonts, ids=lambda f: f.stem)
def test_every_font_leaves_visible_ink(font):
    a = np.asarray(render("Esoral 500", font, seed=3))
    assert (a < 120).mean() > 0.01
