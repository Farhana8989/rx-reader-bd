"""Phase 4: image preprocessing for the baseline (no torch needed)."""

import io

import numpy as np
from PIL import Image

from rxreader.baseline import H, W, to_canvas


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_wide_crop_fits_and_keeps_aspect():
    im = Image.new("L", (500, 50), 0)  # black, 10:1
    out = to_canvas(_png(im))
    assert out.shape == (H, W) and out.dtype == np.uint8
    dark_rows = np.where(out.min(axis=1) < 128)[0]
    assert 0 < len(dark_rows) < H  # letterboxed: white bands above and below


def test_transparent_background_becomes_white():
    im = Image.new("RGBA", (100, 40), (0, 0, 0, 0))  # fully transparent
    out = to_canvas(_png(im))
    assert out.min() == 255
