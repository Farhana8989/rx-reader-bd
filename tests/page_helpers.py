"""Build synthetic prescription pages for pipeline tests: handwritten-style words on ruled paper."""

import cv2
import numpy as np

from rxreader import config, synth


def make_page(lines: list[list[str]], seed: int = 0, tilt: float = 3.0) -> np.ndarray:
    fonts = sorted(config.FONTS_DIR.glob("*.ttf"))
    rng = np.random.default_rng(seed)
    page = np.full((720, 1100), 236, np.float32) + np.linspace(0, -35, 1100)[None, :]
    for y in range(90, 720, 115):  # ruled lines
        page[y:y + 2, :] -= 60
    k = 0
    for li, line in enumerate(lines):
        x = 60
        for word in line:
            im = np.asarray(synth.render(word, fonts[(k * 7 + 3) % len(fonts)],
                                         seed=seed * 100 + k)).astype(np.float32)
            paper = np.percentile(im, 90)
            alpha = np.clip((paper - im) / max(paper - im.min(), 1), 0, 1)  # ink only
            h, w = im.shape
            y = 140 + li * 230
            region = page[y:y + h, x:x + w]
            page[y:y + h, x:x + w] = region * (1 - alpha) + 40 * alpha
            x += w + int(rng.integers(55, 90))
            k += 1
    page = np.clip(page, 0, 255).astype(np.uint8)
    m = cv2.getRotationMatrix2D((550, 360), tilt, 1.0)
    return cv2.warpAffine(page, m, (1100, 720), borderValue=232)
