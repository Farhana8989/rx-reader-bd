"""Stage 2: find word regions on a prescription page (Phase 9, PaddleOCR detector)."""

import numpy as np

from .types import WordBox


def detect_words(image: np.ndarray) -> list[WordBox]:
    """Return a bounding box for every handwritten word on the page."""
    raise NotImplementedError("Phase 9")
