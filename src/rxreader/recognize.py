"""Stage 3: read a word crop with fine-tuned TrOCR (Phase 6)."""

import numpy as np

from .config import TOP_K
from .types import OcrGuess


def recognize(crop: np.ndarray, top_k: int = TOP_K) -> list[OcrGuess]:
    """Return the top-k readings of a word crop, most likely first."""
    raise NotImplementedError("Phase 6")
