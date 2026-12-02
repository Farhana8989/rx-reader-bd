"""Run every stage: photo in, medicines and warnings out (Phase 9)."""

import numpy as np

from .types import PrescriptionResult


def read_prescription(image: np.ndarray) -> PrescriptionResult:
    """Full pipeline.

    preprocess -> detect -> recognize -> match -> confidence gate
    -> normalize -> interactions.
    Uncertain words are returned in `uncertain_words`, never guessed silently.
    """
    raise NotImplementedError("Phase 9")
