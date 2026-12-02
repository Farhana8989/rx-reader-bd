"""OCR metrics shared by every phase."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rapidfuzz.distance import Levenshtein

_SPACES = re.compile(r"\s+")


def norm(text: str) -> str:
    """Compare words case-insensitively, ignoring extra spaces."""
    return _SPACES.sub(" ", str(text)).strip().lower()


def cer(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Character error rate: total edit distance / total reference characters."""
    edits = sum(Levenshtein.distance(norm(p), norm(r)) for p, r in zip(preds, refs))
    chars = sum(len(norm(r)) for r in refs)
    return edits / max(chars, 1)


def word_accuracy(preds: Sequence[str], refs: Sequence[str]) -> float:
    if len(refs) == 0:
        return 0.0
    return sum(norm(p) == norm(r) for p, r in zip(preds, refs)) / len(refs)


def topk_accuracy(guesses: Sequence[Sequence[str]], refs: Sequence[str]) -> float:
    if len(refs) == 0:
        return 0.0
    return sum(norm(r) in {norm(g) for g in gs} for gs, r in zip(guesses, refs)) / len(refs)
