"""Stage 4: match OCR guesses to real Bangladeshi brand names (Phase 7, RapidFuzz)."""

from .types import DrugMatch, OcrGuess


def match_drug(guesses: list[OcrGuess]) -> DrugMatch | None:
    """Pick the best brand for a word.

    Score = OCR probability x fuzzy match score x brand popularity.
    """
    raise NotImplementedError("Phase 7")
