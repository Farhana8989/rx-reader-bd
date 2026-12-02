"""Data passed between pipeline stages."""

from dataclasses import dataclass, field


@dataclass
class WordBox:
    """A detected word region on the page, in pixel coordinates."""

    x: int
    y: int
    w: int
    h: int


@dataclass
class OcrGuess:
    """One reading of a word crop and its probability."""

    text: str
    prob: float  # share among the top-k readings
    conf: float = 1.0  # geometric-mean token probability of this reading


@dataclass
class DrugMatch:
    """A brand name matched from OCR guesses."""

    brand: str
    generics: list[str]
    score: float
    confident: bool


@dataclass
class Interaction:
    """A drug-drug interaction between two generics."""

    drug_a: str
    drug_b: str
    level: str  # "Major", "Moderate" or "Minor"
    mechanism: str = ""
    management: str = ""


@dataclass
class WordResult:
    """What the pipeline decided about one detected word."""

    box: WordBox
    guesses: list[OcrGuess]
    status: str  # "accepted", "verified", "corrected", "not_sure" or "not_a_medicine"
    brand: str | None = None
    generic: str = ""
    ingredients: list[str] = field(default_factory=list)
    confidence: float | None = None  # calibrated P(correct); None until Phase 8 is fitted
    candidates: list[str] = field(default_factory=list)  # for "not_sure": what it might be


@dataclass
class PrescriptionResult:
    """Everything the pipeline returns for one photo."""

    words: list[WordResult] = field(default_factory=list)
    interactions: list[Interaction] = field(default_factory=list)
    interaction_data_unavailable: list[str] = field(default_factory=list)

    @property
    def medicines(self) -> list[WordResult]:
        return [w for w in self.words if w.status in ("accepted", "verified", "corrected")]

    @property
    def uncertain_words(self) -> list[WordResult]:
        return [w for w in self.words if w.status == "not_sure"]
