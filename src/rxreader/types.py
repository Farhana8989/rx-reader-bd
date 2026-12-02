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
class PrescriptionResult:
    """Everything the pipeline returns for one photo."""

    medicines: list[DrugMatch] = field(default_factory=list)
    uncertain_words: list[list[OcrGuess]] = field(default_factory=list)
    interactions: list[Interaction] = field(default_factory=list)
