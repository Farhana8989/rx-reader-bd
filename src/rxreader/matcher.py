"""Stage 4: match OCR readings to real Bangladeshi brand names (Phase 7).

    m = Matcher()                      # loads data/processed/brands.parquet
    best = m.match(guesses)            # DrugMatch, or None when it isn't a known medicine
    ranked = m.rank(guesses)           # all candidates, best first

Score for a brand b, summed over the OCR's top-k readings g:

    score(b) = sum_g  prob(g) * similarity(g, b)^ALPHA   x   popularity(b)^BETA

similarity is normalised edit similarity (0-1) after removing doses and form words.
popularity (number of products sold under the brand, log-scaled) only breaks near-ties:
"Napa" is prescribed far more than a rare brand one letter away.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import pandas as pd
from rapidfuzz import fuzz, process

from . import config
from .types import DrugMatch, OcrGuess

ALPHA = 3.0          # sharpen similarity so near-exact matches dominate
BETA = 0.15          # weak popularity prior
MIN_SIMILARITY = 0.72  # below this, a reading isn't treated as any brand
CANDIDATES = 15      # per reading

FORM_WORDS = {"tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules", "syp",
              "syrup", "inj", "injection", "susp", "suspension", "drop", "drops", "cream",
              "oint", "ointment", "gel", "sachet", "supp", "inh", "spray", "sr", "xr", "er",
              "mr", "cr", "ds", "plus", "forte", "max", "extra"}
FORM_KEEP_IF_BRAND = {"plus", "forte", "max", "extra", "sr", "xr", "er", "mr", "cr", "ds"}
_DOSE = re.compile(r"\b\d+(\.\d+)?\s*(mg|mcg|g|gm|ml|iu|%)?\b", re.I)
_NON = re.compile(r"[^a-z0-9\- ]+")


def strip_noise(text: str, keep_suffixes: bool = False) -> str:
    """'Tab. Napa 500mg' -> 'napa'. Suffixes like 'plus' are kept when asked (brand variants)."""
    t = _NON.sub(" ", str(text).lower())
    t = _DOSE.sub(" ", t)
    drop = FORM_WORDS - (FORM_KEEP_IF_BRAND if keep_suffixes else set())
    words = [w for w in t.split() if w not in drop and w != "-"]
    return " ".join(words).strip(" -")


@dataclass
class Candidate:
    brand: str
    key: str
    score: float
    similarity: float
    generic: str
    ingredients: list[str]
    ddinter_names: list


class Matcher:
    def __init__(self, brands: pd.DataFrame | None = None):
        if brands is None:
            brands = pd.read_parquet(config.PROCESSED_DIR / "brands.parquet")
        b = brands.copy()
        b["key"] = b.brand.map(lambda s: strip_noise(s, keep_suffixes=True))
        b = b[b.key.str.len() >= 2]
        b = b.sort_values("products", ascending=False).drop_duplicates("key")
        top = math.log1p(b.products.max())
        b["prior"] = (b.products.map(math.log1p) / top).clip(lower=0.05) ** BETA
        self.table = b.set_index("key")
        self.keys = list(self.table.index)

    def rank(self, guesses: list[OcrGuess], limit: int = 5) -> list[Candidate]:
        totals: dict[str, float] = {}
        best_sim: dict[str, float] = {}
        for g in guesses:
            sims: dict[str, float] = {}  # best similarity per brand for THIS reading
            full = strip_noise(g.text, True)
            # "Napa Extra" names a brand exactly: don't also read it as plain "Napa"
            variants = {full} if full in self.table.index else {full, strip_noise(g.text, False)}
            for q in variants:
                if len(q) < 2:
                    continue
                for key, sim, _ in process.extract(q, self.keys, scorer=fuzz.ratio,
                                                   limit=CANDIDATES):
                    if sim / 100 >= MIN_SIMILARITY:
                        sims[key] = max(sims.get(key, 0.0), sim / 100)
            for key, s in sims.items():
                totals[key] = totals.get(key, 0.0) + g.prob * s ** ALPHA
                best_sim[key] = max(best_sim.get(key, 0.0), s)
        out = []
        for key, t in totals.items():
            row = self.table.loc[key]
            out.append(Candidate(row.brand, key, float(t * row.prior), float(best_sim[key]), row.generic,
                                 list(row.ingredients), list(row.ddinter_names)))
        out.sort(key=lambda c: c.score, reverse=True)
        return out[:limit]

    def match(self, guesses: list[OcrGuess], min_score: float = 0.35) -> DrugMatch | None:
        ranked = self.rank(guesses, limit=2)
        if not ranked:
            return None
        top = ranked[0]
        margin = top.score - (ranked[1].score if len(ranked) > 1 else 0.0)
        confident = bool(top.score >= min_score and top.similarity >= 0.85 and margin >= 0.1)
        return DrugMatch(brand=top.brand, generics=top.ingredients, score=round(top.score, 4),
                         confident=confident)


_default: Matcher | None = None


def match_drug(guesses: list[OcrGuess]) -> DrugMatch | None:
    """Pick the best brand for a word, or None if it doesn't look like a known medicine."""
    global _default
    if _default is None:
        _default = Matcher()
    return _default.match(guesses)
