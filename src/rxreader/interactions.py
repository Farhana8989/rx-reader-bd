"""Stage 7: check every pair of generics against DDInter (Phase 9).

    idx = InteractionIndex()                              # loads data/raw/ddinter/*.csv
    found, unavailable = idx.check(["Warfarin Sodium", "Aspirin", "Domperidone"])
    # found: [Interaction(drug_a='warfarin', drug_b='acetylsalicylic acid', level='Major')]
    # unavailable: ['Domperidone']   <- not in DDInter: "interaction data unavailable", never "safe"
"""

from __future__ import annotations

import glob
from itertools import combinations

import pandas as pd

from . import config
from .normalize import DDInterIndex
from .types import Interaction

SEVERITY = {"Major": 0, "Moderate": 1, "Minor": 2, "Unknown": 3}


class InteractionIndex:
    def __init__(self, ddinter: pd.DataFrame | None = None):
        if ddinter is None:
            files = sorted(glob.glob(str(config.DDINTER_DIR / "*.csv")))
            if not files:
                raise SystemExit("DDInter files missing. Run: python data/download.py")
            ddinter = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        a = ddinter.Drug_A.str.lower()
        b = ddinter.Drug_B.str.lower()
        self.levels: dict[tuple[str, str], str] = {}
        for x, y, lvl in zip(a, b, ddinter.Level):
            key = (x, y) if x < y else (y, x)
            old = self.levels.get(key)
            if old is None or SEVERITY.get(lvl, 9) < SEVERITY.get(old, 9):
                self.levels[key] = lvl  # keep the most severe rating if listed twice
        self.names = DDInterIndex(pd.concat([a, b]).unique().tolist())

    def level(self, a: str, b: str) -> str | None:
        key = (a, b) if a < b else (b, a)
        return self.levels.get(key)

    def check(self, generics: list[str]) -> tuple[list[Interaction], list[str]]:
        """Interactions among the given generics (most severe first), and the ones DDInter lacks."""
        mapped: dict[str, str] = {}
        unavailable: list[str] = []
        for g in generics:
            m = self.names.match(g)
            if m.ddinter_name:
                mapped.setdefault(m.ddinter_name, g)
            elif g not in unavailable:
                unavailable.append(g)
        found = []
        for x, y in combinations(sorted(mapped), 2):
            lvl = self.level(x, y)
            if lvl:
                found.append(Interaction(drug_a=x, drug_b=y, level=lvl))
        found.sort(key=lambda i: SEVERITY.get(i.level, 9))
        return found, unavailable


_default: InteractionIndex | None = None


def check_interactions(generics: list[str]) -> list[Interaction]:
    """Return known interactions between any two generics, most severe first."""
    global _default
    if _default is None:
        _default = InteractionIndex()
    return _default.check(generics)[0]
