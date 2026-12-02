"""Stage 6: brand -> generic ingredients -> DDInter names (Phase 3).

Bangladeshi generic names and DDInter names differ in three ways:
1. salt and hydrate words ("Cetirizine Hydrochloride" vs "Cetirizine")
2. British/INN vs US names ("Paracetamol" vs "Acetaminophen")
3. notes and spelling ("[for emergency contraception]", "sulphate" vs "sulfate")

`match_ddinter` tries the cleanest exact candidates first and only then a strict
fuzzy match, which is flagged so it can be reviewed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from rapidfuzz import fuzz, process

# Words that name a salt, ester or hydrate rather than the active drug.
SALT_WORDS = {
    "hydrochloride", "hcl", "dihydrochloride", "hydrobromide", "bromide", "sodium",
    "disodium", "potassium", "calcium", "magnesium", "acetate", "sulfate", "bisulfate",
    "maleate", "citrate", "tartrate", "bitartrate", "mesylate", "mesilate", "dimesylate",
    "nitrate", "propionate", "dipropionate", "monohydrate", "dihydrate", "trihydrate",
    "sesquihydrate", "hemihydrate", "heptahydrate", "anhydrous", "chloride", "phosphate",
    "fumarate", "furoate", "gluconate", "besilate", "besylate", "olamine", "tromethamine",
    "succinate", "valerate", "lactate", "oxalate", "palmitate", "pamoate", "embonate",
    "decanoate", "enanthate", "benzoate", "hyclate", "xinafoate", "etexilate", "medoxomil",
    "cilexetil", "axetil", "pivoxil", "proxetil", "trometamol", "meglumine", "theoclate",
    "salt", "base", "usp", "bp", "micronized", "methyl", "dimeglumine", "arginine",
    "lysine", "zinc", "aluminium", "aluminum", "silicate", "carbonate", "hydroxide",
}

# Bangladeshi / British / INN name -> the spelling DDInter uses.
# Only entries where the source name is NOT in DDInter and the target IS.
# (DDInter itself mixes INN and US names: it has "salbutamol" and "rifampicin",
# but "acetaminophen" and "meperidine".) Checked by tests/test_normalize.py.
SYNONYMS = {
    "paracetamol": "acetaminophen",
    "aspirin": "acetylsalicylic acid",
    "adrenaline": "epinephrine",
    "noradrenaline": "norepinephrine",
    "frusemide": "furosemide",
    "glibenclamide": "glyburide",
    "lignocaine": "lidocaine",
    "pethidine": "meperidine",
    "ciclosporin": "cyclosporine",
    "amoxycillin": "amoxicillin",
    "cephradine": "cefradine",
    "cefalexin": "cephalexin",
    "thyroxine": "levothyroxine",
    "oestradiol": "estradiol",
    "ethinyloestradiol": "ethinylestradiol",
    "colecalciferol": "cholecalciferol",
    "vitamin d3": "cholecalciferol",
    "vitamin c": "ascorbic acid",
    "vitamin b6": "pyridoxine",
    "vitamin b12": "cyanocobalamin",
    "nicotinic acid": "niacin",
    "dicycloverine": "dicyclomine",
    "chlorphenamine": "chlorpheniramine",
    "valproate": "valproic acid",
    "divalproex": "valproic acid",
    "trimeprazine": "alimemazine",
    "beclometasone": "beclomethasone dipropionate",
    "betametasone": "betamethasone",
    "dexametasone": "dexamethasone",
    "glyceryl trinitrate": "nitroglycerin",
    "omega 3": "omega-3 fatty acids",
    "omega-3": "omega-3 fatty acids",
    "ferrous sulfate": "ferrous sulfate anhydrous",
    "suxamethonium": "succinylcholine",
    "torsemide": "torasemide",
    "ethinyl estradiol": "ethinylestradiol",
    "phenoxymethyl penicillin": "phenoxymethylpenicillin",
    "isophane insulin human": "insulin human",
    "carbonyl iron": "iron",
    "zinc": "zinc sulfate",
    "povidone iodine": "iodine",
    "chondroitin": "chondroitin sulfate",
    "glycerol": "glycerin",
    "sodium cromoglicate": "cromoglicic acid",
    "sodium picosulfate": "picosulfuric acid",
    "sodium hyaluronate": "hyaluronic acid",
    "s-amlodipine": "levamlodipine",
    "phytomenadione": "phylloquinone",
    "calcium folinate": "leucovorin",
    "ibandronic acid": "ibandronate",
    "alpha lipoic acid": "lipoic acid",
    "beclomethasone": "beclomethasone dipropionate",
    "interferon alfa-2a": "interferon alfa-2a recombinant",
    "monobasic sodium phosphate": "sodium phosphate monobasic",
    "coagulation factor viia": "coagulation factor viia recombinant human",
}

SPELLING = [
    (r"sulph", "sulf"),
    (r"aemia", "emia"),
    (r"oestro", "estro"),
    (r"aluminium", "aluminum"),
    (r"\bvitamine\b", "vitamin"),
    (r"\bglycerine\b", "glycerin"),
    (r"\bbetacarotene\b", "beta carotene"),
]

_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_NON_WORD = re.compile(r"[^a-z0-9\- ]+")
_SPACES = re.compile(r"\s+")
_COMBO_SPLIT = re.compile(r"\s*\+\s*")


def _ascii(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode("ascii")


def clean(name: str) -> str:
    """Lowercase, drop bracketed notes, fix spelling, collapse spaces."""
    if not isinstance(name, str):
        return ""
    s = _ascii(name).lower()
    s = _BRACKETS.sub(" ", s)
    for pattern, repl in SPELLING:
        s = re.sub(pattern, repl, s)
    s = _NON_WORD.sub(" ", s)
    return _SPACES.sub(" ", s).strip()


def strip_salts(name: str) -> str:
    """Remove salt/hydrate words, keeping at least one word."""
    words = name.split()
    kept = [w for w in words if w not in SALT_WORDS]
    return " ".join(kept) if kept else name


def apply_synonyms(name: str) -> str:
    """Map a whole name, or its leading words, to the DDInter spelling."""
    if name in SYNONYMS:
        return SYNONYMS[name]
    words = name.split()
    for n in range(len(words), 0, -1):
        head = " ".join(words[:n])
        if head in SYNONYMS:
            return " ".join([SYNONYMS[head], *words[n:]]).strip()
    return name


def normalize_name(name: str) -> str:
    """Single best-effort normal form: clean -> strip salts -> synonyms."""
    return apply_synonyms(strip_salts(clean(name)))


def split_generic(generic: str) -> list[str]:
    """Split a combination generic into cleaned ingredient names.

    "Paracetamol + Caffeine" -> ["paracetamol", "caffeine"]
    """
    if not isinstance(generic, str) or not generic.strip():
        return []
    parts = _COMBO_SPLIT.split(_BRACKETS.sub(" ", generic))
    return [c for c in (clean(p) for p in parts) if c]


def candidates(name: str) -> list[str]:
    """Exact-match candidates for one ingredient, cleanest first, no duplicates."""
    c = clean(name)
    s = strip_salts(c)
    words = s.split()
    out = [c, apply_synonyms(c), s, apply_synonyms(s)]
    # "insulin lispro protamine" -> "insulin lispro"; "esomeprazole magnesium" -> "esomeprazole"
    if len(words) > 2:
        out.append(apply_synonyms(" ".join(words[:2])))
    if len(words) > 1:
        out.append(apply_synonyms(words[0]))
    seen: list[str] = []
    for x in out:
        if x and x not in seen:
            seen.append(x)
    return seen


@dataclass(frozen=True)
class DDInterMatch:
    query: str
    ddinter_name: str | None
    method: str  # "exact", "normalized", "fuzzy" or "none"
    score: float


class DDInterIndex:
    """Lookup of DDInter drug names, ignoring route notes such as "(topical)"."""

    def __init__(self, ddinter_names: list[str], fuzzy_cutoff: float = 92.0):
        self.fuzzy_cutoff = fuzzy_cutoff
        self.by_base: dict[str, str] = {}
        for raw in sorted(set(ddinter_names), key=lambda x: ("(" in x, len(x))):
            base = clean(raw)
            self.by_base.setdefault(base, raw)
        self._keys = list(self.by_base)

    def match(self, name: str) -> DDInterMatch:
        c = candidates(name)
        if c and c[0] in self.by_base:
            return DDInterMatch(name, self.by_base[c[0]], "exact", 100.0)
        for cand in c[1:]:
            if cand in self.by_base:
                return DDInterMatch(name, self.by_base[cand], "normalized", 100.0)
        # Fuzzy only on the full salt-stripped name, never on a single leftover word.
        best = apply_synonyms(strip_salts(clean(name)))
        if len(best) >= 5:
            for key, score, _ in process.extract(best, self._keys, scorer=fuzz.ratio,
                                                 score_cutoff=self.fuzzy_cutoff, limit=5):
                if _safe_fuzzy(best, key):
                    return DDInterMatch(name, self.by_base[key], "fuzzy", float(score))
        return DDInterMatch(name, None, "none", 0.0)


def _safe_fuzzy(a: str, b: str) -> bool:
    """Reject near-misses that change meaning.

    "vitamin c" vs "vitamin e" and "insulin" vs "inulin" are one edit apart but
    different drugs. A fuzzy match must keep the same word count, the same first
    three letters, and identical short words (letters, numbers, codes).
    """
    wa, wb = a.split(), b.split()
    if len(wa) != len(wb) or a[:3] != b[:3]:
        return False
    for x, y in zip(wa, wb):
        short = min(len(x), len(y)) <= 3
        coded = any(ch.isdigit() for ch in x + y)  # "alfa-2a" vs "alfa-2b"
        if (short or coded) and x != y:
            return False
    return True
