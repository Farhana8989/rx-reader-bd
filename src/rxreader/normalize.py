"""Stage 6: brand -> generic ingredients (Phase 3)."""


def split_generic(generic: str) -> list[str]:
    """Split a combination generic into ingredients.

    "Paracetamol + Caffeine" -> ["paracetamol", "caffeine"]
    """
    raise NotImplementedError("Phase 3")


def normalize_name(name: str) -> str:
    """Lowercase, drop salt suffixes and apply synonyms, so names match DDInter."""
    raise NotImplementedError("Phase 3")
