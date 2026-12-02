"""Stage 7: check every pair of generics against DDInter (Phase 9)."""

from .types import Interaction


def check_interactions(generics: list[str]) -> list[Interaction]:
    """Return known interactions between any two generics, most severe first."""
    raise NotImplementedError("Phase 9")
