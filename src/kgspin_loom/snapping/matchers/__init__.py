"""Snapping matchers — Tier-0 EXACT (default) + Tier-1 FUZZY-NAME (opt-in)."""

from __future__ import annotations

from kgspin_loom.snapping.matchers.base import MatchOutcome, Matcher, type_compatible
from kgspin_loom.snapping.matchers.exact import ExactMatcher
from kgspin_loom.snapping.matchers.fuzzy import (
    FuzzyMatcher,
    calibrate,
    jaro_winkler,
    levenshtein,
)

__all__ = [
    "MatchOutcome",
    "Matcher",
    "type_compatible",
    "ExactMatcher",
    "FuzzyMatcher",
    "calibrate",
    "jaro_winkler",
    "levenshtein",
]
