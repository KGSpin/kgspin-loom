"""Tier-0 EXACT matcher — the conservative, default, system-wide strategy.

This matcher *is* the structural false-bridge guarantee. It snaps
a surface ONLY when the surface equals a candidate's EXACT IDENTITY KEY — an exact
ticker / CIK / NCT / canonical name / authoritative strong alias — and exactly ONE
distinct master is keyed by it. Two consequences fall out by construction, with NO
blocklist or tunable threshold:

  * A generic term ("analytics", "platform", "the company") is never an identity
    key. It may still be *retrieved* as a candidate (it appears as an attribute
    VALUE in some master's ``search_terms`` — e.g. a private company's industry), so the
    matcher SEES the candidate and ACTIVELY rejects it: the surface matched no
    identity key (``seen_but_no_identity_match``). canonical_id stays null.
  * A surface that is an identity key of MULTIPLE distinct masters is an
    ``ambiguous_identity_collision`` → no snap (a false bridge avoided). Recall is
    recovered downstream by surfacing a soft candidate the analyst verifies, never
    by an unverified destructive merge.

Two exactness tiers: STRICT (identical raw strings, the strongest signal) and
NORMALIZED (equal after conservative normalization — lowercase, legal-suffix
strip; :mod:`kgspin_loom.snapping.normalize`). Strict wins when both fire.
"""

from __future__ import annotations

from kgspin_loom.snapping.config import (
    SnapConfig,
    snap_method_for_key_type,
)
from kgspin_loom.snapping.matchers.base import MatchOutcome
from kgspin_loom.snapping.models.resolution import MasterCandidate
from kgspin_loom.snapping.normalize import normalize_for_match


class ExactMatcher:
    """Conservative exact-identity matcher (Tier 0, the default policy).

    Candidates are assumed already type-filtered by the engine
    (:func:`kgspin_loom.snapping.matchers.base.type_compatible`); this matcher
    decides purely on exact identity-key equality.
    """

    def __init__(self, config: SnapConfig | None = None) -> None:
        self.config = config or SnapConfig()

    def match(self, surface: str, candidates: list[MasterCandidate]) -> MatchOutcome:
        raw = (surface or "").strip()
        norm = normalize_for_match(raw)
        if len(norm) < self.config.min_surface_len:
            return MatchOutcome(False, reason="surface_too_short")

        # Per candidate, collect EVERY key-type that matched — raw (strict) and
        # normalized — keyed on canonical_id. We keep the FULL set (not first-wins)
        # so the winning candidate can be labeled by its STRONGEST matching key-type
        # (by precedence), not whichever key happened to be enumerated first.
        strict_hits: dict[str, set[str]] = {}
        norm_hits: dict[str, set[str]] = {}
        cands_by_id: dict[str, MasterCandidate] = {}
        for cand in candidates:
            for term, key_type in cand.exact_keys:
                if raw == term.strip():
                    strict_hits.setdefault(cand.canonical_id, set()).add(key_type)
                    cands_by_id[cand.canonical_id] = cand
                if norm and norm == normalize_for_match(term):
                    norm_hits.setdefault(cand.canonical_id, set()).add(key_type)
                    cands_by_id[cand.canonical_id] = cand

        # STRICT (raw-equal) wins over NORMALIZED when present — that choice fixes
        # the CONFIDENCE tier. The snap_method LABEL is then chosen by precedence
        # across strict ∪ norm for the winning candidate (so a raw name-match that
        # also normalized-matches a strong_alias still tags exact:strong_alias).
        if strict_hits:
            return self._decide(
                strict_hits, norm_hits, cands_by_id,
                self.config.exact_strict_confidence,
            )
        if norm_hits:
            return self._decide(
                norm_hits, norm_hits, cands_by_id,
                self.config.exact_normalized_confidence,
            )

        # No identity-key match. Distinguish "saw candidates but none on identity"
        # (the generic-term rejection) from "no candidates at all".
        reason = "seen_but_no_identity_match" if candidates else "no_candidates"
        return MatchOutcome(False, reason=reason)

    def _decide(
        self,
        winning_hits: dict[str, set[str]],
        norm_hits: dict[str, set[str]],
        cands_by_id: dict[str, MasterCandidate],
        confidence: float,
    ) -> MatchOutcome:
        if len(winning_hits) > 1:
            # identity key shared by ≥2 distinct masters → toxic collision, no snap.
            # Guard is keyed on canonical_id (distinct masters), unchanged by the precedence.
            return MatchOutcome(False, reason="ambiguous_identity_collision")
        cid = next(iter(winning_hits))
        cand = cands_by_id[cid]
        # STRONGEST matching key-type across strict ∪ norm for THIS master.
        matched_types = winning_hits[cid] | norm_hits.get(cid, set())
        key_type = self._strongest_key_type(matched_types)
        return MatchOutcome(
            True,
            reason="exact_identity_match",
            candidate=cand,
            snap_method=snap_method_for_key_type(key_type),
            confidence=confidence,
            similarity=1.0,
        )

    def _strongest_key_type(self, matched_types: set[str]) -> str:
        """Strongest matched key-type by the config's ``key_type_precedence``
        (caller-injected ordering; loom's default
        ranks only its generic ``strong_alias`` > ``name``).

        A surface matching ONLY the common ``name`` key stays ``name`` (homonym
        safety — never promoted). Any key-type not in the precedence tuple sorts
        after the known ones (deterministic) and is treated as no stronger than
        ``name``.
        """
        for kt in self.config.key_type_precedence:
            if kt in matched_types:
                return kt
        # Unknown/unranked key-type(s) only: deterministic fallback.
        return min(matched_types, default="name")
