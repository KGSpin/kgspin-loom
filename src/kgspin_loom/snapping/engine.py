"""The snapping pipeline — Surface → Candidate-gen → Match → Attribute-flow.

Propose/measure mode. The engine orchestrates the four
stages and returns a :class:`Resolution` proposal — it NEVER writes the live graph
(that mutation is Stage-3, gated behind the Dry-Run Blast-Radius gate). The
risk dial (§2) is realized by which matchers run: EXACT always; FUZZY only when
``config.enable_fuzzy`` — conservative-exact-first is the default.

Attribute flow on a snap: the proposal inherits the master's authoritative VARIANT
and stamps ``snap_method`` + ``snap_confidence`` (and carries the master's
``corroboration_status`` for AXIS-B trust), while the surface's original
``corroboration_status`` is PRESERVED on the Resolution (the constructor forbids
laundering it; the read-time identity promotion happens on the bridged view).
"""

from __future__ import annotations

from kgspin_loom.snapping.candidates import CandidateProvider
from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.matchers.base import MatchOutcome
from kgspin_loom.snapping.matchers.exact import ExactMatcher
from kgspin_loom.snapping.matchers.fuzzy import FuzzyMatcher
from kgspin_loom.snapping.models.resolution import Resolution, no_snap


class SnappingEngine:
    """Resolve extracted surfaces to canonical masters (propose/measure only)."""

    def __init__(
        self,
        provider: CandidateProvider,
        *,
        config: SnapConfig | None = None,
    ) -> None:
        self.provider = provider
        self.config = config or SnapConfig()
        self.exact = ExactMatcher(self.config)
        # conservative-exact-first: fuzzy is constructed only when opted in
        self.fuzzy = FuzzyMatcher(self.config) if self.config.enable_fuzzy else None

    def propose(
        self,
        surface: str,
        *,
        surface_type: str = "",
        original_corroboration_status: str = "uncorroborated",
    ) -> Resolution:
        """Propose a snap for one surface (no live-graph write)."""
        candidates = self.provider.candidates(surface, surface_type=surface_type)

        outcome = self.exact.match(surface, candidates)
        # FUZZY only as a fallback when EXACT declined AND fuzzy is enabled
        if not outcome.matched and self.fuzzy is not None:
            fuzzy_outcome = self.fuzzy.match(surface, candidates)
            if fuzzy_outcome.matched:
                outcome = fuzzy_outcome

        return self._resolution(
            surface, surface_type, original_corroboration_status, outcome,
            candidates_seen=len(candidates),
        )

    def propose_many(self, surfaces: list[dict]) -> list[Resolution]:
        """Propose for a batch. Each item: {surface, surface_type?, corroboration_status?}.

        Accepts the new ``corroboration_status`` key and (transitionally) the legacy
        ``verification_status`` / ``original_verification_status`` keys.
        """
        return [
            self.propose(
                s["surface"],
                surface_type=s.get("surface_type", ""),
                original_corroboration_status=s.get(
                    "corroboration_status",
                    s.get(
                        "original_corroboration_status",
                        s.get(
                            "verification_status",
                            s.get("original_verification_status", "uncorroborated"),
                        ),
                    ),
                ),
            )
            for s in surfaces
        ]

    def _resolution(
        self,
        surface: str,
        surface_type: str,
        status: str,
        outcome: MatchOutcome,
        *,
        candidates_seen: int,
    ) -> Resolution:
        if not outcome.matched or outcome.candidate is None:
            return no_snap(
                surface, surface_type, status,
                reason=outcome.reason, candidates_seen=candidates_seen,
            )
        cand = outcome.candidate
        # Stage 3 (proposed only): set canonical_id + inherit authoritative VARIANT,
        # stamp snap_method/confidence + the master's corroboration tier (AXIS-B) —
        # corroboration_status STAYS the original (Resolution enforces non-laundering).
        return Resolution(
            surface=surface,
            surface_type=surface_type,
            original_corroboration_status=status,
            canonical_id=cand.canonical_id,
            canonical_master_type=cand.master_type,
            canonical_surface=cand.canonical_surface,
            snap_method=outcome.snap_method,
            snap_confidence=outcome.confidence,
            similarity=outcome.similarity,
            inherited_variant=dict(cand.variant),
            canonical_extraction_method=cand.extraction_method,
            canonical_corroboration_status=cand.corroboration_status,
            reason=outcome.reason,
            candidates_seen=candidates_seen,
        )
