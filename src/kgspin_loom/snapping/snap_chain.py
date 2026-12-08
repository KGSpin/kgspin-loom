"""Multi-hop snap-edge provenance + confidence decay.

The error-propagation guardrail, as pure value objects. When looming snaps a
new extract's entity onto the **N-1 origin graph** (the accumulated world model),
the inherited subtype/connectivity is *borrowed across a snap boundary*. A single
borrow is one hop; when the master a surface snaps to was ITSELF the product of a
prior snap, the borrow is multi-hop (``E → M@N → M'@N-1 → … → origin evidence``).

Two invariants, both load-bearing for the guardrail:

  * **Provenance is preserved across hops (#2).** Every cross-graph snap is a
    recorded :class:`SnapEdge` carrying ``(source_entity, master_entity, generation,
    match_evidence, snap_confidence)``. A :class:`SnapChain` keeps the FULL ordered
    list back to the original extraction evidence — so any inherited fact (subtype,
    edge) is traceable to its complete chain, and a bad snap is auditable + reversible
    (trace + reject one hop without unwinding the world model).

  * **Confidence compounds/decays per hop (#3).** The effective confidence of a
    multi-hop inheritance is the COMPOUNDED (product / weakest-link) of the per-hop
    snap confidences, attenuated by a per-hop snap-boundary decay — so a 2-hop snap is
    strictly less certain than a 1-hop, which is strictly less certain than owning the
    fact directly. A wrong early snap CANNOT propagate as a high-confidence fact
    downstream.

A multi-hop snap whose effective confidence falls **below a floor** is flagged
(capped / ``UNCORROBORATED``), NOT inherited as fact (#4) — that policy lives on the
chain too (:func:`capped_below_floor`), consumed by the origin-snap renderer.

Pure data + arithmetic — no I/O, no store, no model backend ($0). DB-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# The snap-boundary attenuation applied PER HOP. Crossing a snap
# boundary is inherently less certain than owning a fact directly, even when the
# identity match itself was EXACT (confidence 1.0): you are inheriting across an
# entity-resolution bridge. So each hop multiplies in this factor, which is what makes
# a 1-hop EXACT snap (1.0 · 0.9 = 0.9) strictly less certain than the master's own
# direct field (1.0). Tunable on the config; this is the conservative default.
DEFAULT_PER_HOP_DECAY: float = 0.9

# Below this compounded-confidence floor a multi-hop snap is capped/flagged, not
# inherited as fact. The conservative default; the origin-snap
# config overrides it.
DEFAULT_CONFIDENCE_FLOOR: float = 0.5

# The two compounding modes: PRODUCT (each hop multiplies — the
# default, models independent per-hop failure) and WEAKEST_LINK (the min — a chain is
# only as strong as its least-certain hop).
COMPOUND_PRODUCT = "product"
COMPOUND_WEAKEST_LINK = "weakest_link"


@dataclass(frozen=True)
class SnapEvidence:
    """Why ONE hop snapped — the match evidence + a pointer to original extraction.

    ``snap_method`` / ``similarity`` are the matcher's verdict for the hop (an
    ``exact:ticker`` bridge is a stronger identity claim than an ``exact:name`` one).
    ``source_doc_id`` / ``extraction_method`` are the MASTER endpoint's original
    extraction provenance, so the leaf (origin) hop of a chain is traceable to the
    document the fact was first extracted from — no orphaned inheritance (#2).
    """

    snap_method: str
    matched_surface: str
    master_id: str
    similarity: float | None = None
    source_doc_id: str | None = None
    extraction_method: str | None = None

    def to_dict(self) -> dict:
        return {
            "snap_method": self.snap_method,
            "matched_surface": self.matched_surface,
            "master_id": self.master_id,
            "similarity": self.similarity,
            "source_doc_id": self.source_doc_id,
            "extraction_method": self.extraction_method,
        }


@dataclass(frozen=True)
class SnapEdge:
    """One cross-graph snap hop.

    ``(source_entity, master_entity, generation, match_evidence, snap_confidence)`` —
    the recorded fact that ``source_entity`` snapped onto ``master_entity`` at loom
    ``generation`` (N), with ``snap_confidence`` the matcher's raw per-hop confidence
    (pre-decay; the decay is applied when the chain is compounded).
    """

    source_entity: str
    master_entity: str
    generation: int
    match_evidence: SnapEvidence
    snap_confidence: float

    def to_dict(self) -> dict:
        return {
            "source_entity": self.source_entity,
            "master_entity": self.master_entity,
            "generation": self.generation,
            "snap_confidence": self.snap_confidence,
            "match_evidence": self.match_evidence.to_dict(),
        }


@dataclass(frozen=True)
class SnapChain:
    """The full provenance chain ``E → M@N → M'@N-1 → … → origin``.

    ``edges[0]`` is the MOST RECENT hop (the new snap ``E → M@N``); ``edges[-1]``
    reaches the original extraction evidence. The chain is immutable; a new hop is
    added with :meth:`extend`, which PRESERVES the prior chain (so multi-hop is never
    flattened to a single link). Confidence COMPOUNDS over the whole chain (#3).
    """

    edges: tuple[SnapEdge, ...] = ()

    @property
    def hops(self) -> int:
        """How many snap boundaries the inheritance crossed (1 = direct snap)."""
        return len(self.edges)

    @property
    def is_multihop(self) -> bool:
        return len(self.edges) >= 2

    def extend(self, edge: SnapEdge) -> "SnapChain":
        """A NEW chain with ``edge`` prepended as the most-recent hop.

        The prior chain (``self.edges``) is preserved in order behind the new hop —
        this is what carries a 2-hop snap's BOTH links' evidence + confidence back to
        origin (the acceptance test). Non-mutating (read-time, reversible).
        """
        return SnapChain(edges=(edge, *self.edges))

    @property
    def origin_evidence(self) -> SnapEvidence | None:
        """The original-extraction evidence at the far (origin) end of the chain."""
        return self.edges[-1].match_evidence if self.edges else None

    def compounded_confidence(
        self,
        *,
        mode: str = COMPOUND_PRODUCT,
        per_hop_decay: float = DEFAULT_PER_HOP_DECAY,
    ) -> float:
        """The chain's effective confidence — compounded + per-hop decayed (#3).

        An empty chain (no snap — a direct/own field) is fully certain (``1.0``).
        Otherwise each hop contributes ``snap_confidence · per_hop_decay``:

          * ``PRODUCT`` — the product of every hop's decayed contribution (the
            default; independent per-hop failure compounds multiplicatively).
          * ``WEAKEST_LINK`` — the minimum decayed contribution (a chain is only as
            strong as its least-certain hop).

        Either way the result is STRICTLY monotone in hop count for fixed per-hop
        confidence (``direct 1.0 > 1-hop > 2-hop > …``), which is the #3 guarantee.
        """
        if not self.edges:
            return 1.0
        contributions = [e.snap_confidence * per_hop_decay for e in self.edges]
        if mode == COMPOUND_WEAKEST_LINK:
            # weakest-link still attenuates by hop count (a longer chain has more
            # boundaries to be the weakest at), so the strict-monotone #3 ordering holds.
            return min(contributions) * (per_hop_decay ** (len(self.edges) - 1))
        product = 1.0
        for c in contributions:
            product *= c
        return product

    def to_dict(self) -> dict:
        return {
            "hops": self.hops,
            "is_multihop": self.is_multihop,
            "edges": [e.to_dict() for e in self.edges],
            "origin_evidence": self.origin_evidence.to_dict() if self.origin_evidence else None,
        }


def capped_below_floor(
    confidence: float, *, floor: float = DEFAULT_CONFIDENCE_FLOOR
) -> bool:
    """Is a (compounded) confidence below the floor → cap/flag, not fact (#4)?"""
    return confidence < floor
