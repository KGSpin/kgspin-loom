"""Loom stitcher — the cross-corpus join + earned-evidence / frequency guards.

The join algorithm (:mod:`kgspin_loom.stitch.naive_join`) is ported from an
internal prototype. :mod:`kgspin_loom.stitch.repository` adapts the I/O so the
join operates over entities/relationships in an injected store (BULK fetches,
never per-pair N+1 lookups) instead of in-memory JSON dicts.
"""

from kgspin_loom.stitch.naive_join import (
    Graph,
    JoinGuard,
    JoinPolicy,
    JoinStatistics,
    NearMiss,
    NodeIndex,
    StitchSpec,
    StitchedPath,
    canonical_predicate,
    has_intrinsic_casing_evidence,
    join_statistics,
    key_normalize,
    near_misses,
    normalize_surface,
    stitch_two_hop,
    surface_graph_frequency,
)

__all__ = [
    "Graph",
    "JoinGuard",
    "JoinPolicy",
    "JoinStatistics",
    "NearMiss",
    "NodeIndex",
    "StitchSpec",
    "StitchedPath",
    "canonical_predicate",
    "has_intrinsic_casing_evidence",
    "join_statistics",
    "key_normalize",
    "near_misses",
    "normalize_surface",
    "stitch_two_hop",
    "surface_graph_frequency",
]
