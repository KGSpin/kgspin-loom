"""Loom builder — the generic world-graph builder + investigation scorer.

The deterministic core — the caps, the World assembly + bounded serialization,
and the investigation-worthiness SCORER — stands up self-contained in loom over
an injected store client. It names **no domain**: which lenses stitch and which SIC
classes a world admits arrive as data (the ``stitch_pair`` / the world
definition), supplied from outside. The world-definition REGISTRY
itself is a domain instance and lives in the calling application, not here.
"""

from kgspin_loom.build.world_graph import (
    VERIFIED_CLASSES,
    World,
    assemble_world,
    build_world_from_corpus,
    serialize_world,
    source_from_collapsed_triples,
    source_from_edge_list,
)
from kgspin_loom.build.scorer import (
    SCORER_SIGNAL_WEIGHTS,
    investigation_candidates,
    score_edge,
)
from kgspin_loom.build.caps import resolve_caps
from kgspin_loom.build.builder import BuilderDeps, check_membership
from kgspin_loom.build.entity_resolution import (
    CanonicalizationReport,
    MergeRecord,
    PairwiseMergeAudit,
    build_pairs_from_groups,
    canonicalize_world,
    pairwise_merge_precision,
)

__all__ = [
    "VERIFIED_CLASSES",
    "World",
    "assemble_world",
    "build_world_from_corpus",
    "serialize_world",
    "source_from_collapsed_triples",
    "source_from_edge_list",
    "CanonicalizationReport",
    "MergeRecord",
    "PairwiseMergeAudit",
    "build_pairs_from_groups",
    "canonicalize_world",
    "pairwise_merge_precision",
    "SCORER_SIGNAL_WEIGHTS",
    "investigation_candidates",
    "score_edge",
    "resolve_caps",
    "BuilderDeps",
    "check_membership",
]
