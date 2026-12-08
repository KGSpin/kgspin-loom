"""Cross-type entity resolution — conservative master snapping for the GoG bridge.

Safely snaps cross-type surfaces of ONE real-world
entity (``COMPANY|nvidia`` + ``RESEARCH_LAB|nvidia``) onto a single master
``canonical_id`` so the graph-of-graphs bridge stitches corpora that disagree on
TYPE — without any hard-coded domain logic. The pieces:

  * :mod:`~kgspin_loom.snapping.type_policy` (re-exported) — the DATA-DRIVEN
    type-compatibility policy, injected by the caller.
  * :class:`CrossTypeSnapper` — conservative exact-identity cross-type snapper,
    gated by the policy; rejects incompatible classes like FOOD vs COMPANY.
  * :class:`MergeLineage` / :class:`MergeLineageLog` — reversible merge lineage so
    a flagged false merge is undone with no residue.
  * :func:`apply_snaps` / :func:`bridge_key` — feed the snapped master ids into the
    bridge/dedup seam.
  * :mod:`~kgspin_loom.stitch.er.audit` — the corrected merge-precision DS gate
    (point >=0.98 AND Wilson LB >=0.95 at n>=100) + gold-density + normalization-
    artifact checks.
"""

from __future__ import annotations

from kgspin_loom.snapping.type_policy import (
    TypeCompatibilityPolicy,
    default_policy,
    load_type_compatibility,
)
from kgspin_loom.stitch.er.audit import (
    AuditedSnap,
    CrossTypeGateResult,
    GateVerdict,
    build_dual_corpus_worklist,
    evaluate_gate,
    gold_density_readout,
    normalization_artifact_scan,
)
from kgspin_loom.stitch.er.bridge import apply_snaps, bridge_key, revert_snaps
from kgspin_loom.stitch.er.lineage import (
    MergeLineage,
    MergeLineageLog,
    canonical_key_for,
)
from kgspin_loom.stitch.er.snapper import (
    CrossTypeRejection,
    CrossTypeSnap,
    CrossTypeSnapper,
    PeerSurface,
)

__all__ = [
    # policy
    "TypeCompatibilityPolicy",
    "load_type_compatibility",
    "default_policy",
    # snapper
    "CrossTypeSnapper",
    "PeerSurface",
    "CrossTypeSnap",
    "CrossTypeRejection",
    # lineage
    "MergeLineage",
    "MergeLineageLog",
    "canonical_key_for",
    # bridge
    "apply_snaps",
    "revert_snaps",
    "bridge_key",
    # audit
    "evaluate_gate",
    "AuditedSnap",
    "CrossTypeGateResult",
    "GateVerdict",
    "gold_density_readout",
    "normalization_artifact_scan",
    "build_dual_corpus_worklist",
]
