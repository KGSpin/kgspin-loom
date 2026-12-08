"""kgspin-loom snapping layer — conservative-exact-first master resolution.

Resolves extracted entity surfaces to canonical master records (company / clinical /
private-company master list) so cross-corpus joins ride canonical identity, not raw surface strings. The
pipeline is read-mostly and runs here in **propose/measure mode**: it emits snap
*proposals + metrics*, never a live-graph write (that mutation is gated behind
the Dry-Run Blast-Radius gate).

Default policy is SAFE — Tier-0 EXACT only (:class:`SnapConfig`); generic-term false
bridges are eliminated by construction (exact identity-key match + master_type filter). FUZZY (Tier-1) is opt-in, deterministic, and calibrated.
"""

from __future__ import annotations

from kgspin_loom.snapping.audit import (
    AUDIT_PROTOCOL,
    PrecisionReadout,
    blast_radius,
    precision_from_audit,
    recall_readout,
    sample_for_audit,
    stratified_precision,
    wilson_interval,
)
from kgspin_loom.snapping.bridged_view import BridgedEntityView, bridge_resolution
from kgspin_loom.snapping.candidates import (
    InMemoryCandidateProvider,
    MasterRowSpec,
    SurrealCandidateProvider,
    load_fixture_masters,
    master_candidate_from_row,
    most_frequent_surfaces,
    unicorn_candidate,
)
from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.engine import SnappingEngine
from kgspin_loom.snapping.port_candidates import (
    PortCandidateProvider,
    entity_to_master_candidate,
    index_masters,
)
from kgspin_loom.snapping.origin import (
    InheritedEdge,
    InheritedEdgeSpec,
    OriginBridgedView,
    OriginGraphIndex,
    OriginMaster,
    OriginSnapConfig,
    OriginSnapper,
)
from kgspin_loom.snapping.readtime import ReadTimeSnapper
from kgspin_loom.snapping.search import SearchResults, sectioned_search
from kgspin_loom.snapping.snap_chain import (
    SnapChain,
    SnapEdge,
    SnapEvidence,
    capped_below_floor,
)
from kgspin_loom.snapping.trust import (
    AUTHORITATIVE_METHODS,
    TrustedField,
    TrustPolicy,
    authority_of,
    default_trust_policy,
    render_inherited_fields,
)
from kgspin_loom.snapping.io import (
    LiveGraphWriteBlocked,
    ReadOnlyGuardClient,
    ShadowWriter,
    dry_run,
)
from kgspin_loom.snapping.matchers import (
    ExactMatcher,
    FuzzyMatcher,
    calibrate,
    jaro_winkler,
    levenshtein,
)
from kgspin_loom.snapping.models import AuditResult, MasterCandidate, Resolution

__all__ = [
    # engine + config
    "SnappingEngine",
    "SnapConfig",
    # models
    "MasterCandidate",
    "Resolution",
    "AuditResult",
    # candidate providers
    "InMemoryCandidateProvider",
    "SurrealCandidateProvider",
    "PortCandidateProvider",
    "entity_to_master_candidate",
    "index_masters",
    "MasterRowSpec",
    "master_candidate_from_row",
    "unicorn_candidate",
    "load_fixture_masters",
    "most_frequent_surfaces",
    # read-time snapping over the port
    "ReadTimeSnapper",
    "BridgedEntityView",
    "bridge_resolution",
    # N-1 origin-graph master-snap
    "OriginSnapper",
    "OriginGraphIndex",
    "OriginMaster",
    "OriginBridgedView",
    "OriginSnapConfig",
    "InheritedEdge",
    "InheritedEdgeSpec",
    "SnapChain",
    "SnapEdge",
    "SnapEvidence",
    "capped_below_floor",
    # trust (positive allowlist — AXIS B)
    "AUTHORITATIVE_METHODS",
    "TrustPolicy",
    "TrustedField",
    "authority_of",
    "default_trust_policy",
    "render_inherited_fields",
    # store-backed sectioned search
    "SearchResults",
    "sectioned_search",
    # matchers
    "ExactMatcher",
    "FuzzyMatcher",
    "calibrate",
    "jaro_winkler",
    "levenshtein",
    # io / dry-run gate
    "ShadowWriter",
    "ReadOnlyGuardClient",
    "LiveGraphWriteBlocked",
    "dry_run",
    # audit
    "AUDIT_PROTOCOL",
    "PrecisionReadout",
    "blast_radius",
    "stratified_precision",
    "precision_from_audit",
    "recall_readout",
    "sample_for_audit",
    "wilson_interval",
]
