"""kgspin-loom SDK — the one public import surface for other packages.

Every name other packages import from loom today, plus the public seams
loom offers, re-exported from one module. Each name keeps its original import
path (nothing moved); this module only re-exports. Import from here::

    from kgspin_loom.sdk import AssemblyIndex, resolve_view, MergePolicy

Every class/function carries its own docstring; constants (which cannot carry
``__doc__``) are documented in :data:`CONSTANT_DOCS`. ``docs/ENTRY-POINTS.md`` is
generated from this module (``kgspin-loom-entry-points build``) and a test fails
when a name is undocumented or the document is stale.

Two names are adjusted for the flat namespace:

* ``Provenance`` is :class:`kgspin_loom.ingest.batch_runner.Provenance`; the
  world-graph manifest's class :class:`kgspin_loom.models.manifest.Provenance` is
  exported as ``ManifestProvenance``.
* ``service`` is the module :mod:`kgspin_loom.engine.service` (imported as a
  module by applications); its functions are also exported by name.

Groups: *imported today* (names calling applications already import) and
*offered* (loom's documented seams no caller imports by name yet).
"""

from __future__ import annotations

# ── imported today ────────────────────────────────────────────────────────────
from kgspin_loom.api.graph_cache import GraphCacheQuery
from kgspin_loom.api.sse.expansion import (
    KEEPALIVE_INTERVAL_SECONDS,
    SSE_IDLE_TIMEOUT_SECONDS,
    keepalive_comment,
    sse_event,
)
from kgspin_loom.corroboration import Corroborator
from kgspin_loom.engine import service
from kgspin_loom.engine.assembly import AssemblyIndex, bridge_key, resolve_view
from kgspin_loom.engine.cache import open_pinned_view, resolve_live_view
from kgspin_loom.engine.components import (
    BridgeGapReport,
    ComponentLabeling,
    bridge_gap_report,
    components,
    simulate_admission,
)
from kgspin_loom.engine.config import BridgeGapConfig, GoGConfig
from kgspin_loom.engine.corroboration_propagation import SIGNAL_CCA, SIGNAL_RIS
from kgspin_loom.engine.expansion import ExpansionEngine
from kgspin_loom.engine.holistic_scorer import (
    DEFAULT_EXTRACTION_CONF,
    DEFAULT_SOURCE_PRIOR,
    PIPELINE_VERSION,
    SCORER_VERSION,
    CalibrationMap,
    calibration_key,
    score_entity,
    score_relationship,
)
from kgspin_loom.engine.lenses import ANY_ENTITY_BRIDGE, BridgeRule
from kgspin_loom.engine.manifest_store import SourceGraphSwapError
from kgspin_loom.engine.merge_policy import SIGNAL_NONMASTER_EXACT, MergePolicy, MergeTier
from kgspin_loom.engine.service import (
    assemble_index,
    grow_live,
    iter_expansion_frames,
    make_engine,
    snap_world,
)
from kgspin_loom.eval.wilson_lb import wilson_lower_bound
from kgspin_loom.incidence import (
    GraphRef,
    fingerprint_universe,
    resolve_incidences,
    stitch_score,
)
from kgspin_loom.ingest.batch_runner import IngestSource, Provenance
from kgspin_loom.models.manifest import Provenance as ManifestProvenance
from kgspin_loom.models.manifest import STATUS_COMPLETE, WorldGraphManifest, new_wg_id
from kgspin_loom.schemas.export import ShadowExportRecord
from kgspin_loom.snapping.config import (
    SNAP_EXACT_NAME,
    SNAP_EXACT_STRONG_ALIAS,
    SNAP_FUZZY_NAME,
    SnapConfig,
    snap_method_for_key_type,
)
from kgspin_loom.snapping.normalize import (
    NormalizationPolicy,
    load_normalization_policy,
    scoped_policy,
)
from kgspin_loom.snapping.origin import OriginSnapper
from kgspin_loom.snapping.readtime import ReadTimeSnapper
from kgspin_loom.snapping.snap_chain import (
    DEFAULT_CONFIDENCE_FLOOR,
    DEFAULT_PER_HOP_DECAY,
    SnapChain,
    SnapEdge,
    SnapEvidence,
    capped_below_floor,
)
from kgspin_loom.snapping.trust import TrustPolicy
from kgspin_loom.snapping.type_policy import TypeCompatibilityPolicy, load_type_compatibility
from kgspin_loom.stitch.naive_join import normalize_surface

# ── offered (public seams; no repo imports them by name yet) ──────────────────
from kgspin_loom._api_loom import LoomAPI, MasterTableSpec
from kgspin_loom.build.world_graph import assemble_world, serialize_world
from kgspin_loom.engine.corroboration_propagation import corroborate_node
from kgspin_loom.engine.merge_policy import cluster_view_by_policy
from kgspin_loom.engine.service import build_world_graph
from kgspin_loom.ingest import run_ingestion_batch
from kgspin_loom.snapping.engine import SnappingEngine
from kgspin_loom.stitch.naive_join import StitchSpec, stitch_two_hop

# ``__all__`` is a literal list so linters (ruff F401) see the re-exports.
__all__ = [
    "GraphCacheQuery",
    "KEEPALIVE_INTERVAL_SECONDS", "SSE_IDLE_TIMEOUT_SECONDS", "keepalive_comment", "sse_event",
    "Corroborator",
    "service", "assemble_index", "grow_live", "iter_expansion_frames", "make_engine", "snap_world",
    "AssemblyIndex", "bridge_key", "resolve_view",
    "open_pinned_view", "resolve_live_view",
    "BridgeGapReport", "ComponentLabeling", "bridge_gap_report", "components", "simulate_admission",
    "BridgeGapConfig", "GoGConfig",
    "SIGNAL_CCA", "SIGNAL_RIS",
    "ExpansionEngine",
    "DEFAULT_EXTRACTION_CONF", "DEFAULT_SOURCE_PRIOR", "PIPELINE_VERSION", "SCORER_VERSION",
    "CalibrationMap", "calibration_key", "score_entity", "score_relationship",
    "ANY_ENTITY_BRIDGE", "BridgeRule",
    "SourceGraphSwapError",
    "SIGNAL_NONMASTER_EXACT", "MergePolicy", "MergeTier",
    "wilson_lower_bound",
    "GraphRef", "fingerprint_universe", "resolve_incidences", "stitch_score",
    "IngestSource", "Provenance",
    "ManifestProvenance", "STATUS_COMPLETE", "WorldGraphManifest", "new_wg_id",
    "ShadowExportRecord",
    "SNAP_EXACT_NAME", "SNAP_EXACT_STRONG_ALIAS", "SNAP_FUZZY_NAME", "SnapConfig",
    "snap_method_for_key_type",
    "NormalizationPolicy", "load_normalization_policy", "scoped_policy",
    "OriginSnapper",
    "ReadTimeSnapper",
    "DEFAULT_CONFIDENCE_FLOOR", "DEFAULT_PER_HOP_DECAY", "SnapChain", "SnapEdge", "SnapEvidence",
    "capped_below_floor",
    "TrustPolicy",
    "TypeCompatibilityPolicy", "load_type_compatibility",
    "normalize_surface",
]

#: Names calling applications import today.
IMPORTED: tuple[str, ...] = tuple(__all__)

__all__ += [
    "run_ingestion_batch",
    "LoomAPI", "MasterTableSpec",
    "cluster_view_by_policy",
    "corroborate_node",
    "assemble_world", "serialize_world",
    "stitch_two_hop", "StitchSpec",
    "SnappingEngine",
    "build_world_graph",
]

#: Loom's documented public seams that no repo imports by name yet.
OFFERED: tuple[str, ...] = tuple(__all__[len(IMPORTED):])

#: Documentation for exported values that cannot carry ``__doc__`` (constants
#: and module-level instances). Wording follows the comment at each definition.
CONSTANT_DOCS: dict[str, str] = {
    "KEEPALIVE_INTERVAL_SECONDS":
        "SSE keep-alive cadence in seconds the serving stack must honor for expansion streams "
        "(kgspin_loom.api.sse.expansion).",
    "SSE_IDLE_TIMEOUT_SECONDS":
        "SSE idle timeout in seconds the serving stack must honor for expansion streams "
        "(kgspin_loom.api.sse.expansion).",
    "SIGNAL_CCA":
        "Stable wire label 'CCA' (Cross-Corpus Agreement): the same canonical_id appears in >=2 "
        "distinct corpora "
        "(kgspin_loom.engine.corroboration_propagation).",
    "SIGNAL_RIS":
        "Stable wire label 'RIS' (Repeated-Independent-Source): the same canonical_id is asserted "
        "by repeated independent (syndication-de-duped) sources "
        "(kgspin_loom.engine.corroboration_propagation).",
    "SCORER_VERSION":
        "Identity stamp of the holistic scorer's composition, carried on every score so a stored "
        "value is reproducible; bumped on any change (kgspin_loom.engine.holistic_scorer).",
    "PIPELINE_VERSION":
        "Pipeline generation stamp carried in the calibration key "
        "(kgspin_loom.engine.holistic_scorer).",
    "DEFAULT_EXTRACTION_CONF":
        "Conservative extraction-confidence default (0.5, never 1.0) when a relationship row "
        "records none (kgspin_loom.engine.holistic_scorer).",
    "DEFAULT_SOURCE_PRIOR":
        "Neutral per-source prior (0.5) a single-source entity sits at; noisy-OR over independent "
        "sources raises it (kgspin_loom.engine.holistic_scorer).",
    "ANY_ENTITY_BRIDGE":
        "The permissive default BridgeRule: any shared canonical entity bridges (the parity / "
        "no-op lens) (kgspin_loom.engine.lenses).",
    "SIGNAL_NONMASTER_EXACT":
        "Signal kind for the non-master normalized-exact merge rung; admitted at permissive tiers, "
        "excluded at STRICT, never baked into a tier by loom (kgspin_loom.engine.merge_policy).",
    "STATUS_COMPLETE":
        "World-graph lifecycle status 'complete': the frontier drained within bounds "
        "(kgspin_loom.models.manifest).",
    "SNAP_EXACT_NAME":
        "Snap-method label 'exact:name' — canonical-surface exact match, Tier 0 "
        "(kgspin_loom.snapping.config).",
    "SNAP_EXACT_STRONG_ALIAS":
        "Snap-method label 'exact:strong_alias' — exact match on a strong alias, Tier 0 "
        "(kgspin_loom.snapping.config).",
    "SNAP_FUZZY_NAME":
        "Snap-method label 'fuzzy:name' — Tier-1 fuzzy match, gated and opt-in "
        "(kgspin_loom.snapping.config).",
    "DEFAULT_CONFIDENCE_FLOOR":
        "Compounded-confidence floor (0.5) below which a multi-hop snap is capped/flagged rather "
        "than inherited as fact (kgspin_loom.snapping.snap_chain).",
    "DEFAULT_PER_HOP_DECAY":
        "Per-hop confidence decay factor (0.9) multiplied in at each entity-resolution hop "
        "(kgspin_loom.snapping.snap_chain).",
}
