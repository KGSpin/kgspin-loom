"""kgspin-loom write gate — the safe `uncorroborated → corroborated` path.

The cross-corpus world-graph's only sanctioned promotion path. A proposed promotion
set goes through a mutation-set **Dry-Run** that emits an aggregate-only
**Blast-Radius Report** before any write, a **circuit breaker** that rejects
over-size / over-depth / cyclic proposals fail-closed, **constructor-enforced**
status transitions that require recorded evidence + **validated** provenance (no
spoofing), and an **idempotent, reversible** execution context manager whose
rollback re-raises rather than masks.

This package is DOMAIN-PURE: no SurrealQL / engine syntax. All
reads/writes route through :class:`~kgspin_loom.gate.repository.GraphRepository`;
the SurrealDB adapter uses only the typed injected store client
methods (where the SurrealQL lives).
"""

from __future__ import annotations

from kgspin_loom.gate.audit_sink import AppendOnlyAuditSink
from kgspin_loom.gate.dry_run import (
    BlastRadiusReport,
    CircuitBreakerConfig,
    DryRunAnalyzer,
    MutationOp,
    MutationPlan,
    Promotion,
    check_circuit,
    set_signature,
)
from kgspin_loom.gate.edge_transition import (
    ALLOWED_TRANSITIONS,
    AUTHORITATIVE,
    CORROBORATED,
    UNCORROBORATED,
    EdgeTransition,
    TransitionError,
    ValidatedTransition,
    validated_transition,
)
from kgspin_loom.gate.projection import (
    ReconciliationDriftError,
    ReconciliationReport,
    edge_born_authoritative,
    project_edge_corroboration,
    rederive_incident_edges,
    reconcile_edge_corroboration,
)
from kgspin_loom.gate.executor import (
    GatedPromotionExecutor,
    RollbackError,
    WriteGateError,
)
from kgspin_loom.gate.registry import (
    DEFAULT_REGISTRY_PATH,
    UNHASHED_SENTINEL,
    BundleRecord,
    BundleRegistry,
    ProvenanceValidationError,
    bundle_content_hash,
    validate_provenance,
)
from kgspin_loom.gate.repository import (
    GraphRepository,
    InMemoryGraphRepository,
    SurrealGraphRepository,
)

__all__ = [
    # dry-run + blast radius
    "Promotion",
    "MutationOp",
    "MutationPlan",
    "BlastRadiusReport",
    "DryRunAnalyzer",
    "CircuitBreakerConfig",
    "check_circuit",
    "set_signature",
    # transitions
    "EdgeTransition",
    "ValidatedTransition",
    "validated_transition",
    "TransitionError",
    "ALLOWED_TRANSITIONS",
    "UNCORROBORATED",
    "AUTHORITATIVE",
    "CORROBORATED",
    # denormalized edge projection
    "project_edge_corroboration",
    "edge_born_authoritative",
    "reconcile_edge_corroboration",
    "rederive_incident_edges",
    "ReconciliationReport",
    "ReconciliationDriftError",
    # registry / provenance validation
    "BundleRegistry",
    "BundleRecord",
    "validate_provenance",
    "ProvenanceValidationError",
    "bundle_content_hash",
    "UNHASHED_SENTINEL",
    "DEFAULT_REGISTRY_PATH",
    # repository
    "GraphRepository",
    "InMemoryGraphRepository",
    "SurrealGraphRepository",
    # audit sink + executor
    "AppendOnlyAuditSink",
    "GatedPromotionExecutor",
    "WriteGateError",
    "RollbackError",
]
