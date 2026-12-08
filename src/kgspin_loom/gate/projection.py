"""The denormalized edge-corroboration projection.

loom treats an edge's ``corroboration_status`` as a **denormalized
projection of its two endpoints' corroboration tiers** — NOT an independent edge
trust claim. (Note: edge ``AUTHORITATIVE`` ≠ "the relationship is
true"; no consumer reads edge corroboration as edge-truth. The edge-CLAIM truth axis
is the separate, reserved ``verification_status`` in
:mod:`kgspin_loom.provenance.contract`.)

The projection rule::

    project(subject, object) = AUTHORITATIVE            if the edge is born-authoritative
                             = min(subject, object)     otherwise   (rank-min)

with ``None ≡ UNCORROBORATED`` (fail-safe) and ordering by the shared
:attr:`CorroborationStatus.rank` — never the alphabetical wire string.

**The edge born-authoritative signal.** A *relationship*
row carries a born-authoritative signal IFF its ``extraction_class`` is a
verified-backbone class (``deterministic`` / ``curated``) — the same signal
:func:`kgspin_loom.build.world_graph.corroboration_status_for_class` uses for the
node tier. An edge with NO such class is NOT born-authoritative and derives purely
from ``min(endpoints)``. So the ``AUTHORITATIVE-iff-born`` branch is live for the
verified backbone and ``min(endpoints)`` governs everything else — not dead, not
guessed.

This module is DB-agnostic (no SurrealQL). Reads/writes go through the
:class:`~kgspin_loom.gate.repository.GraphRepository`; the SINGLE writer stays
``set_edge_status``. Endpoint tiers + endpoint ids are supplied by injected
callables so the maintenance works against any conforming substrate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from kgspin_interface.graph_store import CorroborationStatus

from kgspin_loom.corroboration import coerce_corroboration_status
from kgspin_loom.gate.audit_sink import AppendOnlyAuditSink
from kgspin_loom.gate.repository import GraphRepository

# The relationship-row born-authoritative classes — the verified backbone,
# mirroring kgspin_loom.build.world_graph.VERIFIED_CLASSES (kept local so the gate
# stays domain-pure / no heavy build import).
EDGE_BORN_AUTHORITATIVE_CLASSES: frozenset[str] = frozenset({"deterministic", "curated"})

# A callable returning an edge's two endpoint corroboration tiers (subject, object).
EndpointStatus = Callable[[dict], "tuple[object | None, object | None]"]
# A callable returning an edge's two endpoint ids (subject_id, object_id).
EndpointIds = Callable[[dict], "tuple[str, str]"]
# A callable deciding whether an edge is born-authoritative.
BornFn = Callable[[dict], bool]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def edge_born_authoritative(edge: dict) -> bool:
    """True iff the relationship row is born-authoritative.

    The signal IS the verified-backbone ``extraction_class`` (deterministic /
    curated). No such class ⇒ not born-authoritative ⇒ the edge derives purely from
    ``min(endpoints)``.
    """
    return (edge.get("extraction_class") or "") in EDGE_BORN_AUTHORITATIVE_CLASSES


def project_edge_corroboration(
    subject_status: object | None,
    object_status: object | None,
    *,
    born_authoritative: bool = False,
) -> CorroborationStatus:
    """The denormalized edge projection of its two endpoints.

    ``AUTHORITATIVE`` iff the edge is born-authoritative, else the rank-``min`` of the
    two endpoint tiers (``None ≡ UNCORROBORATED``, the fail-safe floor). Ordering is
    by :attr:`CorroborationStatus.rank` — the single shared source of truth.
    """
    if born_authoritative:
        return CorroborationStatus.AUTHORITATIVE
    s = coerce_corroboration_status(subject_status) or CorroborationStatus.UNCORROBORATED
    o = coerce_corroboration_status(object_status) or CorroborationStatus.UNCORROBORATED
    return s if s.rank <= o.rank else o


# ── the reconciliation sweep ──────────────────────────────────────────────────
class ReconciliationDriftError(RuntimeError):
    """Non-zero edge-projection drift detected — the defined CI-failing action.

    Drift is NOT a silent count: the sweep raises so
    CI fails / an alert fires. References rel_ids + aggregate counts only (never raw
    payload / PII).
    """


@dataclass(frozen=True)
class ReconciliationReport:
    """AGGREGATE result of a reconciliation sweep (counts + drifting rel_ids only)."""

    edges_checked: int
    drift_count: int
    repaired_count: int
    drifting_rel_ids: tuple[str, ...] = ()
    by_expected: dict[str, int] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return self.drift_count == 0

    def as_dict(self) -> dict:
        return {
            "edges_checked": self.edges_checked,
            "drift_count": self.drift_count,
            "repaired_count": self.repaired_count,
            "drifting_rel_ids": list(self.drifting_rel_ids),
            "by_expected": self.by_expected,
            "clean": self.clean,
        }


def reconcile_edge_corroboration(
    repo: GraphRepository,
    endpoint_status: EndpointStatus,
    *,
    born: BornFn = edge_born_authoritative,
    audit_sink: AppendOnlyAuditSink | None = None,
    run_id: str = "reconcile",
    raise_on_drift: bool = True,
    repair: bool = False,
    provenance: dict | None = None,
    now_fn: Callable[[], datetime] = _utcnow,
) -> ReconciliationReport:
    """Assert every edge's ``corroboration_status == project(endpoints)``.

    Scans all edges, recomputes the projection from each edge's endpoint tiers, and
    counts DRIFT (stored value ≠ projection). The drift count + per-expected tally go
    to the audit sink; the aggregate report carries no raw payload. The
    sweep has a DEFINED ACTION on drift: when ``raise_on_drift`` (default) a non-zero
    drift raises :class:`ReconciliationDriftError` (CI fails / alerts) — never a
    silent count. With ``repair=True`` each drifting edge is rewritten to its
    projection via the single ``set_edge_status`` writer first (self-healing), so a
    clean report can follow; ``provenance`` is stamped on those repair writes.
    """
    checked = 0
    drifting: list[str] = []
    repaired = 0
    by_expected: dict[str, int] = {}
    prov = provenance or {}
    for edge in repo.scan_edges():
        checked += 1
        rid = edge.get("rel_id", "")
        subj, obj = endpoint_status(edge)
        expected = str(project_edge_corroboration(subj, obj, born_authoritative=born(edge)))
        current = edge.get("corroboration_status") or str(CorroborationStatus.UNCORROBORATED)
        if current == expected:
            continue
        drifting.append(rid)
        by_expected[expected] = by_expected.get(expected, 0) + 1
        if audit_sink is not None:
            audit_sink.append({
                "kind": "reconcile_drift", "run_id": run_id, "rel_id": rid,
                "from_status": current, "to_status": expected,
                "timestamp": now_fn().isoformat(),
                "outcome": "repaired" if repair else "detected",
            })
        if repair:
            repo.set_edge_status(rid, status=expected, provenance=dict(prov), evidence=[])
            repaired += 1
    report = ReconciliationReport(
        edges_checked=checked, drift_count=len(drifting), repaired_count=repaired,
        drifting_rel_ids=tuple(drifting), by_expected=by_expected,
    )
    if raise_on_drift and not repair and report.drift_count:
        raise ReconciliationDriftError(
            f"edge-corroboration drift detected: {report.drift_count}/{checked} edges "
            f"diverge from their endpoint projection (rel_ids={drifting[:20]}"
            f"{'…' if len(drifting) > 20 else ''}) — the sweep fails on drift rather than tolerating it"
        )
    return report


# ── the unmerge demotion / re-resolve obligation ──────────────────────────────
def incident_edges(repo: GraphRepository, entity_id: str, endpoint_ids: EndpointIds) -> list[dict]:
    """Every edge incident to ``entity_id`` (subject OR object) — the re-derive set."""
    out: list[dict] = []
    for edge in repo.scan_edges():
        s, o = endpoint_ids(edge)
        if entity_id in (s, o):
            out.append(edge)
    return out


def rederive_incident_edges(
    repo: GraphRepository,
    entity_id: str,
    endpoint_status: EndpointStatus,
    endpoint_ids: EndpointIds,
    *,
    born: BornFn = edge_born_authoritative,
    provenance: dict | None = None,
    audit_sink: AppendOnlyAuditSink | None = None,
    run_id: str = "rederive",
    now_fn: Callable[[], datetime] = _utcnow,
) -> list[tuple[str, str, str]]:
    """Re-derive (and rewrite) the projection of every edge incident to ``entity_id``.

    The demotion obligation: when an unmerge / re-resolve changes an
    entity's corroboration tier, its incident edges must NOT silently drift. This
    re-projects each from its (now-changed) endpoints and writes the new value through
    the SINGLE ``set_edge_status`` writer — a LOWERED value (a genuine demotion) is
    written too, since the projection is not the monotone evidence ladder. Returns the
    list of ``(rel_id, old, new)`` changes (no-ops omitted); each is audited.
    """
    prov = provenance or {}
    changes: list[tuple[str, str, str]] = []
    for edge in incident_edges(repo, entity_id, endpoint_ids):
        rid = edge.get("rel_id", "")
        subj, obj = endpoint_status(edge)
        new = str(project_edge_corroboration(subj, obj, born_authoritative=born(edge)))
        old = edge.get("corroboration_status") or str(CorroborationStatus.UNCORROBORATED)
        if new == old:
            continue
        repo.set_edge_status(rid, status=new, provenance=dict(prov), evidence=[])
        changes.append((rid, old, new))
        if audit_sink is not None:
            audit_sink.append({
                "kind": "rederive", "run_id": run_id, "rel_id": rid,
                "source_entity_id": entity_id, "from_status": old, "to_status": new,
                "timestamp": now_fn().isoformat(), "outcome": "rederived",
            })
    return changes
