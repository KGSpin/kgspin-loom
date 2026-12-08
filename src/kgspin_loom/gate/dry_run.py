"""Mutation-set Dry-Run + Blast-Radius Report.

Given a proposed promotion set, compute EXACTLY which edges will change — and emit
a concrete blast-radius report — *before* any write occurs. Three load-bearing
guarantees:

  * **Bounded memory.** The analyzer never loads a
    whole graph segment. Edges are fetched batched (``repo.get_edges`` — one query
    per page, no N+1) and the working set is bounded by the mutation set, which is
    itself capped by the circuit breaker below. There is no ``fetch_all`` here.

  * **Hard upper-bound circuit breaker, fail-closed.** Before any
    edge is fetched or processed, :func:`check_circuit` rejects an anomalously large
    set, an over-deep cascade, or a CYCLIC proposal. Cycle/depth detection uses an
    EXPLICIT iterative DFS with a hard depth cap (:data:`CircuitBreakerConfig.max_depth`)
    — a cyclic proposal can never recurse the interpreter into an OOM. A trip ⇒
    ``passed=False`` and ``deep_processing_ran=False`` (explicit rejection).

  * **Aggregate-only report.** :class:`BlastRadiusReport` carries only
    COUNTS — per predicate, per status, per bundle id, schema-validation tallies,
    reversibility metrics. It dumps NO raw entity attributes / node payloads / PII.
    The raw per-edge detail goes to the access-controlled append-only audit sink
    (:mod:`kgspin_loom.gate.audit_sink`), never STDOUT.

Each changing promotion yields a :class:`MutationOp` carrying BOTH its forward value
and its **inverse** (the prior status) — the reversibility metric the executor
behaviorally consumes to roll back (no dead "potential change" logic).

Domain-pure: no SurrealQL. Reads/writes go through :class:`~kgspin_loom.gate.repository.GraphRepository`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from kgspin_loom.gate.edge_transition import (
    CORROBORATED,
    UNCORROBORATED,
    EdgeTransition,
    TransitionError,
)
from kgspin_loom.gate.registry import BundleRegistry, ProvenanceValidationError, validate_provenance
from kgspin_loom.gate.repository import GraphRepository
from kgspin_loom.ingest.batch_runner import Provenance
from kgspin_loom.relation_direction import canonical_endpoints, is_undirected


# ── the proposed promotion (input) ────────────────────────────────────────────
@dataclass(frozen=True)
class Promotion:
    """A proposed advance of one edge's ``corroboration_status`` (the dry-run input).

    ``depends_on`` lists other promotions in the set this one cascades from — the
    edges of the dependency graph the circuit breaker walks for depth/cycle safety.
    ``evidence`` is the recorded corroborating evidence (e.g. the canonical master
    id + snap_method); ``bundle_content_hash`` is the claimed hash validated against
    the known-bundle registry.
    """

    rel_id: str
    provenance: Provenance
    to_status: str = CORROBORATED
    evidence: tuple[str, ...] = ()
    bundle_content_hash: str | None = None
    depends_on: tuple[str, ...] = ()


# ── the computed mutation (output: forward + inverse for reversibility) ────────
@dataclass(frozen=True)
class MutationOp:
    rel_id: str
    field: str
    forward_value: str
    inverse_value: str          # the prior status — the executor's rollback target
    provenance: Provenance
    bundle_content_hash: str | None
    evidence: tuple[str, ...]
    predicate: str


@dataclass(frozen=True)
class MutationPlan:
    ops: tuple[MutationOp, ...]
    set_signature: str
    skipped_noops: tuple[str, ...]
    missing: tuple[str, ...]
    # ``(folded rel_id, kept rel_id)`` — a second promotion of the SAME
    # undirected fact (the reverse order of a pair already in the set). One fact, one op;
    # the fold is also counted in ``skipped_noops`` (it changes nothing the kept op
    # does not). Empty for a directed-only set.
    folded_undirected: tuple[tuple[str, str], ...] = ()

    def __len__(self) -> int:
        return len(self.ops)


# ── circuit breaker (size / depth / cycle) ────────────────────────────────────
@dataclass(frozen=True)
class CircuitBreakerConfig:
    """Hard upper bounds. A proposal exceeding any of these is rejected, fail-closed."""

    max_set_size: int = 10_000
    max_depth: int = 64


def _depth_and_cycle(adj: dict[str, tuple[str, ...]], nodes: list[str], max_depth: int):
    """Iterative DFS over the intra-set dependency graph → (reason|None, max_depth_seen).

    Explicit stack (NOT recursion) with a hard depth cap, so a cyclic or pathologically
    deep proposal trips the breaker instead of recursing the interpreter into an OOM.
    """
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {n: WHITE for n in nodes}
    in_set = set(nodes)
    max_seen = 0
    for root in nodes:
        if color[root] != WHITE:
            continue
        color[root] = GRAY
        stack = [(root, iter(adj.get(root, ())), 1)]
        max_seen = max(max_seen, 1)
        while stack:
            node, it, depth = stack[-1]
            if depth > max_depth:
                return "DEPTH_EXCEEDED", max_seen
            advanced = False
            for child in it:
                if child not in in_set:   # dep outside the proposed set → not a cascade edge
                    continue
                if color[child] == GRAY:  # back-edge into the active path → cycle
                    return "CYCLE_DETECTED", max_seen
                if color[child] == WHITE:
                    color[child] = GRAY
                    stack.append((child, iter(adj.get(child, ())), depth + 1))
                    max_seen = max(max_seen, depth + 1)
                    advanced = True
                    break
            if not advanced:
                color[node] = BLACK
                stack.pop()
    return None, max_seen


def check_circuit(promotions: list[Promotion], config: CircuitBreakerConfig):
    """Run the hard upper-bound breaker BEFORE deep processing → (reason|None, depth)."""
    if len(promotions) > config.max_set_size:
        return "SET_TOO_LARGE", 0
    adj = {p.rel_id: tuple(p.depends_on) for p in promotions}
    nodes = [p.rel_id for p in promotions]
    return _depth_and_cycle(adj, nodes, config.max_depth)


# ── the aggregate-only report ──────────────────────────────────────────────────
@dataclass(frozen=True)
class BlastRadiusReport:
    """AGGREGATE-ONLY blast radius — counts, never raw payload/PII."""

    passed: bool
    rejected_reason: str | None
    breaker_tripped: bool
    deep_processing_ran: bool
    set_signature: str
    mutation_set_size: int
    max_depth_seen: int
    edges_changed: int
    noops: int
    missing: int
    by_predicate: dict[str, int] = field(default_factory=dict)
    by_from_status: dict[str, int] = field(default_factory=dict)
    by_to_status: dict[str, int] = field(default_factory=dict)
    provenance_bundles: dict[str, int] = field(default_factory=dict)
    reversibility: dict = field(default_factory=dict)
    schema_validation: dict = field(default_factory=dict)
    undirected_folds: int = 0

    def as_dict(self) -> dict:
        out = {
            "passed": self.passed,
            "rejected_reason": self.rejected_reason,
            "breaker_tripped": self.breaker_tripped,
            "deep_processing_ran": self.deep_processing_ran,
            "set_signature": self.set_signature,
            "mutation_set_size": self.mutation_set_size,
            "max_depth_seen": self.max_depth_seen,
            "edges_changed": self.edges_changed,
            "noops": self.noops,
            "missing": self.missing,
            "by_predicate": self.by_predicate,
            "by_from_status": self.by_from_status,
            "by_to_status": self.by_to_status,
            "provenance_bundles": self.provenance_bundles,
            "reversibility": self.reversibility,
            "schema_validation": self.schema_validation,
        }
        # emitted only when a fold happened, so a directed-only report is byte-identical
        if self.undirected_folds:
            out["undirected_folds"] = self.undirected_folds
        return out

    def render(self) -> str:
        verdict = "PASS" if self.passed else f"REJECTED ({self.rejected_reason})"
        lines = [
            f"BLAST RADIUS — {verdict}  [aggregate-only; no raw payload/PII]",
            f"  set size={self.mutation_set_size}  edges_changed={self.edges_changed}  "
            f"noops={self.noops}  missing={self.missing}  max_depth={self.max_depth_seen}",
            f"  breaker_tripped={self.breaker_tripped}  deep_processing_ran={self.deep_processing_ran}",
            f"  by_predicate={self.by_predicate}",
            f"  transition={self.by_from_status} -> {self.by_to_status}",
            f"  provenance_bundles={self.provenance_bundles}",
            f"  reversibility={self.reversibility}",
            f"  schema_validation={self.schema_validation}",
        ]
        if self.undirected_folds:
            lines.append(f"  undirected_folds={self.undirected_folds}")
        return "\n".join(lines)


def undirected_fact_key(edge: dict) -> tuple[str, str, str] | None:
    """``(predicate, lo, hi)`` for an UNDIRECTED edge row (the dedupe key:
    predicate + canonical endpoints), else ``None`` (directed, or no endpoints to key on)."""
    if not is_undirected(edge):
        return None
    subj, obj = edge.get("subject_id") or "", edge.get("object_id") or ""
    if not subj or not obj:
        return None
    lo, hi, _ = canonical_endpoints(edge, subj, obj)
    return edge.get("predicate", ""), lo, hi


def set_signature(promotions: list[Promotion]) -> str:
    """Stable hash over the sorted rel_ids — binds a report to its exact mutation set."""
    h = hashlib.sha256()
    for rid in sorted(p.rel_id for p in promotions):
        h.update(rid.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


class DryRunAnalyzer:
    """Compute the blast radius of a promotion set without writing (the gate's eye)."""

    def __init__(
        self,
        repo: GraphRepository,
        *,
        breaker: CircuitBreakerConfig | None = None,
        registry: BundleRegistry | None = None,
    ) -> None:
        self.repo = repo
        self.breaker = breaker or CircuitBreakerConfig()
        self.registry = registry

    def analyze(self, promotions: list[Promotion]) -> tuple[BlastRadiusReport, MutationPlan]:
        sig = set_signature(promotions)
        size = len(promotions)

        # ── 1. CIRCUIT BREAKER FIRST — before any edge fetch / deep processing ──
        reason, max_depth = check_circuit(promotions, self.breaker)
        if reason is not None:
            report = BlastRadiusReport(
                passed=False, rejected_reason=reason, breaker_tripped=True,
                deep_processing_ran=False, set_signature=sig, mutation_set_size=size,
                max_depth_seen=max_depth, edges_changed=0, noops=0, missing=0,
                reversibility={"reversible_ops": 0, "total_ops": 0, "fully_reversible": True},
                schema_validation={"valid": 0, "invalid": 0},
            )
            return report, MutationPlan(ops=(), set_signature=sig, skipped_noops=(), missing=())

        # ── 2. DEEP PROCESSING — batched edge fetch (no N+1, bounded memory) ────
        by_id = {p.rel_id: p for p in promotions}
        fetched = {e["rel_id"]: e for e in self.repo.get_edges(by_id.keys())}

        ops: list[MutationOp] = []
        noops: list[str] = []
        missing: list[str] = []
        by_pred: dict[str, int] = {}
        by_from: dict[str, int] = {}
        by_to: dict[str, int] = {}
        bundles: dict[str, int] = {}
        valid = invalid = 0
        facts_seen: dict[tuple[str, str, str], str] = {}
        folded: list[tuple[str, str]] = []

        for rid, p in by_id.items():
            edge = fetched.get(rid)
            if edge is None:
                missing.append(rid)
                continue
            # Both orders of one undirected pair are ONE fact — the second
            # promotion folds onto the first (no duplicate op, no double count).
            fact = undirected_fact_key(edge)
            if fact is not None:
                kept = facts_seen.setdefault(fact, rid)
                if kept != rid:
                    folded.append((rid, kept))
                    noops.append(rid)
                    continue
            cur = edge.get("corroboration_status") or UNCORROBORATED
            if cur == p.to_status:
                noops.append(rid)  # idempotency: already at target → no change
                continue
            # validate INTENT for the schema-validation tally (does not drop the op:
            # the executor re-validates and fails closed, so a spoof stays visible)
            constructible = True
            try:
                t = EdgeTransition(
                    rel_id=rid, from_status=cur, to_status=p.to_status,
                    provenance=p.provenance, evidence=tuple(p.evidence),
                )
            except TransitionError:
                invalid += 1
                constructible = False
            if constructible:
                prov_ok = True
                if self.registry is not None and t.is_advance:
                    try:
                        validate_provenance(
                            p.provenance, self.registry,
                            claimed_content_hash=p.bundle_content_hash,
                        )
                    except ProvenanceValidationError:
                        prov_ok = False
                valid += 1 if prov_ok else 0
                invalid += 0 if prov_ok else 1
                ops.append(MutationOp(
                    rel_id=rid, field="corroboration_status", forward_value=p.to_status,
                    inverse_value=cur, provenance=p.provenance,
                    bundle_content_hash=p.bundle_content_hash, evidence=tuple(p.evidence),
                    predicate=edge.get("predicate", ""),
                ))
                by_pred[edge.get("predicate", "")] = by_pred.get(edge.get("predicate", ""), 0) + 1
                by_from[cur] = by_from.get(cur, 0) + 1
                by_to[p.to_status] = by_to.get(p.to_status, 0) + 1
                bkey = p.provenance.bundle_version or "∅"
                bundles[bkey] = bundles.get(bkey, 0) + 1

        reversible = sum(1 for op in ops if op.inverse_value)
        report = BlastRadiusReport(
            passed=(not missing and invalid == 0),
            rejected_reason=(
                "MISSING_EDGES" if missing else ("UNVALIDATED_PROVENANCE" if invalid else None)
            ),
            breaker_tripped=False, deep_processing_ran=True, set_signature=sig,
            mutation_set_size=size, max_depth_seen=max_depth, edges_changed=len(ops),
            noops=len(noops), missing=len(missing),
            by_predicate=by_pred, by_from_status=by_from, by_to_status=by_to,
            provenance_bundles=bundles,
            reversibility={
                "reversible_ops": reversible, "total_ops": len(ops),
                "fully_reversible": reversible == len(ops),
            },
            schema_validation={"valid": valid, "invalid": invalid},
            undirected_folds=len(folded),
        )
        plan = MutationPlan(
            ops=tuple(ops), set_signature=sig,
            skipped_noops=tuple(noops), missing=tuple(missing),
            folded_undirected=tuple(folded),
        )
        return report, plan
