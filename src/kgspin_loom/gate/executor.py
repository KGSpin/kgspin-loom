"""Idempotent, gated write executor.

The single sanctioned write path for advancing ``corroboration_status``. It refuses
to mutate unless a PASSING dry-run blast-radius report — bound to this exact
mutation set — is presented (an ungated or failed-dry-run write is explicitly
refused, fail-closed). Then it:

  * **Validates every op's provenance at commit (defense in depth).** Even though
    the dry-run already tallied validity, the executor re-runs the registry check
    per op and FAILS CLOSED — a spoofed / unknown / ``@unhashed`` provenance raises
    and nothing is written.

  * **Is idempotent.** An edge already at the target status is a no-op; re-running an
    identical batch mutates nothing (the repository write count stays flat).

  * **Rolls back cleanly on mid-batch failure, using the reversibility metric.** Each
    applied op carries its INVERSE (the prior status, computed by the dry-run); on
    failure the executor replays those inverses to restore the graph — the
    reversibility data is behaviorally consumed, not dead. Full provenance
    of every applied promotion is appended to the access-controlled append-only
    audit sink; STDOUT stays aggregate-only.

  * **Never masks a failure.** ``__exit__`` logs and RE-RAISES the
    original exception (no bare ``except``, no rollback that swallows the trigger).
    If the rollback ITSELF fails, a :class:`RollbackError` is raised CHAINED from the
    original (``raise … from exc``) and references IDs/hashes only, never raw PII
    — the partial state is surfaced loudly, never hidden.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Callable

from kgspin_loom.gate.audit_sink import AppendOnlyAuditSink
from kgspin_loom.gate.dry_run import BlastRadiusReport, MutationOp, MutationPlan
from kgspin_loom.gate.edge_transition import EdgeTransition, validated_transition
from kgspin_loom.gate.registry import BundleRegistry
from kgspin_loom.gate.repository import GraphRepository

logger = logging.getLogger("kgspin_loom.gate.executor")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class WriteGateError(RuntimeError):
    """A write was attempted without a passing dry-run gate (fail-closed refusal)."""


class RollbackError(RuntimeError):
    """The rollback itself failed — partial state, surfaced (chained from the original)."""


class GatedPromotionExecutor:
    """Context-managed, gated, idempotent, reversible promotion writer.

    Usage::

        report, plan = DryRunAnalyzer(repo, registry=reg).analyze(promotions)
        with GatedPromotionExecutor(repo, reg, sink, report=report, plan=plan,
                                    run_id="b2-1") as ex:
            summary = ex.promote_all()
    """

    def __init__(
        self,
        repo: GraphRepository,
        registry: BundleRegistry,
        audit_sink: AppendOnlyAuditSink,
        *,
        report: BlastRadiusReport | None,
        plan: MutationPlan,
        run_id: str,
        now_fn: Callable[[], datetime] = _utcnow,
    ) -> None:
        self.repo = repo
        self.registry = registry
        self.audit_sink = audit_sink
        self.report = report
        self.plan = plan
        self.run_id = run_id
        self._now = now_fn
        self._gate_open = False
        self._applied: list[MutationOp] = []
        self.skipped: list[str] = []

    # -- the gate ----------------------------------------------------------
    def __enter__(self) -> "GatedPromotionExecutor":
        if self.report is None or not self.report.passed:
            reason = "no dry-run" if self.report is None else self.report.rejected_reason
            raise WriteGateError(
                f"write refused: the dry-run gate did not pass (reason={reason}) — "
                "no mutation may proceed without a passing blast-radius report"
            )
        if self.report.set_signature != self.plan.set_signature:
            raise WriteGateError(
                "write refused: dry-run report does not match this mutation set "
                f"(report={self.report.set_signature}, plan={self.plan.set_signature})"
            )
        self._gate_open = True
        return self

    def promote_all(self) -> dict:
        if not self._gate_open:
            raise WriteGateError(
                "write attempted outside the gate context (no passing dry-run bound)"
            )
        for op in self.plan.ops:
            edge = self.repo.get_edge(op.rel_id)
            if edge is None:
                raise WriteGateError(f"edge {op.rel_id} vanished after dry-run")
            cur = edge.get("corroboration_status") or "uncorroborated"
            # idempotency: already at the target status → no-op (re-run is flat)
            if cur == op.forward_value:
                self.skipped.append(op.rel_id)
                continue
            # commit-time provenance validation (defense in depth) — fail closed.
            transition = EdgeTransition(
                rel_id=op.rel_id, from_status=cur, to_status=op.forward_value,
                provenance=op.provenance, evidence=op.evidence,
            )
            validated_transition(
                transition, self.registry, claimed_content_hash=op.bundle_content_hash
            )
            self.repo.set_edge_status(
                op.rel_id, status=op.forward_value,
                provenance=op.provenance.as_dict(), evidence=list(op.evidence),
            )
            self._applied.append(op)
            self.audit_sink.append_promotion(
                rel_id=op.rel_id, from_status=op.inverse_value, to_status=op.forward_value,
                provenance=op.provenance.as_dict(),
                bundle_content_hash=op.bundle_content_hash or "",
                evidence=list(op.evidence), run_id=self.run_id,
                timestamp=self._now(), outcome="applied",
            )
        return {
            "applied": len(self._applied),
            "skipped_noop": len(self.skipped),
            "applied_rel_ids": [op.rel_id for op in self._applied],
        }

    # -- rollback (consumes the reversibility metric) ----------------------
    def _rollback(self, applied: list[MutationOp]) -> None:
        for op in reversed(applied):
            # restore the prior status — the inverse the dry-run computed (reversibility)
            self.repo.set_edge_status(
                op.rel_id, status=op.inverse_value, provenance={}, evidence=[],
            )
            self.audit_sink.append_promotion(
                rel_id=op.rel_id, from_status=op.forward_value, to_status=op.inverse_value,
                provenance=op.provenance.as_dict(),
                bundle_content_hash=op.bundle_content_hash or "",
                evidence=[], run_id=self.run_id, timestamp=self._now(),
                outcome="rolled_back",
            )

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._gate_open = False
        if exc is None:
            return False  # success — nothing to undo
        # a failure occurred mid-batch: log + roll back the applied ops, then RE-RAISE.
        logger.error(
            "gate run %s failed after %d applied op(s) (%s) — rolling back",
            self.run_id, len(self._applied), exc_type.__name__ if exc_type else "?",
        )
        try:
            self._rollback(self._applied)
        except Exception:  # rollback itself failed — surface, never mask
            logger.exception(
                "gate run %s ROLLBACK FAILED — graph may be partial; applied rel_ids=%s",
                self.run_id, [op.rel_id for op in self._applied],
            )
            raise RollbackError(
                f"rollback failed for run {self.run_id} after the original error "
                f"(applied rel_ids={[op.rel_id for op in self._applied]}); "
                "graph state is PARTIAL and must be inspected"
            ) from exc
        logger.error(
            "gate run %s rolled back %d op(s) cleanly; re-raising original error",
            self.run_id, len(self._applied),
        )
        return False  # do NOT suppress — the original exception re-raises unmasked
