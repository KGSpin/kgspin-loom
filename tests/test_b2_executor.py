"""B2 gated-executor unit tests (no DB).

Proves Task-3: the executor refuses an ungated / failed / mismatched dry-run
(fail-closed), commits a gated promotion, is idempotent on re-run, fails closed on
a spoofed provenance at commit (defense in depth), rolls back a mid-batch failure
using the inverse (reversibility) and RE-RAISES, surfaces a failed rollback as a
chained RollbackError (never masks), and writes full provenance to an append-only
audit sink while the report stays aggregate-only.
"""

from __future__ import annotations

import json

import pytest

from kgspin_loom.gate import (
    AppendOnlyAuditSink,
    BundleRecord,
    BundleRegistry,
    DryRunAnalyzer,
    GatedPromotionExecutor,
    InMemoryGraphRepository,
    Promotion,
    RollbackError,
    WriteGateError,
    bundle_content_hash,
)
from kgspin_loom.ingest.batch_runner import Provenance

GOOD_HASH = bundle_content_hash("b-good")
REGISTRY = BundleRegistry.from_records([BundleRecord("b-good", GOOD_HASH)])
PROV = Provenance(code_sha="sha1", bundle_version="b-good", pipeline_version="pv1")


def _edge(rel_id, status="uncorroborated", predicate="offers"):
    return {"rel_id": rel_id, "corroboration_status": status, "predicate": predicate,
            "subject_surface": "NVIDIA", "object_surface": "H100"}


def _promo(rel_id):
    return Promotion(rel_id=rel_id, provenance=PROV, evidence=("company_master:0001",),
                     bundle_content_hash=GOOD_HASH)


def _fixed_clock():
    from datetime import datetime, timezone
    return lambda: datetime(2026, 6, 13, tzinfo=timezone.utc)


class _FailRepo(InMemoryGraphRepository):
    def __init__(self, edges, *, fail_forward=None, fail_rollback=False):
        super().__init__(edges)
        self.fail_forward = fail_forward
        self.fail_rollback = fail_rollback

    def set_edge_status(self, rel_id, *, status, provenance, evidence):
        if status == "corroborated" and rel_id == self.fail_forward:
            raise RuntimeError(f"db write failed for {rel_id}")
        if status == "uncorroborated" and self.fail_rollback:
            raise RuntimeError(f"rollback write failed for {rel_id}")
        return super().set_edge_status(rel_id, status=status, provenance=provenance, evidence=evidence)


# ── the gate refuses ungated / failed / mismatched writes ─────────────────────
def test_gate_refuses_when_no_report(tmp_path):
    repo = InMemoryGraphRepository([_edge("r1")])
    _, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1")])
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    with pytest.raises(WriteGateError, match="did not pass"):
        with GatedPromotionExecutor(repo, REGISTRY, sink, report=None, plan=plan, run_id="x"):
            pass


def test_gate_refuses_failed_report(tmp_path):
    repo = InMemoryGraphRepository([_edge("r1")])
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze(
        [_promo("r1"), _promo("ghost")]   # missing edge → report.passed False
    )
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    with pytest.raises(WriteGateError):
        with GatedPromotionExecutor(repo, REGISTRY, sink, report=report, plan=plan, run_id="x"):
            pass


def test_gate_refuses_signature_mismatch(tmp_path):
    repo = InMemoryGraphRepository([_edge("r1"), _edge("r2")])
    report, _ = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1")])
    _, other_plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r2")])
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    with pytest.raises(WriteGateError, match="does not match"):
        with GatedPromotionExecutor(repo, REGISTRY, sink, report=report, plan=other_plan, run_id="x"):
            pass


# ── successful gated promotion + idempotency ──────────────────────────────────
def test_gated_promotion_commits_and_audits(tmp_path):
    repo = InMemoryGraphRepository([_edge("r1"), _edge("r2")])
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1"), _promo("r2")])
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    with GatedPromotionExecutor(repo, REGISTRY, sink, report=report, plan=plan,
                                run_id="b2-1", now_fn=_fixed_clock()) as ex:
        summary = ex.promote_all()
    assert summary["applied"] == 2
    assert repo.get_edge("r1")["corroboration_status"] == "corroborated"
    assert repo.get_edge("r2")["corroboration_status"] == "corroborated"
    # predicted blast radius matches actual mutations
    assert report.edges_changed == repo.count_edges(status="corroborated")
    # full provenance in the append-only sink; aggregate report carries no evidence ref
    records = sink.read_all()
    assert len(records) == 2 and all(r["outcome"] == "applied" for r in records)
    assert records[0]["provenance"]["bundle_version"] == "b-good"
    assert "company_master:0001" in records[0]["evidence"]
    assert "company_master:0001" not in json.dumps(report.as_dict())


def test_rerun_is_idempotent_noop(tmp_path):
    repo = InMemoryGraphRepository([_edge("r1"), _edge("r2")])
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1"), _promo("r2")])
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    with GatedPromotionExecutor(repo, REGISTRY, sink, report=report, plan=plan, run_id="b2-1") as ex:
        ex.promote_all()
    writes_after_first = repo.writes
    # re-run the SAME passing report+plan: every edge already at target → all no-ops
    with GatedPromotionExecutor(repo, REGISTRY, sink, report=report, plan=plan, run_id="b2-2") as ex2:
        summary = ex2.promote_all()
    assert summary["applied"] == 0 and summary["skipped_noop"] == 2
    assert repo.writes == writes_after_first   # nothing re-written


# ── spoof refusal at commit (defense in depth) ────────────────────────────────
def test_executor_fails_closed_on_spoof_at_commit(tmp_path):
    repo = InMemoryGraphRepository([_edge("r1")])
    spoof = Promotion(rel_id="r1", provenance=Provenance("sha", "forged-bundle", "pv"),
                      evidence=("m:1",), bundle_content_hash="x")
    # dry-run WITHOUT a registry passes structurally; the executor (with registry) is
    # the second, independent fail-closed check.
    report, plan = DryRunAnalyzer(repo, registry=None).analyze([spoof])
    assert report.passed is True
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    from kgspin_loom.gate import ProvenanceValidationError
    with pytest.raises(ProvenanceValidationError):
        with GatedPromotionExecutor(repo, REGISTRY, sink, report=report, plan=plan, run_id="x") as ex:
            ex.promote_all()
    assert repo.get_edge("r1")["corroboration_status"] == "uncorroborated"  # nothing written


# ── rollback on mid-batch failure (uses the inverse) + re-raise ───────────────
def test_midbatch_failure_rolls_back_and_reraises(tmp_path):
    repo = _FailRepo([_edge("r1"), _edge("r2"), _edge("r3")], fail_forward="r2")
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze(
        [_promo("r1"), _promo("r2"), _promo("r3")]
    )
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    with pytest.raises(RuntimeError, match="db write failed"):
        with GatedPromotionExecutor(repo, REGISTRY, sink, report=report, plan=plan, run_id="b2-f") as ex:
            ex.promote_all()
    # r1 was applied then rolled back to its prior status (reversibility); r3 untouched
    assert repo.get_edge("r1")["corroboration_status"] == "uncorroborated"
    assert repo.get_edge("r3")["corroboration_status"] == "uncorroborated"
    outcomes = [r["outcome"] for r in sink.read_all()]
    assert "applied" in outcomes and "rolled_back" in outcomes


def test_rollback_failure_raises_chained_never_masks(tmp_path):
    repo = _FailRepo([_edge("r1"), _edge("r2")], fail_forward="r2", fail_rollback=True)
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1"), _promo("r2")])
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    with pytest.raises(RollbackError) as ei:
        with GatedPromotionExecutor(repo, REGISTRY, sink, report=report, plan=plan, run_id="b2-rf") as ex:
            ex.promote_all()
    # the original error is the __cause__ — surfaced, never masked
    assert isinstance(ei.value.__cause__, RuntimeError)
    assert "db write failed" in str(ei.value.__cause__)
    assert "r1" in str(ei.value)   # references the partial-state rel_id (IDs only)


def test_promote_outside_context_refused(tmp_path):
    repo = InMemoryGraphRepository([_edge("r1")])
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1")])
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    ex = GatedPromotionExecutor(repo, REGISTRY, sink, report=report, plan=plan, run_id="x")
    with pytest.raises(WriteGateError, match="outside the gate"):
        ex.promote_all()
