"""Dry-run + blast-radius unit tests (no DB).

Proves that the mutation-set dry-run computes the exact changing set, the
circuit breaker rejects over-size / over-depth / cyclic proposals BEFORE deep
processing (fail-closed), the report is AGGREGATE-ONLY (no raw payload/PII), and
each op carries the inverse the executor uses for reversibility.
"""

from __future__ import annotations

import json

from kgspin_loom.gate import (
    BundleRecord,
    BundleRegistry,
    CircuitBreakerConfig,
    DryRunAnalyzer,
    InMemoryGraphRepository,
    Promotion,
    bundle_content_hash,
    check_circuit,
)
from kgspin_loom.ingest.batch_runner import Provenance

GOOD_HASH = bundle_content_hash("b-good")
REGISTRY = BundleRegistry.from_records([BundleRecord("b-good", GOOD_HASH)])
PROV = Provenance(code_sha="sha1", bundle_version="b-good", pipeline_version="pv1")

# a raw-PII-bearing edge — the report must NOT echo any of these strings
_PII_TOKENS = ["NVIDIA", "H100", "SECRET_PII_payload", "123-45-6789"]


def _edge(rel_id, status="uncorroborated", predicate="offers"):
    return {
        "rel_id": rel_id, "corroboration_status": status, "predicate": predicate,
        "subject_surface": "NVIDIA", "object_surface": "H100",
        "evidence_text": "SECRET_PII_payload contact 123-45-6789",
        "metadata": {"ssn": "123-45-6789"},
    }


def _promo(rel_id, **kw):
    return Promotion(rel_id=rel_id, provenance=PROV, evidence=("company_master:0001",),
                     bundle_content_hash=GOOD_HASH, **kw)


# ── circuit breaker: size / depth / cycle, before deep processing ─────────────
def test_breaker_rejects_oversize_before_processing():
    repo = InMemoryGraphRepository([_edge("r1")])
    promos = [_promo(f"r{i}") for i in range(11)]
    analyzer = DryRunAnalyzer(repo, breaker=CircuitBreakerConfig(max_set_size=10), registry=REGISTRY)
    report, plan = analyzer.analyze(promos)
    assert report.passed is False and report.breaker_tripped is True
    assert report.rejected_reason == "SET_TOO_LARGE"
    assert report.deep_processing_ran is False     # rejected before any edge fetch
    assert report.edges_changed == 0 and len(plan) == 0


def test_breaker_rejects_cycle():
    promos = [
        _promo("a", depends_on=("b",)),
        _promo("b", depends_on=("c",)),
        _promo("c", depends_on=("a",)),   # a → b → c → a
    ]
    reason, _ = check_circuit(promos, CircuitBreakerConfig())
    assert reason == "CYCLE_DETECTED"
    report, plan = DryRunAnalyzer(
        InMemoryGraphRepository(), breaker=CircuitBreakerConfig(), registry=REGISTRY
    ).analyze(promos)
    assert report.passed is False and report.breaker_tripped and report.deep_processing_ran is False


def test_breaker_rejects_overdepth_chain():
    # a linear cascade deeper than the cap → DEPTH_EXCEEDED (no interpreter recursion)
    promos = [_promo(f"n{i}", depends_on=(f"n{i+1}",)) for i in range(20)] + [_promo("n20")]
    reason, depth = check_circuit(promos, CircuitBreakerConfig(max_depth=5))
    assert reason == "DEPTH_EXCEEDED" and depth > 5


def test_breaker_passes_acyclic_within_bounds():
    promos = [_promo("a", depends_on=("b",)), _promo("b")]
    reason, depth = check_circuit(promos, CircuitBreakerConfig())
    assert reason is None and depth == 2


# ── deep processing: the exact changing set + reversibility ───────────────────
def test_computes_changing_set_with_inverse():
    repo = InMemoryGraphRepository([_edge("r1"), _edge("r2", predicate="trains_on")])
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1"), _promo("r2")])
    assert report.passed is True and report.edges_changed == 2
    assert report.by_from_status == {"uncorroborated": 2}
    assert report.by_to_status == {"corroborated": 2}
    assert report.by_predicate == {"offers": 1, "trains_on": 1}
    # every op carries its inverse (prior status) → fully reversible
    assert report.reversibility == {"reversible_ops": 2, "total_ops": 2, "fully_reversible": True}
    assert all(op.inverse_value == "uncorroborated" for op in plan.ops)
    assert report.schema_validation == {"valid": 2, "invalid": 0}


def test_already_corroborated_is_noop_not_changed():
    repo = InMemoryGraphRepository([_edge("r1", status="corroborated"), _edge("r2")])
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1"), _promo("r2")])
    assert report.edges_changed == 1 and report.noops == 1
    assert plan.skipped_noops == ("r1",)


def test_missing_edge_fails_closed():
    repo = InMemoryGraphRepository([_edge("r1")])
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1"), _promo("ghost")])
    assert report.passed is False and report.rejected_reason == "MISSING_EDGES"
    assert report.missing == 1 and plan.missing == ("ghost",)


def test_unvalidated_provenance_flagged_invalid():
    repo = InMemoryGraphRepository([_edge("r1")])
    spoof = Promotion(rel_id="r1", provenance=Provenance("sha", "@unhashed", "pv"),
                      evidence=("m:1",), bundle_content_hash="x")
    report, plan = DryRunAnalyzer(repo, registry=REGISTRY).analyze([spoof])
    assert report.passed is False and report.rejected_reason == "UNVALIDATED_PROVENANCE"
    assert report.schema_validation == {"valid": 0, "invalid": 1}
    # op stays IN the plan (so the executor independently fails closed on it)
    assert len(plan.ops) == 1


# ── the report is aggregate-only, no raw payload / PII ────────────────────────
def test_report_is_aggregate_only_no_pii():
    repo = InMemoryGraphRepository([_edge("r1"), _edge("r2")])
    report, _ = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1"), _promo("r2")])
    blob = json.dumps(report.as_dict()) + "\n" + report.render()
    for tok in _PII_TOKENS:
        assert tok not in blob, f"blast-radius report leaked raw payload/PII: {tok!r}"


def test_dry_run_does_not_use_fetch_all():
    """Bounded memory: the analyzer must never call a whole-table fetch_all."""
    class _NoFetchAllRepo(InMemoryGraphRepository):
        def fetch_all(self, *a, **k):   # pragma: no cover
            raise AssertionError("dry-run must not load the whole table")
    repo = _NoFetchAllRepo([_edge("r1")])
    report, _ = DryRunAnalyzer(repo, registry=REGISTRY).analyze([_promo("r1")])
    assert report.edges_changed == 1
