"""Corroboration-vocabulary migration + edge projection.

Covers the new pieces added on top of the renames the existing suites
exercise:

  * the central vocab migration helpers (legacy↔ladder, fail-safe);
  * the §1b denormalized EDGE projection (BOTH-endpoints rank-min + born-authoritative);
  * the reconciliation sweep (drift detection with a DEFINED fail action);
  * the unmerge demotion / re-derive obligation (no silent drift);
  * the inbound ingestion dual-key acceptance;
  * the Group-B reserved CLAIM ``verification_status`` is byte-unchanged.
"""

from __future__ import annotations

import pytest

from kgspin_interface.graph_store import CorroborationStatus as CS

from kgspin_loom.corroboration import (
    coerce_corroboration_status,
    to_corroboration_wire,
    to_legacy_wire,
)
from kgspin_loom.gate import (
    AppendOnlyAuditSink,
    InMemoryGraphRepository,
    ReconciliationDriftError,
    edge_born_authoritative,
    project_edge_corroboration,
    reconcile_edge_corroboration,
    rederive_incident_edges,
)


# ── vocab migration helpers ───────────────────────────────────────────────────
def test_legacy_to_ladder_mapping():
    assert coerce_corroboration_status("unverified") == CS.UNCORROBORATED
    assert coerce_corroboration_status("corroborated") == CS.CORROBORATED
    assert coerce_corroboration_status("verified") == CS.AUTHORITATIVE
    # already-new values round-trip
    assert coerce_corroboration_status("authoritative") == CS.AUTHORITATIVE
    # fail-safe: unknown / empty / None → None ≡ UNCORROBORATED
    assert coerce_corroboration_status("garbage") is None
    assert coerce_corroboration_status("") is None
    assert coerce_corroboration_status(None) is None


def test_wire_mappings():
    assert to_corroboration_wire("verified") == "authoritative"
    assert to_legacy_wire("authoritative") == "verified"
    assert to_legacy_wire("uncorroborated") == "unverified"
    assert to_legacy_wire(CS.CORROBORATED) == "corroborated"
    assert to_legacy_wire(None) is None


def test_rank_is_the_shared_ordering_not_alphabetical():
    # alphabetical would (wrongly) sort "uncorroborated" > "corroborated"; rank fixes it
    assert CS.UNCORROBORATED.rank < CS.CORROBORATED.rank < CS.AUTHORITATIVE.rank


# ── §1b edge projection: BOTH-endpoints rank-min + born-authoritative ─────────
def test_projection_is_rank_min_of_endpoints():
    assert str(project_edge_corroboration("authoritative", "corroborated")) == "corroborated"
    assert str(project_edge_corroboration("authoritative", "authoritative")) == "authoritative"
    assert str(project_edge_corroboration("corroborated", "uncorroborated")) == "uncorroborated"


def test_projection_none_is_uncorroborated_floor():
    # NULL ≡ UNCORROBORATED (fail-safe), so any endpoint None pins the min to the floor
    assert str(project_edge_corroboration(None, "authoritative")) == "uncorroborated"
    assert str(project_edge_corroboration(None, None)) == "uncorroborated"


def test_born_authoritative_overrides_min():
    # AUTHORITATIVE iff born-authoritative, regardless of endpoints
    assert str(project_edge_corroboration("uncorroborated", "uncorroborated",
                                          born_authoritative=True)) == "authoritative"


def test_edge_born_authoritative_signal_is_verified_backbone_class():
    assert edge_born_authoritative({"extraction_class": "deterministic"}) is True
    assert edge_born_authoritative({"extraction_class": "curated"}) is True
    assert edge_born_authoritative({"extraction_class": "stochastic"}) is False
    assert edge_born_authoritative({}) is False  # no class ⇒ derive from min(endpoints)


# ── reconciliation sweep (drift has a DEFINED fail action) ────────────────────
def _endpoints(edge):
    return edge.get("subject_cs"), edge.get("object_cs")


def test_reconcile_clean_when_projection_matches():
    edges = [
        {"rel_id": "r1", "subject_cs": "authoritative", "object_cs": "authoritative",
         "corroboration_status": "authoritative"},
        {"rel_id": "r2", "subject_cs": "authoritative", "object_cs": "uncorroborated",
         "corroboration_status": "uncorroborated"},
    ]
    repo = InMemoryGraphRepository(edges)
    report = reconcile_edge_corroboration(repo, _endpoints)
    assert report.clean and report.drift_count == 0 and report.edges_checked == 2


def test_reconcile_raises_on_drift(tmp_path):
    # r2's stored value drifts from its endpoint projection (should be uncorroborated)
    edges = [
        {"rel_id": "r2", "subject_cs": "authoritative", "object_cs": "uncorroborated",
         "corroboration_status": "authoritative"},
    ]
    repo = InMemoryGraphRepository(edges)
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    with pytest.raises(ReconciliationDriftError, match="drift"):
        reconcile_edge_corroboration(repo, _endpoints, audit_sink=sink, run_id="rc1")
    # drift was written to the audit sink (not a silent count)
    recs = sink.read_all()
    assert recs and recs[0]["kind"] == "reconcile_drift" and recs[0]["rel_id"] == "r2"


def test_reconcile_repair_rewrites_to_projection():
    edges = [
        {"rel_id": "r2", "subject_cs": "authoritative", "object_cs": "uncorroborated",
         "corroboration_status": "authoritative"},
    ]
    repo = InMemoryGraphRepository(edges)
    report = reconcile_edge_corroboration(repo, _endpoints, repair=True)
    assert report.repaired_count == 1
    assert repo.get_edge("r2")["corroboration_status"] == "uncorroborated"
    # a follow-up sweep is now clean
    assert reconcile_edge_corroboration(repo, _endpoints).clean


# ── unmerge demotion / re-derive obligation ───────────────────────────────────
def _endpoint_ids(edge):
    return edge.get("subject_id", ""), edge.get("object_id", "")


def test_rederive_incident_edges_demotes_on_endpoint_change(tmp_path):
    # an edge between E1 and E2, currently corroborated. E1 was unmerged → its tier
    # dropped to uncorroborated, so the incident edge must re-derive DOWN.
    edges = [
        {"rel_id": "e12", "subject_id": "E1", "object_id": "E2",
         "subject_cs": "uncorroborated", "object_cs": "authoritative",
         "corroboration_status": "corroborated"},
        {"rel_id": "e34", "subject_id": "E3", "object_id": "E4",  # untouched
         "subject_cs": "authoritative", "object_cs": "authoritative",
         "corroboration_status": "authoritative"},
    ]
    repo = InMemoryGraphRepository(edges)
    sink = AppendOnlyAuditSink(tmp_path / "audit.jsonl")
    changes = rederive_incident_edges(repo, "E1", _endpoints, _endpoint_ids, audit_sink=sink)
    assert changes == [("e12", "corroborated", "uncorroborated")]  # the demotion
    assert repo.get_edge("e12")["corroboration_status"] == "uncorroborated"
    assert repo.get_edge("e34")["corroboration_status"] == "authoritative"  # untouched
    recs = sink.read_all()
    assert recs and recs[0]["kind"] == "rederive" and recs[0]["outcome"] == "rederived"


def test_unmerge_wires_rederivation_through_anti_alias():
    """The anti_alias unmerge/re-resolve path enqueues incident edges for re-derive."""
    from kgspin_loom.api.unmerge import unmerge
    from kgspin_loom.registries.anti_alias import AntiAliasRegistry

    # minimal fake store for the unmerge bookkeeping
    class _Store:
        def __init__(self):
            self.row = {"entity_id": "E1", "canonical_id": "master:M",
                        "canonical_key": "COMPANY|e1", "metadata": {}}
        def get(self, table, eid, *, id_field):
            return dict(self.row) if eid == "E1" else None
        def query(self, *a, **k):
            return []

    repo = InMemoryGraphRepository([
        {"rel_id": "e12", "subject_id": "E1", "object_id": "E2",
         "subject_cs": "uncorroborated", "object_cs": "authoritative",
         "corroboration_status": "corroborated"},
    ])
    enqueued = []
    registry = AntiAliasRegistry(on_block=lambda row: enqueued.append(row["source_entity_id"]))

    def rederive(entity_id):
        return rederive_incident_edges(repo, entity_id, _endpoints, _endpoint_ids)

    result = unmerge(_Store(), "E1", anti_alias=registry, rederive_incident=rederive)
    assert enqueued == ["E1"]  # the anti_alias enqueue seam fired
    assert result.rederived_edges == [("e12", "corroborated", "uncorroborated")]
    assert repo.get_edge("e12")["corroboration_status"] == "uncorroborated"


# ── inbound ingestion accepts BOTH keys transitionally ────────────────────────
def test_ingestion_build_entity_row_accepts_both_keys():
    from kgspin_loom.api.ingestion import build_row

    base = {"entity_id": "x", "canonical_key": "COMPANY|x", "entity_type": "COMPANY",
            "canonical_surface": "X", "source_id": "s1"}
    # new key, legacy value normalized onto the ladder
    row_new = build_row({**base, "corroboration_status": "verified"})
    assert row_new["corroboration_status"] == "authoritative"
    # legacy key still accepted (until upstream core sends the new one)
    row_legacy = build_row({**base, "verification_status": "unverified"})
    assert row_legacy["corroboration_status"] == "uncorroborated"
    # new key wins when both present
    row_both = build_row({**base, "corroboration_status": "corroborated",
                                 "verification_status": "verified"})
    assert row_both["corroboration_status"] == "corroborated"


# ── Group B: the RESERVED edge-CLAIM verification_status is byte-unchanged ─────
def test_reserved_claim_verification_status_byte_unchanged():
    from kgspin_loom.provenance.contract import (
        VERIFICATION_STATUS_ENUM,
        validate_provenance,
    )

    # the uppercase outcome enum is NOT renamed/remapped
    assert VERIFICATION_STATUS_ENUM == frozenset(
        {"UNVERIFIED", "VERIFIED_SUPPORTED", "VERIFIED_INCORRECT"}
    )
    # the reserved-claim validator still accepts a valid value and rejects an invalid
    validate_provenance({"verification_status": "VERIFIED_SUPPORTED"})  # no raise
    with pytest.raises(ValueError, match="verification_status"):
        validate_provenance({"verification_status": "corroborated"})  # ladder value is INVALID here
