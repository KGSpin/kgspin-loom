"""N-1 origin-graph master-snap, integration over the port.

Drives :class:`OriginSnapper` over a real :class:`~kgspin_interface.graph_store.GraphView`
returned by the in-memory :class:`InMemoryGraphStore` fake — the SAME one-bulk-read
``store.query(GraphQuery())`` path :meth:`AssemblyIndex.from_store` uses (no N+1, $0,
no model backend). Proves the end-to-end connect scenario: a tech extract's base-typed
entity, snapped to the finance world-model masters, inherits subtype + the
NVIDIA↔offering connectivity with a fully-provenanced, confidence-decaying chain.
"""

from __future__ import annotations

from kgspin_interface.graph_store import (
    EvidenceProvenance,
    Entity,
    GraphQuery,
    RelationshipDetail,
    SourceSpan,
)

from kgspin_loom.snapping import OriginSnapper, SnapChain, SnapEdge, SnapEvidence

from gog_fakes import InMemoryGraphStore


def _rel(rel_id, subj, pred, obj, doc) -> RelationshipDetail:
    sentence = f"{subj} {pred} {obj}."
    return RelationshipDetail(
        rel_id=rel_id, subject_id=subj, predicate=pred, object_id=obj,
        provenance=EvidenceProvenance(
            source_span=SourceSpan(char_start=0, char_end=len(sentence)),
            source_sentence=sentence, source_doc_id=doc,
        ),
    )


def _finance_world_model() -> InMemoryGraphStore:
    """The accumulated N-1 origin graph (finance): NVIDIA --offers--> H100,
    NVIDIA --competes_with--> AMD. Mastered, EDGAR-grade, refined subtypes."""
    entities = [
        Entity(entity_id="company_master:NVDA", entity_type="COMPANY",
               master_type="company_master", name="NVIDIA",
               extraction_method="edgar", corroboration_status="authoritative"),
        Entity(entity_id="company_master:AMD", entity_type="COMPANY",
               master_type="company_master", name="AMD",
               extraction_method="edgar", corroboration_status="authoritative"),
        Entity(entity_id="offering_master:H100", entity_type="COMMERCIAL_OFFERING",
               master_type="commercial_offering_master", name="H100",
               extraction_method="edgar", corroboration_status="authoritative"),
    ]
    details = [
        _rel("r1", "company_master:NVDA", "offers", "offering_master:H100", "edgar:NVDA:10Q"),
        _rel("r2", "company_master:NVDA", "competes_with", "company_master:AMD", "edgar:NVDA:10K"),
    ]
    return InMemoryGraphStore(entities, details)


def test_origin_snap_over_port_inherits_subtype_and_deorphans():
    store = _finance_world_model()
    view = store.query(GraphQuery())  # the one sanctioned whole-graph bulk read
    snapper = OriginSnapper.from_view(view)

    # the tech extract surfaced H100 as a base PRODUCT (subtype promotion failed)
    snapped = snapper.snap("H100", surface_type="PRODUCT", corroboration_status="uncorroborated")
    assert snapped.canonical_id == "offering_master:H100"
    # subtype-refinement wall dissolved by inheritance
    assert snapped.subtype == "COMMERCIAL_OFFERING"
    # de-orphaned: the formerly-edgeless bridge entity inherits the NVIDIA→offers edge
    assert snapped.is_orphan is False
    offers = [e for e in snapped.inherited_edges if e.predicate == "offers"]
    assert offers and offers[0].neighbor_surface == "NVIDIA"
    # traceable to the master's original extraction document (the chain leaf)
    assert snapped.snap_chain.origin_evidence.source_doc_id == "edgar:NVDA:10Q"
    assert offers[0].authority == "fact" and snapped.effective_confidence >= 0.5


def test_origin_snap_over_port_company_inherits_competes_edge():
    store = _finance_world_model()
    view = store.query(GraphQuery())
    snapper = OriginSnapper.from_view(view)

    # the tech extract surfaced NVIDIA as a base ORGANIZATION
    snapped = snapper.snap("NVIDIA", surface_type="ORGANIZATION")
    assert snapped.canonical_id == "company_master:NVDA"
    assert snapped.subtype == "COMPANY"
    preds = {e.predicate for e in snapped.inherited_edges}
    assert {"offers", "competes_with"} <= preds  # the full NVIDIA connectivity


def test_origin_snap_over_port_multihop_chain_and_decay():
    """A master that was itself snapped in a prior generation → the new snap over the
    port preserves the full 2-hop chain and decays confidence below the 1-hop value."""
    store = _finance_world_model()
    view = store.query(GraphQuery())
    prior = SnapChain(edges=(
        SnapEdge("offering_master:H100", "offering_master:H100@gen0", 0,
                 SnapEvidence("exact:name", "H100", "offering_master:H100@gen0",
                              source_doc_id="edgar:NVDA:S1"), 1.0),
    ))
    snapper = OriginSnapper.from_view(
        view, prior_chains={"offering_master:H100": prior}, generation=2,
    )
    snapped = snapper.snap("H100", surface_type="PRODUCT")
    assert snapped.snap_chain.hops == 2
    assert snapped.snap_chain.edges[0].generation == 2  # this loom pass
    assert snapped.snap_chain.origin_evidence.source_doc_id == "edgar:NVDA:S1"
    # 2-hop strictly less certain than the 1-hop snap of the same surface
    one_hop = OriginSnapper.from_view(view).snap("H100", surface_type="PRODUCT")
    assert snapped.effective_confidence < one_hop.effective_confidence
