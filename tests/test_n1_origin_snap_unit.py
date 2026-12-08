"""N-1 origin-graph master-snap, unit tests (no store).

Covers the pure pieces over an in-memory origin :class:`GraphView`:

  * The master-candidate pool is sourced from the N-1 origin graph.
  * A base-typed surface snaps to its world-model master and INHERITS the
    master's subtype + connectivity (no longer edgeless).
  * The multi-hop snap-edge provenance chain is recorded + preserved across
    hops (both links' evidence + confidence back to origin).
  * Inherited-field confidence decays per hop (2-hop < 1-hop < direct).
  * A below-floor multi-hop snap is capped/flagged UNCORROBORATED, NOT
    inherited as fact — even off a corroborated master.
"""

from __future__ import annotations

from kgspin_interface.graph_store import Entity, Relationship

from kgspin_loom.snapping import (
    OriginGraphIndex,
    OriginSnapConfig,
    OriginSnapper,
    SnapChain,
    SnapEdge,
    SnapEvidence,
    capped_below_floor,
)
from kgspin_loom.snapping.snap_chain import COMPOUND_WEAKEST_LINK


# ── the N-1 origin (accumulated world model) — finance masters + connectivity ──
def _origin_view(master_cs: str = "authoritative"):
    """A minimal accumulated world-model graph: NVIDIA --offers--> H100.

    Both are mastered finance nodes carrying their refined SUBTYPE (the entity_type
    COMPANY / COMMERCIAL_OFFERING) and EDGAR-grade corroboration.
    """
    nvidia = Entity(
        entity_id="company_master:NVDA", entity_type="COMPANY",
        master_type="company_master", name="NVIDIA",
        extraction_method="edgar", corroboration_status=master_cs,
    )
    h100 = Entity(
        entity_id="offering_master:H100", entity_type="COMMERCIAL_OFFERING",
        master_type="commercial_offering_master", name="H100",
        extraction_method="edgar", corroboration_status=master_cs,
    )
    offers = Relationship(
        rel_id="r:nvda_offers_h100", subject_id="company_master:NVDA",
        predicate="offers", object_id="offering_master:H100",
        source_doc_id="edgar:NVDA:10Q",
    )
    return type("V", (), {"entities": (nvidia, h100), "relationships": (offers,)})


# ── master pool sourced from the N-1 origin graph ─────────────────────────────
def test_origin_index_sources_masters_with_subtype_and_edges():
    idx = OriginGraphIndex.from_view(_origin_view())
    ids = {m.canonical_id for m in idx.masters}
    assert ids == {"company_master:NVDA", "offering_master:H100"}
    h100 = idx.master_for("offering_master:H100")
    assert h100.subtype == "COMMERCIAL_OFFERING"
    # the master carries its connectivity (the NVIDIA→offers→H100 edge, H100 as object)
    assert any(e.predicate == "offers" and e.direction == "in"
               and e.neighbor_id == "company_master:NVDA" for e in h100.edges)


# ── snap inherits subtype + connectivity (de-orphans the bridge) ──────────────
def test_base_typed_product_snaps_and_inherits_subtype_and_edge():
    """The acceptance scenario: tech ``H100 [PRODUCT]`` snaps to finance
    ``H100 [COMMERCIAL_OFFERING]`` → inherits subtype + the ``NVIDIA offers H100``
    edge → no longer edgeless."""
    snapper = OriginSnapper.from_view(_origin_view())
    view = snapper.snap("H100", surface_type="PRODUCT", corroboration_status="uncorroborated")

    assert view.snapped and view.canonical_id == "offering_master:H100"
    # inherited SUBTYPE — the base PRODUCT became the refined COMMERCIAL_OFFERING
    assert view.subtype == "COMMERCIAL_OFFERING"
    assert view.inherited_subtype.authority == "fact"
    # inherited CONNECTIVITY — the formerly-edgeless bridge entity now participates
    assert view.is_orphan is False
    offers = [e for e in view.inherited_edges if e.predicate == "offers"]
    assert offers and offers[0].neighbor_surface == "NVIDIA"
    assert offers[0].authority == "fact"
    # the surface's IDENTITY is read-time promoted on snap, unchanged
    assert view.corroboration_status == "corroborated"


def test_method_with_no_master_falls_back_no_inheritance():
    """A bundle-specific type (METHOD) with no origin master → no-snap, no inheritance
    (falls back to bundle-side typing)."""
    snapper = OriginSnapper.from_view(_origin_view())
    view = snapper.snap("FlashAttention", surface_type="METHOD")
    assert view.snapped is False
    assert view.subtype is None and view.inherited_edges == ()
    assert view.snap_chain.hops == 0


# ── multi-hop snap-edge provenance chain recorded + preserved ─────────────────
def test_single_hop_chain_records_snap_edge():
    snapper = OriginSnapper.from_view(_origin_view())
    view = snapper.snap("H100", surface_type="PRODUCT")
    chain = view.snap_chain
    assert chain.hops == 1
    edge = chain.edges[0]
    assert edge.source_entity == "H100"
    assert edge.master_entity == "offering_master:H100"
    assert edge.match_evidence.snap_method == "exact:name"
    # the leaf hop is traceable to the master's ORIGINAL extraction document
    assert edge.match_evidence.source_doc_id == "edgar:NVDA:10Q"


def test_two_hop_chain_preserves_both_links_back_to_origin():
    """The master is ITSELF a prior snap → the new snap preserves the FULL chain
    (E → M@N → M'@N-1 → origin), both links' evidence + confidence retained."""
    # the origin H100 master was itself snapped in a prior generation (N-1)
    prior = SnapChain(edges=(
        SnapEdge(
            source_entity="offering_master:H100",
            master_entity="offering_master:H100@origin",
            generation=0,
            match_evidence=SnapEvidence(
                snap_method="exact:name", matched_surface="H100",
                master_id="offering_master:H100@origin",
                source_doc_id="edgar:NVDA:10K",
            ),
            snap_confidence=1.0,
        ),
    ))
    snapper = OriginSnapper.from_view(
        _origin_view(), prior_chains={"offering_master:H100": prior}, generation=2,
    )
    view = snapper.snap("H100", surface_type="PRODUCT")
    chain = view.snap_chain
    assert chain.hops == 2 and chain.is_multihop
    # most-recent hop first; the prior hop preserved behind it
    assert chain.edges[0].generation == 2 and chain.edges[1].generation == 0
    # both links' evidence retained, traceable all the way back to origin extraction
    assert chain.origin_evidence.source_doc_id == "edgar:NVDA:10K"


# ── confidence compounds/decays per hop (2-hop < 1-hop < direct) ──────────────
def test_confidence_decays_strictly_per_hop():
    direct = 1.0  # a fact owned directly on the master (no inheritance)

    one_hop = OriginSnapper.from_view(_origin_view()).snap(
        "H100", surface_type="PRODUCT"
    ).effective_confidence

    prior = SnapChain(edges=(
        SnapEdge("offering_master:H100", "offering_master:H100@origin", 0,
                 SnapEvidence("exact:name", "H100", "offering_master:H100@origin"), 1.0),
    ))
    two_hop = OriginSnapper.from_view(
        _origin_view(), prior_chains={"offering_master:H100": prior},
    ).snap("H100", surface_type="PRODUCT").effective_confidence

    assert two_hop < one_hop < direct
    # the concrete arithmetic: exact (1.0) × 0.9/hop
    assert one_hop == 1.0 * 0.9
    assert abs(two_hop - (0.9 * 0.9)) < 1e-9


def test_weakest_link_mode_is_also_strictly_monotone():
    cfg = OriginSnapConfig(compound_mode=COMPOUND_WEAKEST_LINK)
    one = OriginSnapper.from_view(_origin_view(), origin_config=cfg).snap(
        "H100", surface_type="PRODUCT").effective_confidence
    prior = SnapChain(edges=(
        SnapEdge("offering_master:H100", "x", 0,
                 SnapEvidence("exact:name", "H100", "x"), 1.0),
    ))
    two = OriginSnapper.from_view(
        _origin_view(), prior_chains={"offering_master:H100": prior}, origin_config=cfg,
    ).snap("H100", surface_type="PRODUCT").effective_confidence
    assert two < one < 1.0


# ── cap/flag below the floor: NOT inherited as fact ───────────────────────────
def test_below_floor_multihop_is_capped_not_fact_even_off_corroborated_master():
    """A multi-hop snap whose compounded confidence falls below the floor is flagged
    UNCORROBORATED and capped — NOT inherited as fact, even though the master is
    AUTHORITATIVE (the error-propagation guardrail)."""
    # a WEAK prior hop (0.6) drags the 2-hop compound below the 0.5 floor:
    #   (1.0·0.9) × (0.6·0.9) = 0.486 < 0.5
    prior = SnapChain(edges=(
        SnapEdge("offering_master:H100", "x", 0,
                 SnapEvidence("fuzzy:name", "H100", "x"), 0.6),
    ))
    snapper = OriginSnapper.from_view(
        _origin_view(master_cs="authoritative"),
        prior_chains={"offering_master:H100": prior},
    )
    view = snapper.snap("H100", surface_type="PRODUCT")
    assert view.effective_confidence < 0.5
    assert view.capped is True and view.flag == "UNCORROBORATED"
    # the corroborated master would normally render fact — the CAP overrides it down
    assert view.inherited_subtype.authority == "unverified"
    assert all(e.authority == "unverified" for e in view.inherited_edges)
    assert view.inherits_as_fact is False
    # auditable + reversible: the full chain is still recorded for trace + reject
    assert view.snap_chain.hops == 2


def test_above_floor_multihop_off_corroborated_master_stays_fact():
    prior = SnapChain(edges=(
        SnapEdge("offering_master:H100", "x", 0,
                 SnapEvidence("exact:name", "H100", "x"), 1.0),
    ))
    snapper = OriginSnapper.from_view(
        _origin_view(master_cs="authoritative"),
        prior_chains={"offering_master:H100": prior},
    )
    view = snapper.snap("H100", surface_type="PRODUCT")
    assert view.effective_confidence >= 0.5
    assert view.capped is False and view.flag == ""
    assert view.inherits_as_fact is True


def test_capped_helper_floor_boundary():
    assert capped_below_floor(0.49, floor=0.5) is True
    assert capped_below_floor(0.5, floor=0.5) is False


# ── reversibility (auditable + non-destructive) ───────────────────────────────
def test_origin_view_restore_is_reversible():
    view = OriginSnapper.from_view(_origin_view()).snap("H100", surface_type="PRODUCT")
    restored = view.restore()
    assert restored.snapped is False and restored.canonical_id is None
    # restore preserves the ORIGINAL pre-snap identity tier
    assert restored.corroboration_status == "uncorroborated"
