"""Store-backed assembly + expansion over the injected ``GraphStore`` port.

loom now consumes the typed ``GraphStore`` port instead of a DB client. These tests
drive the whole engine over the in-memory :class:`InMemoryGraphStore` fake: assembly
(``from_store``), the one-bulk-read / no-N+1 guarantee, the ``source_doc_id is None``
partition rule, cross-document bridging on ``entity_id``, the build facade, the
expansion generator, and the edge → source-sentence-by-id evidence path.
"""

from __future__ import annotations

from kgspin_interface.graph_store import (
    Entity,
    EvidenceProvenance,
    GraphQuery,
    GraphStore,
    GraphWithProvenance,
    Relationship,
    RelationshipDetail,
    SourceSpan,
)

from kgspin_interface.provenance import ProvenanceTriple

from kgspin_loom.engine import service
from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.expansion import ExpansionEngine

from gog_fakes import InMemoryGraphStore, InMemoryManifestStore, build_store

# A small two-document lake that bridges on a shared entity:
#   edgar:NVDA  — NVIDIA --offers--> H100
#   arxiv:2401  — H100   --benchmarks--> MLPerf
# The shared mastered entity_id "CHIP|h100" is the bridge between the two docs.
LAKE = {
    "edgar:NVDA": {
        "entities": [{"type": "COMPANY", "surface": "NVIDIA"}, {"type": "CHIP", "surface": "H100"}],
        "rels": [("NVIDIA", "offers", "H100", "NVIDIA offers the H100 accelerator.")],
    },
    "arxiv:2401": {
        "entities": [{"type": "CHIP", "surface": "H100"}, {"type": "BENCHMARK", "surface": "MLPerf"}],
        "rels": [("H100", "benchmarks", "MLPerf", "The H100 leads the MLPerf benchmark.")],
    },
}


def test_inmemory_store_satisfies_graphstore_protocol():
    store = build_store(LAKE)
    assert isinstance(store, GraphStore)  # runtime_checkable structural check


def test_inmemory_store_kg_scopes_for_document_returns_distinct_persisted_triples():
    # kgspin-interface 56cd27a (2026-08-22) added kg_scopes_for_document to the port; the fake must
    # answer it honestly, not just exist to pass the structural check above.
    store = InMemoryGraphStore()
    seed = build_store(LAKE)
    nvda_details = tuple(
        d for d in seed._details.values() if d.provenance.source_doc_id == "edgar:NVDA"
    )
    t1 = ProvenanceTriple(code_sha="dist-1", bundle_version="b1", pipeline_version="p1")
    t2 = ProvenanceTriple(code_sha="dist-2", bundle_version="b2", pipeline_version="p1")
    store.persist(GraphWithProvenance(relationships=nvda_details, provenance_triple=t1))
    store.persist(GraphWithProvenance(relationships=nvda_details, provenance_triple=t1))
    store.persist(GraphWithProvenance(relationships=nvda_details, provenance_triple=t2))
    assert set(store.kg_scopes_for_document("edgar:NVDA")) == {t1, t2}  # distinct
    assert store.kg_scopes_for_document("arxiv:2401") == ()  # no live atoms -> empty


def test_from_store_partitions_by_source_doc_and_bridges_on_entity_id():
    idx = AssemblyIndex.from_store(build_store(LAKE))
    # one source-graph atom per source document
    assert set(idx.source_graphs) == {"edgar:NVDA", "arxiv:2401"}
    # the shared entity_id is the bridge: present in BOTH documents
    assert idx.by_canonical_key["CHIP|h100"] == frozenset({"edgar:NVDA", "arxiv:2401"})
    # non-shared entities sit in exactly one document
    assert idx.by_canonical_key["COMPANY|nvidia"] == frozenset({"edgar:NVDA"})
    # bridges_for surfaces the cross-doc neighbour via the shared entity_id
    bridges = idx.bridges_for("edgar:NVDA")
    assert bridges == {"CHIP|h100": {"arxiv:2401"}}


def test_from_store_is_one_bulk_read_no_n_plus_one():
    calls: list[GraphQuery] = []
    base = build_store(LAKE)

    class CountingStore(InMemoryGraphStore):
        def query(self, q):  # type: ignore[override]
            calls.append(q)
            return super().query(q)

    counting = CountingStore(list(base._entities.values()), list(base._details.values()))
    AssemblyIndex.from_store(counting)
    assert len(calls) == 1  # exactly one bulk whole-graph read
    # The one read opts into the per-node membership SET so
    # orphan entities are attributable — still exactly one bulk read (no N+1).
    assert calls[0] == GraphQuery(include_membership=True)  # the sanctioned unbounded read


def test_edge_with_no_source_doc_id_is_excluded_from_partition_but_rendered():
    # an edge whose adapter could not attribute it to a document (source_doc_id=None)
    store = InMemoryGraphStore(
        entities=[
            Entity(entity_id="COMPANY|nvidia", entity_type="COMPANY", name="NVIDIA"),
            Entity(entity_id="CHIP|h100", entity_type="CHIP", name="H100"),
        ],
        details=[
            RelationshipDetail(
                rel_id="edgar:NVDA::REL::0",
                subject_id="COMPANY|nvidia",
                predicate="offers",
                object_id="CHIP|h100",
                provenance=EvidenceProvenance(
                    source_span=SourceSpan(char_start=0, char_end=5),
                    source_sentence="NVIDIA offers the H100.",
                    source_doc_id="edgar:NVDA",
                ),
            ),
            # curated/deterministic edge with NO source document
            RelationshipDetail(
                rel_id="curated::REL::0",
                subject_id="COMPANY|nvidia",
                predicate="related_to",
                object_id="CHIP|h100",
                provenance=None,
            ),
        ],
    )
    idx = AssemblyIndex.from_store(store)
    # the unkeyed edge created no atom and no posting
    assert set(idx.source_graphs) == {"edgar:NVDA"}
    assert "curated::REL::0" in idx.unkeyed_relationships
    assert "curated::REL::0" not in idx.relationships
    # but it IS rendered (both endpoints are nodes in the view)
    view = resolve_view(idx, ["edgar:NVDA"])
    preds = {(e["from"], e["predicate"], e["to"]) for e in view["edges"]}
    assert ("COMPANY|nvidia", "offers", "CHIP|h100") in preds
    assert ("COMPANY|nvidia", "related_to", "CHIP|h100") in preds


def test_build_world_graph_stitches_across_the_bridge():
    store = build_store(LAKE)
    result = service.build_world_graph(store, seed="NVIDIA", lens="tech", n=2, k=5)
    assert result["status"] == "complete"
    # the build started at edgar:NVDA and stitched arxiv:2401 across the H100 bridge
    assert set(result["source_graph_ids"]) == {"edgar:NVDA", "arxiv:2401"}
    node_ids = {n["id"] for n in result["view"]["nodes"]}
    assert {"COMPANY|nvidia", "CHIP|h100", "BENCHMARK|mlperf"} <= node_ids
    # H100 is the shared node, rendered once, referenced by both documents
    h100 = next(n for n in result["view"]["nodes"] if n["id"] == "CHIP|h100")
    assert h100["shared"] is True
    assert set(h100["source_graph_ids"]) == {"edgar:NVDA", "arxiv:2401"}


def test_expansion_generator_yields_start_levels_done():
    store = build_store(LAKE)
    idx = AssemblyIndex.from_store(store)
    engine = service.make_engine(idx)
    manifest = engine.start("NVIDIA", "tech", n=2, k=5)
    frames = list(service.iter_expansion_frames(engine, manifest))
    assert frames[0]["type"] == "start"
    assert frames[-1]["type"] == "done"
    assert frames[-1]["status"] == "complete"  # terminal status stamped on drain
    assert any(f.get("type") == "level" for f in frames)
    # at least one level stitched the bridged neighbour
    stitched = [sg for f in frames if f.get("type") == "level" for sg in f["added_source_graph_ids"]]
    assert "arxiv:2401" in stitched


def test_edge_resolves_to_real_source_sentence_by_id():
    # the evidence path: a built edge resolves
    # to its real source sentence via the by-id RelationshipDetail.
    store = build_store(LAKE)
    idx = AssemblyIndex.from_store(store)
    # pick the offers edge from the built index, fetch its evidence by id
    rid = "edgar:NVDA::REL::0"
    detail = store.get_relationship(rid)
    assert detail is not None
    assert detail.provenance is not None
    assert detail.provenance.source_sentence == "NVIDIA offers the H100 accelerator."
    assert detail.provenance.source_doc_id == "edgar:NVDA"
    # and that rid is the one loom assembled for this source-graph
    assert rid in idx.relationships


def test_grow_live_registers_gap_and_surfaces_needs_fetch():
    # only edgar:NVDA is materialized; the catalog knows H100 bridges to an
    # un-fetched arxiv doc. grow_live registers the gap → expansion emits needs_fetch.
    store = build_store({"edgar:NVDA": LAKE["edgar:NVDA"]})
    idx = AssemblyIndex.from_store(store)
    engine = ExpansionEngine(idx)
    manifest = engine.start("NVIDIA", "tech", n=2, k=5)
    mstore = InMemoryManifestStore()
    result = service.grow_live(
        engine,
        manifest,
        source_graph_id="arxiv:pending",
        canonical_key="CHIP|h100",
        provenance={"code_sha": "abc", "bundle_version": "3.1", "pipeline_version": "1"},
        manifest_store=mstore,
    )
    assert result.paused is True
    assert any(g["missing_source_graph_id"] == "arxiv:pending" for g in result.needs_fetch)
