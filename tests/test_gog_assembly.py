"""Source-graph assembly + inverted bridge index."""

from __future__ import annotations

from gog_fakes import build_index

from kgspin_loom.engine.assembly import resolve_view

LAKE = {
    "edgar:NVDA": {
        "lens": "financial",
        "entities": [
            {"type": "COMPANY", "surface": "NVIDIA", "master_type": "company_master"},
            {"type": "CHIP", "surface": "H100"},
            {"type": "CHIP", "surface": "Blackwell"},
        ],
        "rels": [("NVIDIA", "offers", "H100"), ("NVIDIA", "offers", "Blackwell")],
    },
    "arxiv:1": {
        "lens": "research",
        "entities": [
            {"type": "RESEARCH_LAB", "surface": "NVIDIA"},
            {"type": "CHIP", "surface": "H100"},
            {"type": "METHOD", "surface": "transformer"},
        ],
        "rels": [("transformer", "trains_on", "H100")],
    },
    "edgar:AMD": {
        "lens": "financial",
        "entities": [
            {"type": "COMPANY", "surface": "AMD", "master_type": "company_master"},
            {"type": "CHIP", "surface": "H100"},
            {"type": "CHIP", "surface": "MI300X"},
        ],
        "rels": [("AMD", "offers", "MI300X")],
    },
    "arxiv:2": {
        "lens": "research",
        "entities": [
            {"type": "CHIP", "surface": "MI300X"},
            {"type": "METHOD", "surface": "LoRA"},
        ],
        "rels": [("LoRA", "trains_on", "MI300X")],
    },
}


def test_source_graphs_are_addressable_atoms_keyed_by_source():
    idx = build_index(LAKE)
    assert set(idx.source_graphs) == set(LAKE)
    nvda = idx.source_graphs["edgar:NVDA"]
    assert nvda.lens == "financial"
    assert "CHIP|h100" in nvda.canonical_keys
    assert "COMPANY|nvidia" in nvda.canonical_keys


def test_inverted_index_maps_canonical_key_to_holders():
    idx = build_index(LAKE)
    assert idx.by_canonical_key["CHIP|h100"] == frozenset(
        {"edgar:NVDA", "arxiv:1", "edgar:AMD"}
    )
    assert idx.document_frequency("CHIP|h100") == 3
    assert idx.document_frequency("CHIP|mi300x") == 2
    # a single-document key is not a bridge
    assert idx.document_frequency("CHIP|blackwell") == 1


def test_bridges_for_finds_shared_canonical_entities():
    idx = build_index(LAKE)
    bridges = idx.bridges_for("edgar:NVDA")
    # NVDA bridges to arxiv:1 + edgar:AMD via H100; NVIDIA surface differs by type
    assert "CHIP|h100" in bridges
    assert bridges["CHIP|h100"] == {"arxiv:1", "edgar:AMD"}
    # Blackwell is unique to NVDA → not a bridge
    assert "CHIP|blackwell" not in bridges


def test_bridge_rule_admits_filters_bridge_types():
    idx = build_index(LAKE)
    only_chip = idx.bridges_for(
        "edgar:NVDA",
        admits=lambda k, m: m.get("entity_type", "").upper() == "CHIP",
    )
    assert set(only_chip) == {"CHIP|h100"}


def test_bridges_for_excludes_already_expanded_keys():
    idx = build_index(LAKE)
    bridges = idx.bridges_for("edgar:NVDA", exclude={"CHIP|h100"})
    assert "CHIP|h100" not in bridges


def test_resolve_view_dedups_shared_entities_by_construction():
    idx = build_index(LAKE)
    view = resolve_view(idx, ["edgar:NVDA", "arxiv:1"])
    # H100 referenced by both source-graphs → ONE node, marked shared.
    h100 = [n for n in view["nodes"] if n["canonical_key"] == "CHIP|h100"]
    assert len(h100) == 1
    assert h100[0]["shared"] is True
    assert set(h100[0]["source_graph_ids"]) == {"edgar:NVDA", "arxiv:1"}
    assert view["stats"]["dedup_count"] == 1  # exactly H100 is shared here


def test_resolve_view_edges_join_on_canonical_node_id():
    idx = build_index(LAKE)
    view = resolve_view(idx, ["edgar:NVDA", "arxiv:1"])
    keys = {(e["from"], e["predicate"], e["to"]) for e in view["edges"]}
    assert ("COMPANY|nvidia", "offers", "CHIP|h100") in keys
    assert ("METHOD|transformer", "trains_on", "CHIP|h100") in keys


def test_seed_resolution_by_key_surface_and_sgid():
    idx = build_index(LAKE)
    assert idx.seed_source_graphs("edgar:NVDA") == ["edgar:NVDA"]
    # bare surface "H100" → all holders of the CHIP|h100 key
    assert set(idx.seed_source_graphs("H100")) == {"edgar:NVDA", "arxiv:1", "edgar:AMD"}
    # canonical key directly
    assert set(idx.seed_source_graphs("CHIP|mi300x")) == {"edgar:AMD", "arxiv:2"}


def test_type_disagreement_without_master_id_drops_the_bridge():
    # COMPANY|nvidia (edgar) vs RESEARCH_LAB|nvidia (arxiv): different TYPE, no
    # canonical_id → different bridge keys → no bridge forms (documented behaviour).
    lake = {
        "edgar:X": {"lens": "financial", "entities": [
            {"type": "COMPANY", "surface": "NVIDIA"}], "rels": []},
        "arxiv:X": {"lens": "research", "entities": [
            {"type": "RESEARCH_LAB", "surface": "NVIDIA"}], "rels": []},
    }
    idx = build_index(lake)
    assert idx.bridges_for("edgar:X") == {}
    assert idx.document_frequency("COMPANY|nvidia") == 1


def test_master_canonical_id_bridges_across_type_disagreement_and_dedups():
    # finding 5: when both surfaces resolve to the SAME master canonical_id, the
    # bridge forms DESPITE the TYPE disagreement, and the two keys dedup to ONE node.
    lake = {
        "edgar:X": {"lens": "financial", "entities": [
            {"type": "COMPANY", "surface": "NVIDIA", "canonical_id": "company:NVDA",
             "master_type": "company_master"}], "rels": []},
        "arxiv:X": {"lens": "research", "entities": [
            {"type": "RESEARCH_LAB", "surface": "NVIDIA", "canonical_id": "company:NVDA"}],
            "rels": []},
    }
    idx = build_index(lake)
    # the seam is the master id, shared across both source-graphs
    assert idx.document_frequency("company:NVDA") == 2
    assert idx.bridges_for("edgar:X") == {"company:NVDA": {"arxiv:X"}}
    # both canonical_keys map to the one bridge key
    assert idx.ckey_to_bkey["COMPANY|nvidia"] == "company:NVDA"
    assert idx.ckey_to_bkey["RESEARCH_LAB|nvidia"] == "company:NVDA"
    # resolve_view emits ONE node (id == master id), referenced by both graphs
    view = resolve_view(idx, ["edgar:X", "arxiv:X"])
    nodes = [n for n in view["nodes"] if n["id"] == "company:NVDA"]
    assert len(nodes) == 1
    assert nodes[0]["shared"] is True
    assert set(nodes[0]["source_graph_ids"]) == {"edgar:X", "arxiv:X"}
    assert sorted(nodes[0]["merged_canonical_keys"]) == ["COMPANY|nvidia", "RESEARCH_LAB|nvidia"]
    assert view["stats"]["dedup_count"] == 1


def test_edges_resolve_to_master_node_id_when_canonical_id_present():
    lake = {
        "edgar:X": {"lens": "financial", "entities": [
            {"type": "COMPANY", "surface": "NVIDIA", "canonical_id": "company:NVDA"},
            {"type": "CHIP", "surface": "H100"}],
            "rels": [("NVIDIA", "offers", "H100")]},
    }
    idx = build_index(lake)
    view = resolve_view(idx, ["edgar:X"])
    keys = {(e["from"], e["predicate"], e["to"]) for e in view["edges"]}
    # the edge subject resolves to the master node id, not the raw COMPANY|nvidia key
    assert ("company:NVDA", "offers", "CHIP|h100") in keys


def test_store_assembly_is_one_bulk_read_no_n_plus_one():
    # The store-backed path assembles from ONE bulk
    # ``query(GraphQuery(...))`` (the sanctioned unbounded whole-graph read) — no N+1.
    # That ONE read now opts into the per-node
    # document-membership SET so orphan entities are attributable — still a single read.
    from kgspin_interface.graph_store import GraphQuery, GraphView

    from kgspin_loom.engine.assembly import AssemblyIndex

    calls = []

    class CountingStore:
        def query(self, q):
            calls.append(q)
            return GraphView()

    AssemblyIndex.from_store(CountingStore())
    assert len(calls) == 1  # exactly one bulk read
    assert calls[0] == GraphQuery(include_membership=True)
