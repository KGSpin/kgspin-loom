"""The test-double's own contract: ``gog_fakes.InMemoryGraphStore`` vs the CURRENT port.

A fake that drifts from the port it stands in for turns every test above it into a
test of a graph store that does not exist. This suite pins the drift-prone parts of
the interface v0.32.0 ``GraphStore`` surface the fake implements — the two exploration reads whose contracts are
about *honesty*, not results:

* :meth:`neighborhood_subgraph` — a bounded window that DECLARES its own remainder.
  Reporting ``complete=True`` on a cut view is the contract violation the port names
  explicitly, so the tests assert the remainder axes, not just the returned nodes.
* :meth:`match_text` — three grains kept apart, exact counts over the FULL match set
  while the id lists are bounded by ``limit``.

Structural conformance itself (``isinstance(store, GraphStore)``) is pinned by
``test_assembly_from_store.py``; this file pins that the methods behave, not merely
that they exist.
"""

from __future__ import annotations

from kgspin_interface.graph_store import (
    EdgeDirection,
    Entity,
    NeighborhoodQuery,
    TextMatchQuery,
)

from gog_fakes import InMemoryGraphStore, build_store

# A three-node chain across two documents:
#   COMPANY|nvidia --offers--> CHIP|h100 --benchmarks--> BENCHMARK|mlperf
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
NVIDIA, H100, MLPERF = "COMPANY|nvidia", "CHIP|h100", "BENCHMARK|mlperf"


# ---------------------------------------------------------------------------
# neighborhood_subgraph — the remainder-declaring read
# ---------------------------------------------------------------------------


def test_neighborhood_is_anchored_and_never_widens_to_a_whole_graph_scan():
    view = build_store(LAKE).neighborhood_subgraph(NeighborhoodQuery(seed_ids=()))
    assert view.entities == () and view.relationships == ()
    assert view.seed_ids == ()


def test_neighborhood_returns_the_whole_component_and_declares_itself_complete():
    view = build_store(LAKE).neighborhood_subgraph(
        NeighborhoodQuery(seed_ids=(NVIDIA,), hops=2)
    )
    assert {e.entity_id for e in view.entities} == {NVIDIA, H100, MLPERF}
    assert len(view.relationships) == 2
    assert view.hops_requested == 2 and view.hops_traversed == 2
    # nothing withheld on any axis ⇒ the one boolean a renderer honors
    assert (view.nodes_beyond_hops, view.nodes_beyond_budget, view.edges_beyond_budget) == (0, 0, 0)
    assert view.complete is True
    # membership stays light unless the caller opts in
    assert all(e.source_doc_ids is None for e in view.entities)


def test_neighborhood_reports_the_hop_frontier_apart_from_the_budget_cut():
    # one hop from NVIDIA reaches H100; MLPerf is adjacent but FURTHER than the bound
    view = build_store(LAKE).neighborhood_subgraph(
        NeighborhoodQuery(seed_ids=(NVIDIA,), hops=1)
    )
    assert {e.entity_id for e in view.entities} == {NVIDIA, H100}
    assert view.hops_traversed == 1
    assert view.nodes_beyond_hops == 1  # the honest "1 more beyond this view"
    assert view.nodes_beyond_budget == 0  # a DEPTH limit, not a size limit
    assert view.complete is False


def test_neighborhood_budget_cut_is_centre_preserving_and_counted():
    view = build_store(LAKE).neighborhood_subgraph(
        NeighborhoodQuery(seed_ids=(NVIDIA,), hops=2, node_budget=2)
    )
    # hop-ordered cut keeps the closest neighborhood (the seed first)
    assert [e.entity_id for e in view.entities] == [NVIDIA, H100]
    assert view.nodes_beyond_budget == 1 and view.nodes_beyond_hops == 0
    assert view.complete is False


def test_neighborhood_edge_budget_is_separate_from_the_node_budget():
    view = build_store(LAKE).neighborhood_subgraph(
        NeighborhoodQuery(seed_ids=(NVIDIA,), hops=2, edge_budget=1)
    )
    assert len(view.entities) == 3  # nodes untouched by the EDGE budget
    assert len(view.relationships) == 1
    assert view.edges_beyond_budget == 1 and view.nodes_beyond_budget == 0
    assert view.complete is False


def test_neighborhood_excludes_predicates_by_name_and_by_prefix():
    store = build_store(LAKE)
    by_name = store.neighborhood_subgraph(
        NeighborhoodQuery(seed_ids=(NVIDIA,), hops=2, exclude_predicates=("benchmarks",))
    )
    assert {e.entity_id for e in by_name.entities} == {NVIDIA, H100}
    assert by_name.nodes_beyond_hops == 0 and by_name.complete is True  # genuinely finite

    by_prefix = store.neighborhood_subgraph(
        NeighborhoodQuery(
            seed_ids=(NVIDIA,), hops=2, exclude_predicate_prefixes=("bench",)
        )
    )
    assert {e.entity_id for e in by_prefix.entities} == {NVIDIA, H100}


def test_neighborhood_direction_is_relative_to_the_expanding_frontier():
    store = build_store(LAKE)
    outgoing = store.neighborhood_subgraph(
        NeighborhoodQuery(seed_ids=(NVIDIA,), hops=2, direction=EdgeDirection.OUTGOING)
    )
    assert {e.entity_id for e in outgoing.entities} == {NVIDIA, H100, MLPERF}
    incoming = store.neighborhood_subgraph(
        NeighborhoodQuery(seed_ids=(NVIDIA,), hops=2, direction=EdgeDirection.INCOMING)
    )
    assert {e.entity_id for e in incoming.entities} == {NVIDIA}  # nothing points AT it


def test_neighborhood_membership_is_opt_in():
    view = build_store(LAKE).neighborhood_subgraph(
        NeighborhoodQuery(seed_ids=(H100,), hops=1, include_membership=True)
    )
    h100 = next(e for e in view.entities if e.entity_id == H100)
    assert h100.source_doc_ids == frozenset({"edgar:NVDA", "arxiv:2401"})


# ---------------------------------------------------------------------------
# match_text — three grains, exact counts, bounded lists
# ---------------------------------------------------------------------------


def test_match_text_empty_phrase_yields_an_empty_view():
    view = build_store(LAKE).match_text(TextMatchQuery(text="  "))
    assert view.entity_ids == () and view.relationship_ids == ()
    assert (view.entities_matched, view.aliases_matched, view.sentences_matched) == (0, 0, 0)


def test_match_text_reports_the_three_grains_apart():
    view = build_store(LAKE).match_text(TextMatchQuery(text="h100"))
    assert view.entity_ids == (H100,)  # the NAME grain
    assert view.entities_matched == 1
    # the SOURCE-SENTENCE grain: both documents' sentences mention it
    assert set(view.relationship_ids) == {"edgar:NVDA::REL::0", "arxiv:2401::REL::0"}
    assert view.sentences_matched == 2
    # endpoints come back distinct so a caller can seed a subgraph without a second read
    assert set(view.relationship_endpoint_ids) == {NVIDIA, H100, MLPERF}
    assert view.complete is True and view.index_available is True


def test_match_text_alias_grain_is_reported_separately_from_the_name_grain():
    store = InMemoryGraphStore(
        entities=[Entity(entity_id=H100, entity_type="CHIP", name="H100", aliases=("Hopper H100",))],
        details=[],
    )
    view = store.match_text(TextMatchQuery(text="hopper"))
    assert view.entity_ids == ()  # the NAME does not contain it
    assert view.alias_entity_ids == (H100,) and view.aliases_matched == 1


def test_match_text_counts_stay_exact_when_the_id_list_is_cut_by_limit():
    view = build_store(LAKE).match_text(TextMatchQuery(text="h100", limit=1))
    assert len(view.relationship_ids) == 1  # the LIST is bounded…
    assert view.sentences_matched == 2  # …the COUNT is not
    assert view.complete is False  # and the view says so


def test_match_text_grain_toggles_are_honored():
    view = build_store(LAKE).match_text(
        TextMatchQuery(text="h100", match_evidence_sentences=False)
    )
    assert view.relationship_ids == () and view.sentences_matched == 0
    assert view.entity_ids == (H100,)
