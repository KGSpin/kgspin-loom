"""Loom as a consumer of edge ``direction``.

An ``undirected`` edge is ONE fact on its canonical (lo, hi) pair: stored once,
traversable from either endpoint, never materialised twice when the reverse order
arrives — in the World join, the store-path ``resolve_view``, the stitch, the corpus
loader, origin snapping and the dry-run gate. A record with no ``direction`` is
directed and behaves exactly as before (the protected subgroup).
"""

from __future__ import annotations

import importlib

import pytest
from gog_fakes import build_index

from kgspin_interface.join_spec import JoinSpec

from kgspin_loom.build.entity_resolution import canonicalize_world
from kgspin_loom.build.world_graph import (
    World,
    _active_edges,
    _bfs_bounded,
    source_from_collapsed_triples,
    source_from_edge_list,
)
from kgspin_loom.engine.assembly import resolve_view
from kgspin_loom.gate.dry_run import DryRunAnalyzer, Promotion
from kgspin_loom.gate.edge_transition import UNCORROBORATED
from kgspin_loom.gate.repository import InMemoryGraphRepository
from kgspin_loom.ingest.batch_runner import Provenance
from kgspin_loom.join_strategies import legacy_no_op_join_spec
from kgspin_loom.loader.corpus_loader import _relationship_rows
from kgspin_loom.relation_direction import (
    DIRECTED,
    DIRECTION_RULE_VERSION,
    UNDIRECTED,
    DirectionDefect,
    canonical_pair,
    edge_direction,
    endpoint_sort_key,
)
from kgspin_loom.snapping import InMemoryCandidateProvider, MasterCandidate, SnappingEngine
from kgspin_loom.snapping.origin import OriginGraphIndex
from kgspin_loom.stitch.naive_join import Graph, StitchSpec, near_misses, stitch_two_hop

sp = importlib.import_module("kgspin_loom.provenance.stitch_provenance")

PRED = "rel_sym"  # an arbitrary predicate token: loom keys only off ``direction``


def _rec(s: str, o: str, *, direction: str | None = UNDIRECTED, doc: str = "d") -> dict:
    rec = {"subject": s, "subject_type": "T", "predicate": PRED, "object": o,
           "object_type": "T", "doc_id": doc, "doc_path": "", "evidence_text": ""}
    if direction is not None:
        rec["direction"] = direction
    return rec


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ── the shared helper (vendored from kgspin-core) ───────────────────────────────
def test_direction_absent_reads_directed_and_bad_value_is_refused():
    assert edge_direction({}) == DIRECTED
    assert edge_direction({"direction": None}) == DIRECTED
    assert edge_direction(_Obj(direction=UNDIRECTED)) == UNDIRECTED
    assert edge_direction(_Obj()) == DIRECTED
    with pytest.raises(DirectionDefect):
        edge_direction({"direction": "bidirectional"})


def test_canonical_pair_is_bytewise_id_then_nfc_surface_and_order_invariant():
    a, b = ("T|b", "B"), ("T|a", "A")
    assert canonical_pair(a, b)[:2] == canonical_pair(b, a)[:2] == (b, a)
    assert canonical_pair(a, b)[2] is True and canonical_pair(b, a)[2] is False
    # byte-wise, not locale: uppercase (0x5A) sorts before lowercase (0x61)
    assert canonical_pair(("a", None), ("Z", None))[0] == ("Z", None)
    # surface tie-break is NFC-normalised: composed and decomposed é are one key
    assert endpoint_sort_key("x", "é") == endpoint_sort_key("x", "é")


# ── World join: one edge, both ways ───────────────────────────────────────────
def test_world_undirected_pair_in_both_orders_is_one_edge_traversable_both_ways():
    w = World()
    w.add_edge_record("L", "s1", "deterministic", "m", _rec("Alpha", "Beta", doc="d1"))
    w.add_edge_record("L", "s1", "deterministic", "m", _rec("Beta", "Alpha", doc="d2"))
    assert len(w.edges) == 1
    (edge,) = w.edges.values()
    assert (edge["from"], edge["to"], edge["direction"]) == ("T|alpha", "T|beta", UNDIRECTED)
    assert [r["doc_id"] for r in edge["doc_refs"]] == ["d1", "d2"]
    active = _active_edges(w, {"L"}, "all")
    for seed, other in (("T|alpha", "T|beta"), ("T|beta", "T|alpha")):
        served, _ = _bfs_bounded(w, active, [seed], hops=1, max_nodes=10)
        assert other in served


def test_world_directed_records_are_unchanged():
    w = World()
    w.add_edge_record("L", "s1", "deterministic", "m", _rec("Alpha", "Beta", direction=None))
    w.add_edge_record("L", "s1", "deterministic", "m", _rec("Beta", "Alpha", direction=None))
    assert len(w.edges) == 2
    assert all("direction" not in e for e in w.edges.values())
    # explicit ``directed`` builds the identical edge set as an absent field
    w2 = World()
    w2.add_edge_record("L", "s1", "deterministic", "m", _rec("Alpha", "Beta", direction=DIRECTED))
    w2.add_edge_record("L", "s1", "deterministic", "m", _rec("Beta", "Alpha", direction=DIRECTED))
    assert w2.edges == w.edges and w2.adjacency == w.adjacency


def test_entity_resolution_remap_resorts_an_undirected_pair_onto_one_edge():
    # "AA" sorts before "Alpha" and "ZZ" after it, so the two stored pairs are
    # (aa, alpha) and (alpha, zz); both fold onto master M:1 → ONE canonical edge.
    w = World()
    w.add_edge_record("L", "s1", "deterministic", "m", _rec("AA", "Alpha"))
    w.add_edge_record("L", "s1", "deterministic", "m", _rec("Alpha", "ZZ"))
    assert len(w.edges) == 2
    engine = SnappingEngine(InMemoryCandidateProvider([MasterCandidate(
        canonical_id="M:1", master_type="m", canonical_surface="AA",
        exact_keys=[("AA", "name"), ("ZZ", "name")], search_terms=["AA", "ZZ"])]))
    canonicalize_world(w, engine)
    assert len(w.edges) == 1
    (edge,) = w.edges.values()
    assert (edge["from"], edge["to"], edge["direction"]) == ("M:1", "T|alpha", UNDIRECTED)


def test_loaders_carry_direction_only_when_present():
    src = {"lens": "L", "id": "s1"}
    data = {"entities": [{"text": "Alpha", "entity_type": "T"}, {"text": "Beta", "entity_type": "T"}],
            "relationships": [{"subject": "Alpha", "predicate": PRED, "object": "Beta",
                               "direction": UNDIRECTED},
                              {"subject": "Alpha", "predicate": "p2", "object": "Beta"}]}
    out = source_from_edge_list(data, src)
    assert out["relationships"][0]["direction"] == UNDIRECTED
    assert out["records"][0]["direction"] == UNDIRECTED
    assert "direction" not in out["relationships"][1] and "direction" not in out["records"][1]
    triples = {"mvp_collapsed_triples": [{"subject_text": "A", "subject_type": "T",
                                          "predicate": PRED, "object_text": "B",
                                          "object_type": "T", "direction": UNDIRECTED}]}
    assert source_from_collapsed_triples(triples, src)["records"][0]["direction"] == UNDIRECTED


# ── corpus loader: written once ───────────────────────────────────────────────
def test_corpus_loader_writes_one_row_for_both_orders():
    rows = _relationship_rows({"source_id": "s1", "lens": "L",
                               "records": [_rec("Beta", "Alpha"), _rec("Alpha", "Beta")]})
    assert len(rows) == 1
    (row,) = rows
    assert (row["subject_id"], row["object_id"], row["direction"]) == ("T|alpha", "T|beta", UNDIRECTED)
    assert (row["subject_surface"], row["object_surface"]) == ("Alpha", "Beta")
    directed = _relationship_rows({"source_id": "s1", "lens": "L",
                                   "records": [_rec("Beta", "Alpha", direction=None),
                                               _rec("Alpha", "Beta", direction=None)]})
    assert len(directed) == 2 and all("direction" not in r for r in directed)


# ── stitch join: read from either endpoint ────────────────────────────────────
def _stitch(left_rels, right_rels):
    left = Graph("L", entities=[{"text": "Hub", "entity_type": "B"}], relationships=left_rels)
    right = Graph("R", relationships=right_rels)
    return stitch_two_hop(left, right, bridge_type="B", left_predicate="lp", right_predicate="rp")


def test_stitch_reads_an_undirected_hop_from_either_endpoint():
    # stored canonical order puts the bridge FIRST on the left hop and LAST on the right
    paths = _stitch([{"subject": "Hub", "predicate": "lp", "object": "Seed", "direction": UNDIRECTED}],
                    [{"subject": "Target", "predicate": "rp", "object": "Hub", "direction": UNDIRECTED}])
    assert [(p.seed, p.bridge, p.target) for p in paths] == [("seed", "hub", "target")]
    # the same orientation, directed, does not stitch (unchanged behaviour)
    assert _stitch([{"subject": "Hub", "predicate": "lp", "object": "Seed"}],
                   [{"subject": "Target", "predicate": "rp", "object": "Hub"}]) == []


def test_near_misses_read_an_undirected_right_hop_from_either_endpoint():
    left = Graph("L", entities=[{"text": "Widget Pro", "entity_type": "B"}])
    right = Graph("R", relationships=[{"subject": "Target", "predicate": "rp",
                                       "object": "Widget", "direction": UNDIRECTED}])
    misses = near_misses(left, right, bridge_type="B", right_predicate="rp")
    assert [m.right_surface for m in misses] == ["widget"]


def test_graph_from_dict_carries_direction():
    g = Graph.from_dict({"relationships": [{"subject": "a", "predicate": "p", "object": "b",
                                             "direction": UNDIRECTED},
                                            {"subject": "a", "predicate": "q", "object": "b"}]}, "L")
    assert g.relationships[0]["direction"] == UNDIRECTED
    assert "direction" not in g.relationships[1]


# ── store-path join (resolve_view) ────────────────────────────────────────────
def _idx(direction: str | None):
    ents = [{"type": "T", "surface": "Alpha"}, {"type": "T", "surface": "Beta"}]
    idx = build_index({"sgA": {"lens": "L", "entities": ents, "rels": [("Alpha", PRED, "Beta")]},
                       "sgB": {"lens": "L", "entities": ents, "rels": [("Beta", PRED, "Alpha")]}})
    if direction is not None:
        for r in idx.relationships.values():
            r["direction"] = direction
    return idx


def test_resolve_view_aggregates_both_orders_of_an_undirected_pair_into_one_edge():
    view = resolve_view(_idx(UNDIRECTED), ["sgA", "sgB"])
    assert len(view["edges"]) == 1
    (edge,) = view["edges"]
    assert (edge["from"], edge["to"], edge["direction"]) == ("T|alpha", "T|beta", UNDIRECTED)
    assert edge["corroboration_count"] == 2 and edge["evidence_count"] == 2


def test_resolve_view_directed_rows_unchanged():
    view = resolve_view(_idx(None), ["sgA", "sgB"])
    assert len(view["edges"]) == 2
    assert all("direction" not in e for e in view["edges"])


def test_resolve_view_unkeyed_undirected_pair_renders_once():
    idx = _idx(UNDIRECTED)
    # move both rows to the unkeyed (no source document) render-only path
    for rid in list(idx.relationships):
        idx.unkeyed_relationships[rid] = idx.relationships[rid]
    for sgid, sg in list(idx.source_graphs.items()):
        idx.source_graphs[sgid] = type(sg)(source_graph_id=sg.source_graph_id, lens=sg.lens,
                                           canonical_keys=sg.canonical_keys,
                                           entity_ids=sg.entity_ids, rel_ids=())
    view = resolve_view(idx, ["sgA", "sgB"])
    derived = [e for e in view["edges"] if e.get("edge_kind") == "derived"]
    assert len(derived) == 1 and derived[0]["direction"] == UNDIRECTED


# ── snapping: one fact in the origin graph ────────────────────────────────────
def _origin(rels):
    ents = [_Obj(entity_id="E1", name="Alpha", master_type="T", entity_type="T"),
            _Obj(entity_id="E2", name="Beta", master_type="T", entity_type="T")]
    return {m.canonical_id: m.edges for m in OriginGraphIndex.from_view(
        _Obj(entities=ents, relationships=rels)).masters}


def test_origin_snap_inherits_an_undirected_pair_once_per_endpoint():
    edges = _origin([_Obj(subject_id="E1", object_id="E2", predicate=PRED, source_doc_id="d1",
                          direction=UNDIRECTED),
                     _Obj(subject_id="E2", object_id="E1", predicate=PRED, source_doc_id="d2",
                          direction=UNDIRECTED)])
    assert [(e.neighbor_id, e.direction) for e in edges["E1"]] == [("E2", UNDIRECTED)]
    assert [(e.neighbor_id, e.direction) for e in edges["E2"]] == [("E1", UNDIRECTED)]


def test_origin_snap_directed_unchanged():
    edges = _origin([_Obj(subject_id="E1", object_id="E2", predicate=PRED, source_doc_id="d1")])
    assert [(e.neighbor_id, e.direction) for e in edges["E1"]] == [("E2", "out")]
    assert [(e.neighbor_id, e.direction) for e in edges["E2"]] == [("E1", "in")]


# ── dry-run gate: one fact, one op ────────────────────────────────────────────
PROV = Provenance(code_sha="c0", bundle_version="b1", pipeline_version="p1")


def _gate(direction: str | None):
    rows = [{"rel_id": "rA", "predicate": PRED, "subject_id": "E1", "object_id": "E2",
             "corroboration_status": UNCORROBORATED},
            {"rel_id": "rB", "predicate": PRED, "subject_id": "E2", "object_id": "E1",
             "corroboration_status": UNCORROBORATED}]
    if direction is not None:
        for r in rows:
            r["direction"] = direction
    return DryRunAnalyzer(InMemoryGraphRepository(rows)).analyze(
        [Promotion(rel_id=r, provenance=PROV, evidence=("m:E1",)) for r in ("rA", "rB")])


def test_dry_run_folds_both_orders_of_an_undirected_pair_into_one_op():
    report, plan = _gate(UNDIRECTED)
    assert [op.rel_id for op in plan.ops] == ["rA"]
    assert plan.folded_undirected == (("rB", "rA"),)
    assert report.edges_changed == 1 and report.by_predicate == {PRED: 1}
    assert report.as_dict()["undirected_folds"] == 1 and report.passed


def test_dry_run_directed_report_unchanged():
    report, plan = _gate(None)
    assert [op.rel_id for op in plan.ops] == ["rA", "rB"]
    assert plan.folded_undirected == ()
    assert "undirected_folds" not in report.as_dict()


# ── provenance: the join-spec hash folds the direction rule version ───────────
def _spec() -> JoinSpec:
    return legacy_no_op_join_spec(StitchSpec(
        bridge_type="B", seed_type="S", target_type="T", left_predicate="lp", right_predicate="rp"))


def test_join_spec_hash_includes_the_direction_rule_version(monkeypatch):
    spec = _spec()
    assert sp.join_spec_canonical_dict(spec)["direction_rule_version"] == DIRECTION_RULE_VERSION
    assert sp.stitch_provenance(spec)["direction_rule_version"] == DIRECTION_RULE_VERSION
    before = sp.join_spec_content_hash(spec)
    monkeypatch.setattr(sp, "DIRECTION_RULE_VERSION", "next-rule")
    assert sp.join_spec_content_hash(spec) != before
