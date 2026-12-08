"""Edge-evidence aggregation in ``resolve_view`` (the root fix).

Every edge (triple) carries the FULL append-only ``evidence`` array of the rows that
assert it, with BOTH counts:

  * ``evidence_count``      — ROW count  (one entry per asserting row)
  * ``corroboration_count`` — DOCUMENT count (#distinct ``source_graph_id``) — THE signal

B1 — the two counts diverge: one document asserting a triple in N sentences = N rows
but ONE corroboration. M1 — per-row scalars reconciled rank-max (born-authoritative iff
ANY row qualifies), order-independent. M3 — the ``dict[key→edge]`` key-set still suppresses
derived/snap duplicates of an extracted triple. M4 — derived/unkeyed AND snap/same_as
identity edges carry NO ``evidence`` array and ``corroboration_count == 0`` (0 fabrication).
"""

from __future__ import annotations

from kgspin_interface.graph_store import (
    CorroborationStatus,
    Entity,
    EvidenceProvenance,
    RelationshipDetail,
    SourceSpan,
)

from kgspin_loom.engine import service
from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.readtime import ReadTimeSnapper

from gog_fakes import InMemoryGraphStore

AUTHORITATIVE = str(CorroborationStatus.AUTHORITATIVE)


# ── from_rows fixture builders — full control of source_id / extraction_class / confidence ──
def _ent(sgid: str, ckey: str) -> dict:
    etype, surface = ckey.split("|", 1)
    return {
        "entity_id": f"{sgid}::{ckey}", "source_id": sgid, "domain": "",
        "entity_type": etype.upper(), "canonical_surface": surface,
        "canonical_key": ckey, "canonical_id": None,
        "master_type": None, "corroboration_status": None,
    }


def _rel(rid: str, sgid: str, subj: str, pred: str, obj: str,
         xclass: str = "extracted", conf=None) -> dict:
    return {
        "rel_id": rid, "source_id": sgid, "domain": "",
        "predicate": pred, "subject_id": subj, "object_id": obj,
        "extraction_class": xclass, "confidence": conf,
    }


def _index(rel_rows: list[dict]) -> AssemblyIndex:
    """Build an index whose entities are exactly the endpoints of ``rel_rows`` (per
    source-graph), so every edge endpoint resolves to a rendered node."""
    ents, seen = [], set()
    for r in rel_rows:
        for ckey in (r["subject_id"], r["object_id"]):
            k = (r["source_id"], ckey)
            if k not in seen:
                seen.add(k)
                ents.append(_ent(r["source_id"], ckey))
    return AssemblyIndex.from_rows(ents, rel_rows)


def _extracted_edge(view: dict, pred: str = "offers") -> dict:
    return next(e for e in view["edges"]
                if e["edge_kind"] == "extracted" and e["predicate"] == pred)


NV, H100 = "COMPANY|nvidia", "CHIP|h100"


# ── B1: single-source is additive-equivalent to the legacy single-edge dict ───────────
def test_single_source_is_additive_equivalent():
    idx = _index([_rel("g1::r0", "g1", NV, "offers", H100, xclass="curated", conf=0.9)])
    edge = _extracted_edge(resolve_view(idx, ["g1"]))

    # the new array fields
    assert edge["evidence_count"] == 1
    assert edge["corroboration_count"] == 1
    assert edge["evidence"] == [{
        "source_graph_id": "g1", "rel_id": "g1::r0",
        "extraction_class": "curated", "confidence": 0.9,
    }]
    # the legacy scalars are unchanged for a single-source edge (behaviour-equivalent)
    assert edge["from"] == NV and edge["to"] == H100 and edge["predicate"] == "offers"
    assert edge["source_graph_id"] == "g1"
    assert edge["extraction_class"] == "curated"
    assert edge["confidence"] == 0.9
    # purely additive: the evidence-array fields + the holistic-confidence fields
    # are new on top of the legacy keys.
    legacy_keys = {"from", "to", "predicate", "domain", "source_graph_id",
                   "extraction_class", "confidence", "edge_kind", "corroboration_status"}
    assert set(edge) - legacy_keys == {
        "evidence", "evidence_count", "corroboration_count",
        "confidence_score", "score_factors",
    }


# ── B1: same-document multi-row → N rows but ONE corroboration ────────────────────────
def test_same_doc_multi_row_counts_rows_not_documents():
    # ONE source-graph asserts NVIDIA→offers→H100 in TWO sentences (two rows).
    idx = _index([
        _rel("g1::r0", "g1", NV, "offers", H100),
        _rel("g1::r1", "g1", NV, "offers", H100),
    ])
    edge = _extracted_edge(resolve_view(idx, ["g1"]))
    assert edge["evidence_count"] == 2            # two ROWS
    assert edge["corroboration_count"] == 1       # ONE document
    assert [e["rel_id"] for e in edge["evidence"]] == ["g1::r0", "g1::r1"]


# ── B1: N distinct source-graphs → N rows AND N corroborations ────────────────────────
def test_n_distinct_sources_corroborate_n():
    rows = [_rel(f"{g}::r0", g, NV, "offers", H100) for g in ("g1", "g2", "g3")]
    edge = _extracted_edge(resolve_view(_index(rows), ["g1", "g2", "g3"]))
    assert edge["evidence_count"] == 3
    assert edge["corroboration_count"] == 3
    # ONE edge per triple — never N edges (the drop-the-other-N−1 bug is gone)
    assert len([e for e in resolve_view(_index(rows), ["g1", "g2", "g3"])["edges"]
                if e["predicate"] == "offers"]) == 1


# ── M1: born-authoritative iff ANY row qualifies (rank-max, not first-row) ────────────
def test_born_authoritative_if_any_row_qualifies():
    # g1 asserts via a non-backbone class, g2 via the verified backbone (deterministic).
    rows = [
        _rel("g1::r0", "g1", NV, "offers", H100, xclass="paraphrase"),
        _rel("g2::r0", "g2", NV, "offers", H100, xclass="deterministic"),
    ]
    edge = _extracted_edge(resolve_view(_index(rows), ["g1", "g2"]))
    assert edge["corroboration_status"] == AUTHORITATIVE
    # the top-level representative class is the born-authoritative one, not the first row
    assert edge["extraction_class"] == "deterministic"


def test_no_row_qualifies_is_not_authoritative():
    rows = [
        _rel("g1::r0", "g1", NV, "offers", H100, xclass="paraphrase"),
        _rel("g2::r0", "g2", NV, "offers", H100, xclass="inferred"),
    ]
    edge = _extracted_edge(resolve_view(_index(rows), ["g1", "g2"]))
    assert edge["corroboration_status"] != AUTHORITATIVE


# ── M1 + m2: aggregation is order-independent (shuffle rows → identical edge) ──────────
def test_aggregation_is_order_independent():
    forward = [
        _rel("g1::r0", "g1", NV, "offers", H100, xclass="paraphrase", conf=0.3),
        _rel("g2::r0", "g2", NV, "offers", H100, xclass="deterministic", conf=0.7),
    ]
    reverse = list(reversed(forward))
    e1 = _extracted_edge(resolve_view(_index(forward), ["g1", "g2"]))
    e2 = _extracted_edge(resolve_view(_index(reverse), ["g2", "g1"]))
    # evidence is sorted by (source_graph_id, rel_id) — stable regardless of input order
    assert e1["evidence"] == e2["evidence"]
    assert [e["source_graph_id"] for e in e1["evidence"]] == ["g1", "g2"]
    # every derived scalar is order-independent too
    for k in ("corroboration_status", "extraction_class", "confidence",
              "source_graph_id", "evidence_count", "corroboration_count"):
        assert e1[k] == e2[k]
    assert e1["corroboration_status"] == AUTHORITATIVE   # deterministic row qualifies


# ── M3: the dict key-set still suppresses a derived duplicate of an extracted triple ──
def test_derived_duplicate_of_extracted_triple_is_suppressed():
    idx = _index([_rel("g1::r0", "g1", NV, "offers", H100, xclass="curated")])
    # a derived (unkeyed, no document) row collides with the extracted triple, and a
    # second derived row is a genuinely new triple between rendered nodes.
    idx.unkeyed_relationships["u0"] = {
        "rel_id": "u0", "source_id": "", "domain": "", "predicate": "offers",
        "subject_id": NV, "object_id": H100, "extraction_class": "", "confidence": None,
    }
    idx.unkeyed_relationships["u1"] = {
        "rel_id": "u1", "source_id": "", "domain": "", "predicate": "peer_of",
        "subject_id": NV, "object_id": H100, "extraction_class": "", "confidence": None,
    }
    view = resolve_view(idx, ["g1"])

    offers = [e for e in view["edges"] if e["predicate"] == "offers"]
    assert len(offers) == 1                       # NOT double-emitted
    assert offers[0]["edge_kind"] == "extracted"  # extracted wins the key
    assert offers[0]["evidence"][0]["rel_id"] == "g1::r0"
    # the genuinely-new derived triple is still emitted (a different key) — honest
    peer = [e for e in view["edges"] if e["predicate"] == "peer_of"]
    assert len(peer) == 1
    assert peer[0]["edge_kind"] == "derived"


# ── M4: snap / same_as and derived edges carry NO array and 0 corroboration ───────────
def _master(eid, name, ticker):
    from kgspin_interface.graph_store import Alias
    return Entity(entity_id=eid, entity_type="COMPANY", name=name,
                  master_type="company_master", extraction_method="edgar",
                  alias_entries=(Alias(surface=ticker, kind="ticker"),))


def _detail(rid, subj, pred, obj, doc_id):
    sent = f"{subj} {pred} {obj}."
    prov = (EvidenceProvenance(source_span=SourceSpan(char_start=0, char_end=len(sent)),
                               source_sentence=sent, source_doc_id=doc_id)
            if doc_id is not None else None)
    return RelationshipDetail(rel_id=rid, subject_id=subj, predicate=pred,
                              object_id=obj, provenance=prov)


def _snap_store_index():
    ents = [
        Entity(entity_id="COMPANY|genmab", entity_type="COMPANY", name="Genmab"),
        Entity(entity_id="DRUG|antibody", entity_type="DRUG", name="Antibody"),
        Entity(entity_id="COMPANY|astrazeneca", entity_type="COMPANY", name="AstraZeneca"),
        _master("company_master:GMAB", "Genmab", "GMAB"),
        Entity(entity_id="filing:GMAB", entity_type="FILING", name="GMAB-10K"),
    ]
    details = [
        _detail("edgar:GMAB::0", "COMPANY|genmab", "develops", "DRUG|antibody", "edgar:GMAB"),
        _detail("master:GMAB::0", "company_master:GMAB", "files", "filing:GMAB", "master:GMAB"),
        # a derived (no source document) industry_peer edge between rendered nodes
        _detail("peer::0", "COMPANY|genmab", "industry_peer", "COMPANY|astrazeneca", None),
        # a registration so AstraZeneca is a rendered endpoint of a kept source-graph
        _detail("edgar:AZN::0", "COMPANY|astrazeneca", "develops", "DRUG|antibody", "edgar:AZN"),
    ]
    store = InMemoryGraphStore(ents, details)
    from kgspin_interface.graph_store import GraphQuery
    view = store.query(GraphQuery())
    index = AssemblyIndex.from_graph_view(view)
    snapper = ReadTimeSnapper.from_view(view, config=SnapConfig())
    service.snap_world(index, snapper)
    return index


def test_snap_and_derived_edges_carry_no_array_zero_corroboration():
    index = _snap_store_index()
    view = resolve_view(index, ["edgar:GMAB", "edgar:AZN", "master:GMAB"])

    snap = next(e for e in view["edges"] if e["edge_kind"] == "snap")
    assert snap["predicate"] == "same_as"
    assert "evidence" not in snap                 # identity asserts no document
    assert snap["corroboration_count"] == 0

    derived = next(e for e in view["edges"] if e["edge_kind"] == "derived")
    assert derived["predicate"] == "industry_peer"
    assert "evidence" not in derived
    assert derived["corroboration_count"] == 0

    # the genuinely extracted edge DOES carry the array (the contrast that proves honesty)
    extracted = next(e for e in view["edges"] if e["edge_kind"] == "extracted")
    assert "evidence" in extracted
    assert extracted["corroboration_count"] >= 1


# ── m2: node source_graph_ids aggregation is unchanged by the edge-side change ────────
def test_node_source_graph_ids_unchanged():
    rows = [_rel(f"{g}::r0", g, NV, "offers", H100) for g in ("g1", "g2")]
    view = resolve_view(_index(rows), ["g1", "g2"])
    h100 = next(n for n in view["nodes"] if n["id"] == H100)
    assert h100["source_graph_ids"] == ["g1", "g2"]   # still aggregates per node
    assert h100["shared"] is True
