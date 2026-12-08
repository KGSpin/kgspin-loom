"""The JOIN engine: snap-edge + cross-company stitch.

Covers:

  * the snap EDGES the master into the focus component: a snapped master
    is no longer a floating island, it carries a ``same_as`` IDENTITY edge to the
    extracted surface it matched. The edge is guarded by the
    both-endpoints-are-rendered-nodes check (a snap to a master NOT in the view drops
    cleanly — no dangling edge), and it never inflates dedup_count / stitched_count.
  * a multi-company graph resolves to ONE connected component:
      - via the shared-canonical stitch (companies that share an entity MERGE), and
      - via the explicit, labeled ``industry_peer`` edge a calling application emits when the
        companies GENUINELY share no entity (the stitch is not buggy, the
        peer edge is REQUIRED). loom has NO connected-component function:
        component-ness is emergent, so the test computes it (BFS over the edges).
  * Honesty — the laundering guard: post-snap the extracted
    node is CORROBORATED, the master AUTHORITATIVE, and NO extracted node anywhere
    becomes AUTHORITATIVE (``same_as`` is identity, not a claim). loom never fabricates
    a business relationship to connect the graph.
  * Edge invariant — an edge's ``corroboration_status == min(endpoints)``:
    an ``industry_peer`` edge between two UNCORROBORATED stubs leaves both + the edge
    UNCORROBORATED. Shared-canonical stitch MERGES by id (no phantom duplicate node).
"""

from __future__ import annotations

from kgspin_interface.graph_store import (
    Alias,
    CorroborationStatus,
    EvidenceProvenance,
    Entity,
    RelationshipDetail,
    SourceSpan,
)

from kgspin_loom.engine import service
from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.readtime import ReadTimeSnapper

from gog_fakes import InMemoryGraphStore


# ── builders: an extraction lake + a master registry with rendered masters ────
def _master(eid, name, *, ticker=None, mtype="company_master", cs=None) -> Entity:
    entries = [Alias(surface=ticker, kind="ticker")] if ticker else []
    return Entity(
        entity_id=eid, entity_type="COMPANY", name=name,
        master_type=mtype, extraction_method="edgar",
        corroboration_status=cs, alias_entries=tuple(entries),
    )


def _extracted(etype, surface) -> Entity:
    eid = f"{etype.upper()}|{surface.strip().lower()}"
    return Entity(entity_id=eid, entity_type=etype.upper(), name=surface)


def _rel(rid, subj_id, pred, obj_id, doc_id) -> RelationshipDetail:
    """A relationship by ENDPOINT id. ``doc_id=None`` ⇒ an unkeyed (derived) edge —
    the labeled ``industry_peer`` a calling application emits, which carries no source document."""
    sent = f"{subj_id} {pred} {obj_id}."
    prov = (
        EvidenceProvenance(
            source_span=SourceSpan(char_start=0, char_end=len(sent)),
            source_sentence=sent, source_doc_id=doc_id,
        )
        if doc_id is not None
        else None
    )
    return RelationshipDetail(
        rel_id=rid, subject_id=subj_id, predicate=pred, object_id=obj_id, provenance=prov
    )


def _snap_index(store: InMemoryGraphStore) -> AssemblyIndex:
    """Assemble + read-time snap (the build path), so ``snapped_bridge_keys`` is
    populated by REAL snapping (the snap canonical_id IS the master id)."""
    view = store.query(_query())
    index = AssemblyIndex.from_graph_view(view)
    snapper = ReadTimeSnapper.from_view(view, config=SnapConfig())
    service.snap_world(index, snapper)
    return index


def _query():
    from kgspin_interface.graph_store import GraphQuery

    return GraphQuery()


def _components(view: dict) -> list[set[str]]:
    """Connected components of the resolved view (undirected, over the edges). loom
    has NO component function (component-ness is emergent) — the test owns it."""
    adj: dict[str, set[str]] = {n["id"]: set() for n in view["nodes"]}
    for e in view["edges"]:
        if e["from"] in adj and e["to"] in adj:
            adj[e["from"]].add(e["to"])
            adj[e["to"]].add(e["from"])
    seen: set[str] = set()
    comps: list[set[str]] = []
    for start in adj:
        if start in seen:
            continue
        stack, comp = [start], set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp.add(cur)
            stack.extend(adj[cur] - seen)
        comps.append(comp)
    return comps


# A focus extraction (Genmab) + the rendered master registry it snaps to. The master
# is a node because the registry doc gives it a keyed edge (registered_as its ticker)
# — but it shares NO entity with the focus extraction, so WITHOUT the snap-edge it is a
# separate component (the island the brief describes).
def _genmab_store(master_cs=CorroborationStatus.AUTHORITATIVE) -> InMemoryGraphStore:
    ents = [
        _extracted("COMPANY", "Genmab"),
        _extracted("DRUG", "Antibody"),
        _master("company_master:GMAB", "Genmab", ticker="GMAB", cs=master_cs),
        # a registration node so the master is a rendered ENDPOINT; its surface matches
        # no master alias, so it does not itself snap (keeps the fixture's one snap).
        Entity(entity_id="filing:GMAB", entity_type="FILING", name="GMAB-10K-2024"),
    ]
    rels = [
        _rel("edgar:GMAB::0", "COMPANY|genmab", "develops", "DRUG|antibody", "edgar:GMAB"),
        _rel("master:GMAB::0", "company_master:GMAB", "files", "filing:GMAB", "master:GMAB"),
    ]
    return InMemoryGraphStore(ents, rels)


# ── the snap EDGES the master into the focus component ────────────────────────
def test_snap_emits_same_as_edge_joining_master_to_extraction():
    store = _genmab_store()
    index = _snap_index(store)
    # the snap recorded the master id (the snap canonical_id IS the master
    # entity_id, the id the master renders under).
    snap = index.snapped_bridge_keys["COMPANY|genmab"]
    assert snap["canonical_id"] == "company_master:GMAB"
    assert store.get_entity(snap["canonical_id"]).entity_id == snap["canonical_id"]

    view = resolve_view(index, ["edgar:GMAB", "master:GMAB"])
    same_as = [e for e in view["edges"] if e["predicate"] == "same_as"]
    assert len(same_as) == 1
    edge = same_as[0]
    assert edge["from"] == "COMPANY|genmab"
    assert edge["to"] == "company_master:GMAB"      # the master's rendered node id
    # identity, not a claim: typed same_as, marked as a snap edge, no source document.
    assert edge["edge_kind"] == "snap"
    assert edge["extraction_class"] == "identity"
    assert edge["source_graph_id"] is None


def test_snapped_master_is_not_an_edge_less_island():
    # the acceptance bullseye: 0 edge-less authoritative islands — the master has ≥1
    # incident edge once it is joined.
    store = _genmab_store()
    view = resolve_view(_snap_index(store), ["edgar:GMAB", "master:GMAB"])
    master_id = "company_master:GMAB"
    assert master_id in {n["id"] for n in view["nodes"]}
    incident = [e for e in view["edges"] if master_id in (e["from"], e["to"])]
    assert len(incident) >= 1
    # and the whole graph is ONE component (focus + drug + master joined by the snap).
    assert len(_components(view)) == 1


def test_same_as_edge_never_inflates_dedup_or_stitched():
    # the master shares NO entity with the focus, so it is NOT a cross-corpus share:
    # the identity edge must leave dedup_count / stitched_count untouched.
    store = _genmab_store()
    index = _snap_index(store)
    with_snap = resolve_view(index, ["edgar:GMAB", "master:GMAB"])
    # the only shared node is none here (Antibody is single-doc) → 0 stitched.
    assert with_snap["stats"]["dedup_count"] == 0
    assert with_snap["stats"]["stitched_count"] == 0
    # the same_as edge is present though, proving the counts ignore identity edges.
    assert any(e["predicate"] == "same_as" for e in with_snap["edges"])


def test_snap_to_unrendered_master_drops_cleanly_no_dangling_edge():
    # the guard: when the master registry is NOT selected, the master is not
    # a rendered node — the synthetic edge must be DROPPED, never dangled.
    store = _genmab_store()
    index = _snap_index(store)
    view = resolve_view(index, ["edgar:GMAB"])           # master:GMAB NOT selected
    node_ids = {n["id"] for n in view["nodes"]}
    assert "company_master:GMAB" not in node_ids
    assert all(e["predicate"] != "same_as" for e in view["edges"])
    # every rendered edge has both endpoints among the rendered nodes (no dangle).
    for e in view["edges"]:
        assert e["from"] in node_ids and e["to"] in node_ids


# ── ONE connected component via the shared-canonical stitch ───────────────────
def test_shared_entity_stitch_merges_into_one_component_no_phantom_node():
    # Genmab + AstraZeneca both assert the SAME entity (Antibody) → their extraction
    # components MERGE on the shared canonical id, AND each snaps to its master. The
    # whole graph is ONE connected component; the shared entity is ONE node (no phantom
    # duplicate).
    ents = [
        _extracted("COMPANY", "Genmab"),
        _extracted("COMPANY", "AstraZeneca"),
        _extracted("DRUG", "Antibody"),
        _master("company_master:GMAB", "Genmab", ticker="GMAB"),
        _master("company_master:AZN", "AstraZeneca", ticker="AZN"),
        Entity(entity_id="filing:GMAB", entity_type="FILING", name="GMAB-10K-2024"),
        Entity(entity_id="filing:AZN", entity_type="FILING", name="AZN-10K-2024"),
    ]
    rels = [
        _rel("edgar:GMAB::0", "COMPANY|genmab", "develops", "DRUG|antibody", "edgar:GMAB"),
        _rel("ctgov:NCT01::0", "COMPANY|astrazeneca", "trials", "DRUG|antibody", "ctgov:NCT01"),
        _rel("master:GMAB::0", "company_master:GMAB", "files", "filing:GMAB", "master:GMAB"),
        _rel("master:AZN::0", "company_master:AZN", "files", "filing:AZN", "master:AZN"),
    ]
    store = InMemoryGraphStore(ents, rels)
    index = _snap_index(store)
    sgids = ["edgar:GMAB", "ctgov:NCT01", "master:GMAB", "master:AZN"]
    view = resolve_view(index, sgids)

    # the shared entity rendered exactly ONCE (merge by id, no phantom).
    antibody = [n for n in view["nodes"] if n["id"] == "DRUG|antibody"]
    assert len(antibody) == 1
    assert antibody[0]["shared"] is True
    assert set(antibody[0]["source_graph_ids"]) == {"edgar:GMAB", "ctgov:NCT01"}
    assert view["stats"]["stitched_count"] >= 1

    # ONE connected component: focus + peer + both masters joined.
    comps = _components(view)
    assert len(comps) == 1
    joined = comps[0]
    for required in (
        "COMPANY|genmab", "COMPANY|astrazeneca", "DRUG|antibody",
        "company_master:GMAB", "company_master:AZN",
    ):
        assert required in joined


# ── the industry_peer edge is REQUIRED when no entity is shared ───────────────
def _nvda_amd_store(with_peer: bool) -> InMemoryGraphStore:
    # NVDA and AMD GENUINELY share no canonical entity (different chips) — the stitch
    # is not buggy, so only the explicit industry_peer edge can join them.
    ents = [
        _extracted("COMPANY", "NVIDIA"),
        _extracted("CHIP", "H100"),
        _extracted("COMPANY", "AMD"),
        _extracted("CHIP", "MI300"),
        _master("cik:0001045810", "NVIDIA", ticker="NVDA"),
        _master("cik:0000002488", "AMD", ticker="AMD"),
        Entity(entity_id="filing:NVDA", entity_type="FILING", name="NVDA-10K-2024"),
        Entity(entity_id="filing:AMD", entity_type="FILING", name="AMD-10K-2024"),
    ]
    rels = [
        _rel("edgar:NVDA::0", "COMPANY|nvidia", "makes", "CHIP|h100", "edgar:NVDA"),
        _rel("edgar:AMD::0", "COMPANY|amd", "makes", "CHIP|mi300", "edgar:AMD"),
        _rel("master:NVDA::0", "cik:0001045810", "files", "filing:NVDA", "master:NVDA"),
        _rel("master:AMD::0", "cik:0000002488", "files", "filing:AMD", "master:AMD"),
    ]
    if with_peer:
        # the labeled, derived peer edge a calling application emits: SIC=X industry peers. No
        # source document (source_doc_id=None) → unkeyed/derived. NOT a fabricated
        # business claim — it says exactly what it is.
        rels.append(_rel("peer::0", "COMPANY|nvidia", "industry_peer", "COMPANY|amd", None))
    return InMemoryGraphStore(ents, rels)


def test_without_peer_edge_companies_are_separate_components():
    # proves the industry_peer edge is load-bearing: WITHOUT it the genuinely-disjoint
    # companies sit in TWO components (the stitch cannot merge what shares no entity).
    store = _nvda_amd_store(with_peer=False)
    view = resolve_view(
        _snap_index(store),
        ["edgar:NVDA", "edgar:AMD", "master:NVDA", "master:AMD"],
    )
    assert len(_components(view)) == 2


def test_industry_peer_edge_joins_disjoint_companies_into_one_component():
    store = _nvda_amd_store(with_peer=True)
    index = _snap_index(store)
    view = resolve_view(
        index, ["edgar:NVDA", "edgar:AMD", "master:NVDA", "master:AMD"]
    )
    # the carried peer edge is a labeled, DERIVED edge (not extracted, not a claim).
    peer = [e for e in view["edges"] if e["predicate"] == "industry_peer"]
    assert len(peer) == 1
    assert peer[0]["edge_kind"] == "derived"
    assert peer[0]["source_graph_id"] is None

    # The peer edge did NOT post to by_canonical_key (no expansion bridge,
    # no corroboration inflation) — it lives in unkeyed_relationships only.
    assert "industry_peer" not in index.by_canonical_key

    # ONE connected component: focus + peer + both masters.
    comps = _components(view)
    assert len(comps) == 1
    for required in (
        "COMPANY|nvidia", "COMPANY|amd",
        "cik:0001045810", "cik:0000002488",
    ):
        assert required in comps[0]


# ── Honesty: the laundering guard ─────────────────────────────────────────────
def test_b3b_laundering_guard_no_extracted_node_becomes_authoritative():
    # post-snap: the extracted node is CORROBORATED, the master AUTHORITATIVE, and NO
    # extracted node anywhere becomes AUTHORITATIVE (AUTHORITATIVE is birth-only).
    store = _genmab_store(master_cs=CorroborationStatus.AUTHORITATIVE)
    view = resolve_view(_snap_index(store), ["edgar:GMAB", "master:GMAB"])
    nodes = {n["id"]: n for n in view["nodes"]}
    assert nodes["COMPANY|genmab"]["corroboration_status"] == "corroborated"
    assert nodes["company_master:GMAB"]["corroboration_status"] == "authoritative"
    # the only AUTHORITATIVE node is the born-authoritative MASTER, never an extraction.
    authoritative = [
        nid for nid, n in nodes.items()
        if n["corroboration_status"] == "authoritative"
    ]
    assert authoritative == ["company_master:GMAB"]
    # the same_as identity edge does NOT carry the master's AUTHORITATIVE tier up — it
    # is min(endpoints) = CORROBORATED (identity, not a claim).
    same_as = next(e for e in view["edges"] if e["predicate"] == "same_as")
    assert same_as["corroboration_status"] == "corroborated"


def test_loom_never_fabricates_a_business_relationship():
    # the honesty moat: every rendered edge is either a REAL extracted relationship, the
    # carried labeled DERIVED peer edge, or the same_as IDENTITY edge — loom synthesizes
    # NO business-claim predicate (no invented partners_with / supplies).
    store = _nvda_amd_store(with_peer=True)
    index = _snap_index(store)
    view = resolve_view(index, ["edgar:NVDA", "edgar:AMD", "master:NVDA", "master:AMD"])
    real_predicates = {r["predicate"] for r in index.relationships.values()}
    real_predicates |= {r["predicate"] for r in index.unkeyed_relationships.values()}
    for e in view["edges"]:
        if e["edge_kind"] == "snap":
            assert e["predicate"] == "same_as"          # identity only
            assert e["extraction_class"] == "identity"
        else:
            # extracted / derived edges are carried VERBATIM from real relationships.
            assert e["predicate"] in real_predicates


# ── edge corroboration_status == min(endpoints) ───────────────────────────────
def test_sic_peer_edge_between_uncorroborated_stubs_is_uncorroborated():
    # two stub companies (single source each, no master, no born tier) → both
    # UNCORROBORATED. The industry_peer edge between them is the AND-rule min →
    # UNCORROBORATED. Neither endpoint is promoted by the edge.
    ents = [
        _extracted("COMPANY", "Stubco"),
        _extracted("PRODUCT", "Widget"),
        _extracted("COMPANY", "Otherco"),
        _extracted("PRODUCT", "Gadget"),
    ]
    rels = [
        _rel("doc:A::0", "COMPANY|stubco", "offers", "PRODUCT|widget", "doc:A"),
        _rel("doc:B::0", "COMPANY|otherco", "offers", "PRODUCT|gadget", "doc:B"),
        _rel("peer::0", "COMPANY|stubco", "industry_peer", "COMPANY|otherco", None),
    ]
    store = InMemoryGraphStore(ents, rels)
    index = AssemblyIndex.from_graph_view(store.query(_query()))   # NO snapping
    view = resolve_view(index, ["doc:A", "doc:B"])
    nodes = {n["id"]: n for n in view["nodes"]}
    assert nodes["COMPANY|stubco"]["corroboration_status"] == "uncorroborated"
    assert nodes["COMPANY|otherco"]["corroboration_status"] == "uncorroborated"
    peer = next(e for e in view["edges"] if e["predicate"] == "industry_peer")
    assert peer["corroboration_status"] == "uncorroborated"
    # every edge obeys the AND-rule: min of its two endpoint tiers.
    rank = {"uncorroborated": 0, "corroborated": 1, "authoritative": 2}
    for e in view["edges"]:
        if e["edge_kind"] == "snap":
            continue
        lo = min(rank[nodes[e["from"]]["corroboration_status"]],
                 rank[nodes[e["to"]]["corroboration_status"]])
        assert rank[e["corroboration_status"]] <= lo or e["extraction_class"] in (
            "deterministic", "curated"
        )
