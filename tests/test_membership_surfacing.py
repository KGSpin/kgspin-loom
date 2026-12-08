"""Membership surfacing through ``build_world_graph``.

``include_membership`` is a CALLER-facing
parameter threaded end-to-end through the build/read path —

* ``build_world_graph(include_membership=True)``: the bulk store read requests the
  per-node ``Entity.source_doc_ids`` SET, a relationship-LESS (orphan/contributed)
  entity is attributed to its document(s) and survives into the graph, and EVERY
  rendered node carries the membership contract: ``source_doc_ids`` (the entity's
  own membership SET) + ``membership_only`` (the generic member/orphan typing —
  ``True`` iff the node participates in NO relationship row of the lake).
* Default (flag off): the light ``GraphQuery()`` read, endpoint-only attribution,
  and a serialized view/snapshot with NONE of the membership fields — byte-identical
  whether or not the index happens to hold membership data (the golden/parity guard).
* Snapshot completeness: with the flag on the PERSISTED snapshot includes
  the membership-only entities — proven by the persist → read round-trip below.
"""

from __future__ import annotations

import json

from gog_fakes import InMemoryManifestStore, build_store

from kgspin_interface.graph_store import GraphQuery

from kgspin_loom.api.sse.expansion import ResumableExpansionStream
from kgspin_loom.engine import service
from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.cache import (
    materialize_snapshot,
    open_pinned_view,
    resolve_live_view,
)
from kgspin_loom.engine.config import GoGConfig
from kgspin_loom.engine.expansion import ExpansionEngine
from kgspin_loom.models.manifest import Provenance, WorldGraphManifest

# d1 carries a rel pair (Acme→Widget) plus a CONTRIBUTED relationship-less entity
# (Intel-vanishes class): listed in the document, never a rel endpoint anywhere.
_LAKE = {
    "d1": {
        "entities": [
            {"type": "COMPANY", "surface": "Acme"},
            {"type": "CHIP", "surface": "Widget"},
            {"type": "COMPANY", "surface": "Orphan Co"},  # membership-only
        ],
        "rels": [("Acme", "makes", "Widget", "Acme makes the Widget.")],
    },
}

# Two-document variant: the orphan is listed in BOTH docs (a membership bridge).
_LAKE_2DOC = {
    "d1": {
        "entities": [
            {"type": "COMPANY", "surface": "Acme"},
            {"type": "CHIP", "surface": "Widget"},
            {"type": "COMPANY", "surface": "Orphan Co"},
        ],
        "rels": [("Acme", "makes", "Widget", "Acme makes the Widget.")],
    },
    "d2": {
        "entities": [{"type": "COMPANY", "surface": "Orphan Co"}],
        "rels": [],
    },
}

_ORPHAN = "COMPANY|orphan co"

_MEMBERSHIP_NODE_FIELDS = {"source_doc_ids", "membership_only"}


def _node(view: dict, node_id: str) -> dict | None:
    return next((n for n in view["nodes"] if n["id"] == node_id), None)


# ── flag ON: orphan survives with its docs, typed member/orphan ─────────────────
def test_flag_on_orphan_survives_with_source_doc_ids_and_typing():
    store = build_store(_LAKE)
    result = service.build_world_graph(
        store, seed="Acme", lens="", n=2, k=5, include_membership=True
    )
    view = result["view"]

    orphan = _node(view, _ORPHAN)
    assert orphan is not None, "membership-only entity must survive into the graph"
    assert orphan["source_doc_ids"] == ["d1"]
    assert orphan["membership_only"] is True  # no rel edge anywhere → orphan

    acme = _node(view, "COMPANY|acme")
    assert acme["membership_only"] is False   # rel-linked → member, not orphan
    assert acme["source_doc_ids"] == ["d1"]
    # every rendered node carries the contract fields under the flag.
    assert all(_MEMBERSHIP_NODE_FIELDS <= set(n) for n in view["nodes"])
    assert view["stats"]["membership_only_count"] == 1


def test_flag_on_membership_set_is_store_global_and_bridges():
    """The orphan listed in d1 AND d2 carries BOTH docs, and its membership posting
    bridges d2 into the expansion (membership is real linkage under the flag)."""
    store = build_store(_LAKE_2DOC)
    result = service.build_world_graph(
        store, seed="Acme", lens="", n=2, k=5, include_membership=True
    )
    assert "d2" in result["source_graph_ids"]  # membership bridge stitched d2
    orphan = _node(result["view"], _ORPHAN)
    assert orphan["source_doc_ids"] == ["d1", "d2"]
    assert orphan["membership_only"] is True


# ── default OFF: byte-identical, orphan-less, field-less ────────────────────────
def test_default_build_drops_orphan_and_emits_no_membership_fields():
    store = build_store(_LAKE)
    result = service.build_world_graph(store, seed="Acme", lens="", n=2, k=5)
    view = result["view"]

    assert _node(view, _ORPHAN) is None  # endpoint-only attribution: orphan dropped
    assert all(not (_MEMBERSHIP_NODE_FIELDS & set(n)) for n in view["nodes"])
    assert "membership_only_count" not in view["stats"]


def test_flag_off_resolve_is_byte_identical_even_on_a_membership_index():
    """Holding membership data on the index changes NOTHING without the flag: the
    flag-off serialization of a membership-carrying index equals the same index with
    its membership record erased (the emission is gated at resolve, not by data)."""
    store = build_store(_LAKE)
    idx = AssemblyIndex.from_store(store)  # heavy read → membership_docs populated
    assert idx.membership_docs.get(_ORPHAN) == ("d1",)
    sgids = ["d1"]

    with_data = resolve_view(idx, sgids)
    idx.membership_docs.clear()
    without_data = resolve_view(idx, sgids)
    assert json.dumps(with_data, sort_keys=True) == json.dumps(without_data, sort_keys=True)


def test_default_build_reads_light_and_matches_light_index_resolution():
    """The default build issues the LIGHT read: its attribution equals a bare
    ``GraphQuery()`` index (endpoint-only), not the membership read."""
    store = build_store(_LAKE)
    light = AssemblyIndex.from_graph_view(store.query(GraphQuery()))
    assert _ORPHAN not in light.source_graphs["d1"].canonical_keys
    result = service.build_world_graph(store, seed="Acme", lens="", n=2, k=5)
    assert {n["id"] for n in result["view"]["nodes"]} == set(
        light.source_graphs["d1"].canonical_keys
    )


# ── snapshot completeness: persist → read round-trip ────────────────────────────
def test_roundtrip_contributed_orphan_survives_persist_and_read():
    """Contribute a relationship-less entity with source_doc_ids → build with the
    flag → persist → read the snapshot back → it survives WITH its documents."""
    store = build_store(_LAKE)
    ms = InMemoryManifestStore()
    result = service.build_world_graph(
        store, seed="Acme", lens="", n=2, k=5,
        manifest_store=ms, include_membership=True,
    )
    manifest = result["manifest"]

    # the PERSISTED snapshot row itself (not the returned view) carries the orphan…
    row = ms.load_snapshot(manifest.wg_id, manifest.provenance.generated_against_version)
    assert row is not None
    persisted = _node(row["view"], _ORPHAN)
    assert persisted is not None
    assert persisted["source_doc_ids"] == ["d1"]
    assert persisted["membership_only"] is True

    # …and the saved-graph OPEN path returns it from the cache verbatim.
    idx = AssemblyIndex.from_store(store)
    opened = open_pinned_view(idx, ms, manifest, include_membership=True)
    assert opened["source"] == "cache"
    assert opened["view"] == result["view"]


def test_default_persisted_snapshot_stays_orphanless_and_fieldless():
    store = build_store(_LAKE)
    ms = InMemoryManifestStore()
    result = service.build_world_graph(
        store, seed="Acme", lens="", n=2, k=5, manifest_store=ms
    )
    manifest = result["manifest"]
    row = ms.load_snapshot(manifest.wg_id, manifest.provenance.generated_against_version)
    assert _node(row["view"], _ORPHAN) is None
    assert all(not (_MEMBERSHIP_NODE_FIELDS & set(n)) for n in row["view"]["nodes"])


# ── read-path symmetry: open backfill / live resolve / SSE persist ──────────────
def _manifest_for(sgids: list[str]) -> WorldGraphManifest:
    return WorldGraphManifest(
        wg_id="wg:membership", seed="COMPANY|acme", lens="", n=0, k=50,
        source_graph_ids=list(sgids),
        provenance=Provenance(generated_against_version="v1"),
    )


def test_open_backfill_and_live_resolve_honor_the_flag():
    store = build_store(_LAKE)
    idx = AssemblyIndex.from_store(store)
    ms = InMemoryManifestStore()
    m = _manifest_for(["d1"])
    ms.save(m)

    opened = open_pinned_view(idx, ms, m, include_membership=True)  # miss → backfill
    assert opened["source"] == "resolved"
    assert _node(opened["view"], _ORPHAN)["source_doc_ids"] == ["d1"]

    live = resolve_live_view(idx, m, include_membership=True)
    assert _node(live, _ORPHAN)["membership_only"] is True


def test_sse_on_complete_persists_membership_surfaced_snapshot():
    """The streaming build path persists the SAME membership-surfaced snapshot the
    batch build would (mirrors the merge_policy threading)."""
    store = build_store(_LAKE)
    idx = AssemblyIndex.from_store(store)
    ms = InMemoryManifestStore()
    m = _manifest_for(["d1"])
    ms.save(m)
    eng = ExpansionEngine(idx, config=GoGConfig(default_n=0, default_k=50, max_n=3))

    stream = ResumableExpansionStream(eng, ms, index=idx, include_membership=True)
    list(stream.stream(m.wg_id))  # drive to completion → materialize on complete

    opened = open_pinned_view(idx, ms, m, include_membership=True)
    assert opened["source"] == "cache"
    assert opened["view"] == materialize_snapshot(idx, ms, m, include_membership=True)
    assert _node(opened["view"], _ORPHAN)["source_doc_ids"] == ["d1"]
