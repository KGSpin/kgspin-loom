"""Source-graph SWAP op — pipeline-re-extraction supersede.

The public ``swap_source_graph`` op drops a bridge's OLD source-graph atom from a
world-graph manifest and adds the NEW one, so a re-extraction under a new provenance
triple composes ONLY the new extraction — no duplicated nodes/edges, no orphan. The
OLD source-graph stays in the lake (immutable provenance), it is only de-referenced
from THIS manifest.

These tests assert against ACTUAL manifest-store state (a real
:class:`ManifestStore` round-tripping rows through an in-memory lake) and the ACTUAL
:func:`resolve_view` node/edge identity — never a recorded mock call. They cover the
two required properties: atomic read-modify-write (no torn manifest on a mid-swap write
failure) and fail-fast (a missing ``old`` raises, never a silent no-op).
"""

from __future__ import annotations

import pytest

from gog_fakes import build_index

from kgspin_loom.api.source_graph_swap import (
    SourceGraphSwap,
    SourceGraphSwapError,
    SwapResult,
)
from kgspin_loom.engine.assembly import resolve_view
from kgspin_loom.engine.manifest_store import ManifestStore
from kgspin_loom.models.manifest import WorldGraphManifest


# --------------------------------------------------------------------------- #
# a real lake the real ManifestStore round-trips manifest rows through
# --------------------------------------------------------------------------- #
class _DictLake:
    """Stores the row the store UPSERTs and returns it verbatim on ``get``.

    A load→mutate→save cycle therefore reflects ACTUAL persisted state — the swap
    assertions read back the stored row, not a recorded call. ``fail_writes`` makes
    the next manifest write raise, to prove atomicity (no torn intermediate).
    """

    def __init__(self, *, fail_writes: bool = False) -> None:
        self.world_graph: dict[str, dict] = {}
        self.fail_writes = fail_writes
        self.write_count = 0

    def query(self, surql, binds=None):
        binds = binds or {}
        if "type::record('world_graph'" in surql and "MERGE $r" in surql:
            if self.fail_writes:
                raise RuntimeError("simulated mid-swap write failure")
            self.write_count += 1
            self.world_graph[binds["id"]] = dict(binds["r"])
        return []

    def get(self, table, key, **_kw):  # _kw absorbs the store's id_field= kwarg
        if table == "world_graph":
            row = self.world_graph.get(key)
            return dict(row) if row else None
        return None


def _seed_manifest(lake, wg_id="wg1", source_graph_ids=("sgA", "sgOLD", "sgB")):
    store = ManifestStore(lake)
    store.save(
        WorldGraphManifest(
            wg_id=wg_id, seed="seed", lens="generic",
            source_graph_ids=list(source_graph_ids),
        )
    )
    return store


# --------------------------------------------------------------------------- #
# happy path: manifest references new not old (actual persisted state)
# --------------------------------------------------------------------------- #
def test_swap_replaces_old_with_new_in_persisted_manifest():
    lake = _DictLake()
    store = _seed_manifest(lake)

    res = SourceGraphSwap(lake).swap("wg1", "BRIDGE|acme", "sgOLD", "sgNEW")

    assert isinstance(res, SwapResult)
    # order-stable: new takes old's slot.
    assert res.source_graph_ids == ("sgA", "sgNEW", "sgB")
    # ACTUAL store state (re-loaded from the lake), not the returned receipt:
    reloaded = store.load("wg1")
    assert "sgNEW" in reloaded.source_graph_ids
    assert "sgOLD" not in reloaded.source_graph_ids
    assert reloaded.source_graph_ids == ["sgA", "sgNEW", "sgB"]


def test_swap_dedups_when_new_already_referenced():
    # If the manifest already references the new atom, the swap must not double it.
    lake = _DictLake()
    store = _seed_manifest(lake, source_graph_ids=("sgA", "sgOLD", "sgNEW"))

    res = SourceGraphSwap(lake).swap("wg1", "BRIDGE|acme", "sgOLD", "sgNEW")

    assert res.source_graph_ids == ("sgA", "sgNEW")  # old replaced, pre-existing new kept once
    assert store.load("wg1").source_graph_ids == ["sgA", "sgNEW"]


# --------------------------------------------------------------------------- #
# resolve_view composes ONLY the new extraction (real node/edge identity)
# --------------------------------------------------------------------------- #
# Two extractions of the same bridge document under different pipelines: sgOLD
# carries a DOC|oldonly node + edge, sgNEW carries DOC|newonly; both bridge ORG|acme.
_LAKE_SPEC = {
    "sgA": {"lens": "generic", "entities": [{"type": "ORG", "surface": "Acme"}], "rels": []},
    "sgOLD": {
        "lens": "generic",
        "entities": [{"type": "DOC", "surface": "OldOnly"}, {"type": "ORG", "surface": "Acme"}],
        "rels": [("OldOnly", "mentions", "Acme")],
    },
    "sgNEW": {
        "lens": "generic",
        "entities": [{"type": "DOC", "surface": "NewOnly"}, {"type": "ORG", "surface": "Acme"}],
        "rels": [("NewOnly", "mentions", "Acme")],
    },
    "sgB": {"lens": "generic", "entities": [{"type": "ORG", "surface": "Acme"}], "rels": []},
}


def test_resolve_view_reflects_only_new_after_swap_old_stays_in_lake():
    idx = build_index(_LAKE_SPEC)
    lake = _DictLake()
    store = _seed_manifest(lake)  # references sgA, sgOLD, sgB

    # before the swap the view composes the OLD extraction
    before = resolve_view(idx, store.load("wg1").source_graph_ids)
    ids_before = {n["id"] for n in before["nodes"]}
    assert "DOC|oldonly" in ids_before
    assert "DOC|newonly" not in ids_before

    SourceGraphSwap(lake).swap("wg1", "ORG|acme", "sgOLD", "sgNEW")

    # after: resolve over the ACTUAL persisted manifest → only the NEW extraction
    after = resolve_view(idx, store.load("wg1").source_graph_ids)
    ids_after = {n["id"] for n in after["nodes"]}
    assert "DOC|newonly" in ids_after          # new extraction composed
    assert "DOC|oldonly" not in ids_after       # old extraction no longer in the view (no dup)
    assert "ORG|acme" in ids_after              # the shared bridge survives (once)

    edges_after = {(e["from"], e["predicate"], e["to"]) for e in after["edges"]}
    assert ("DOC|newonly", "mentions", "ORG|acme") in edges_after
    assert ("DOC|oldonly", "mentions", "ORG|acme") not in edges_after

    # the OLD source-graph is NOT deleted — it remains in the lake (immutable
    # provenance); the swap only de-referenced it from the manifest.
    assert "sgOLD" in idx.source_graphs


# --------------------------------------------------------------------------- #
# fail-fast: missing old / unknown world-graph raise, never silently no-op
# --------------------------------------------------------------------------- #
def test_swap_unknown_world_graph_raises():
    lake = _DictLake()
    with pytest.raises(SourceGraphSwapError):
        SourceGraphSwap(lake).swap("does-not-exist", "BRIDGE|x", "sgOLD", "sgNEW")


def test_swap_missing_old_raises_and_leaves_state_unchanged():
    lake = _DictLake()
    store = _seed_manifest(lake, source_graph_ids=("sgA",))
    with pytest.raises(SourceGraphSwapError):
        SourceGraphSwap(lake).swap("wg1", "BRIDGE|x", "sgMISSING", "sgNEW")
    # not a partial write — the manifest is exactly as it was.
    assert store.load("wg1").source_graph_ids == ["sgA"]


# --------------------------------------------------------------------------- #
# atomicity: a mid-swap write failure must NOT leave a torn manifest
# --------------------------------------------------------------------------- #
def test_swap_is_atomic_no_torn_manifest_on_write_failure():
    lake = _DictLake()
    store = _seed_manifest(lake, source_graph_ids=("sgA", "sgOLD"))
    writes_before = lake.write_count

    lake.fail_writes = True
    with pytest.raises(RuntimeError):
        SourceGraphSwap(lake).swap("wg1", "BRIDGE|x", "sgOLD", "sgNEW")
    lake.fail_writes = False

    reloaded = store.load("wg1")
    # NOT torn: old still present AND new absent — the write was all-or-nothing.
    assert "sgOLD" in reloaded.source_graph_ids
    assert "sgNEW" not in reloaded.source_graph_ids
    assert reloaded.source_graph_ids == ["sgA", "sgOLD"]
    assert lake.write_count == writes_before  # the failed swap committed nothing


# --------------------------------------------------------------------------- #
# live SurrealDB round-trip — real manifest-store persistence
# --------------------------------------------------------------------------- #
@pytest.mark.live_db
def test_swap_persists_through_real_surreal_manifest_store(loom_db):
    store = ManifestStore(loom_db)
    store.save(
        WorldGraphManifest(
            wg_id="wgswap", seed="seed", lens="financial",
            source_graph_ids=["sgA", "sgOLD", "sgB"],
        )
    )

    SourceGraphSwap(loom_db).swap("wgswap", "BRIDGE|x", "sgOLD", "sgNEW")

    reloaded = store.load("wgswap")
    assert reloaded.source_graph_ids == ["sgA", "sgNEW", "sgB"]
    assert "sgOLD" not in reloaded.source_graph_ids

    # fail-fast holds against the real store too.
    with pytest.raises(SourceGraphSwapError):
        SourceGraphSwap(loom_db).swap("wgswap", "BRIDGE|x", "sgOLD", "sgNEW")
