"""Live-mode needs_fetch hook, graph-cache query, and aggressive SSE teardown.

Covers:

* Provenance-keyed graph-cache existence query (hit/miss).
* ``expand_level`` emits ``needs_fetch`` instead of silently skipping an
  un-materialized neighbour, and PAUSES (deferring the gap bridge).
* Pause/resume: after an out-of-band ingest materializes the gap, resume
  stitches it. The infinite-loop guard is enforced by asserting
  the EXACT frontier cursor state immediately after needs_fetch AND on resume —
  proving resume neither duplicates nor loops.
* Aggressive teardown: graceful ``GeneratorExit``, framework
  ``asyncio.CancelledError``, and an uncooperative (socket-timeout) disconnect all
  reap the per-stream resource exactly once.
"""

from __future__ import annotations

import asyncio
import json

from gog_fakes import InMemoryManifestStore, build_index
from test_gog_assembly import LAKE

from kgspin_interface.grow_live import GraphCacheKey

from kgspin_loom.api.graph_cache import GraphCacheQuery
from kgspin_loom.api.sse.expansion import ResumableExpansionStream
from kgspin_loom.engine.config import GoGConfig
from kgspin_loom.engine.expansion import ExpansionEngine
from kgspin_loom.engine.lenses import BridgeRule

# The artifact identity the catalog expects for the un-fetched atom.
PENDING_PROV = {
    "code_sha": "abc1234",
    "bundle_version": "bundle-v9",
    "pipeline_version": "pipe-v3",
}


# --------------------------------------------------------------------------- #
# fixtures: a tiny lake where one bridge neighbour is NOT yet materialized
# --------------------------------------------------------------------------- #
# edgar:NVDA bridges to arxiv:1 on CHIP|h100 (materialized) AND would bridge to
# arxiv:pending on CHIP|blackwell — but arxiv:pending's document has not been
# fetched/extracted yet. CHIP|blackwell is therefore a fetch GAP.
_BASE_LAKE = {
    "edgar:NVDA": {
        "lens": "financial",
        "entities": [
            {"type": "CHIP", "surface": "H100"},
            {"type": "CHIP", "surface": "Blackwell"},
        ],
        "rels": [],
    },
    "arxiv:1": {
        "lens": "research",
        "entities": [{"type": "CHIP", "surface": "H100"}],
        "rels": [],
    },
}
# After the out-of-band run_ingestion_batch lands arxiv:pending, the same lake now
# contains its document (a CHIP|blackwell holder) — this is what resume sees.
_LAKE_AFTER_INGEST = {
    **_BASE_LAKE,
    "arxiv:pending": {
        "lens": "research",
        "entities": [
            {"type": "CHIP", "surface": "Blackwell"},
            {"type": "CHIP", "surface": "MI300X"},
        ],
        "rels": [],
    },
}


def _index_with_pending():
    idx = build_index(_BASE_LAKE)
    idx.register_pending(
        "arxiv:pending", "CHIP|blackwell",
        provenance=PENDING_PROV, entity_type="CHIP", canonical_surface="Blackwell",
    )
    return idx


def _engine(idx, *, n=2, k=50):
    cfg = GoGConfig(default_n=n, default_k=k, max_n=3, max_k=50)
    return ExpansionEngine(idx, config=cfg, bridge_rule=BridgeRule.from_entity_types(["CHIP"]))


def _parse(frames):
    out = []
    for f in frames:
        for line in f.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[len("data: "):]))
    return out


def _kind(event: dict) -> str:
    """The frame kind — loom control frames use ``type``; grow-live content events
    (needs_fetch / progress / new_source_graph) use the ``event_type`` discriminator."""
    return event.get("type") or event.get("event_type") or ""


# --------------------------------------------------------------------------- #
# Provenance-keyed graph-cache existence query
# --------------------------------------------------------------------------- #
class _FakeLake:
    """Records the SurrealQL it was asked and returns canned rows."""

    def __init__(self, rows):
        self.rows = rows
        self.last_sql = None
        self.last_binds = None

    def query(self, sql, binds=None):
        self.last_sql, self.last_binds = sql, binds
        return self.rows


def test_graph_cache_hit_resolves_source_graph():
    key = GraphCacheKey(**PENDING_PROV)  # the tier-2 key IS the provenance identity triple
    lake = _FakeLake([{"source_id": "arxiv:pending"}, {"source_id": "arxiv:pending"}])
    res = GraphCacheQuery(lake).presence(key, source_graph_id="arxiv:pending")
    assert res.exists is True
    assert res.source_graph_ids == ("arxiv:pending",)
    assert res.entity_count == 2
    # the triple is gated in the WHERE clause (presence is provenance-keyed).
    assert "code_sha = $code_sha" in lake.last_sql
    assert lake.last_binds["bundle_version"] == "bundle-v9"
    assert lake.last_binds["sgid"] == "arxiv:pending"


def test_graph_cache_miss_when_no_rows():
    key = GraphCacheKey(**PENDING_PROV)
    q = GraphCacheQuery(_FakeLake([]))
    assert q.exists(key, canonical_key="CHIP|blackwell") is False


def test_graph_cache_miss_on_provenance_mismatch():
    # A different triple → the WHERE filters everything out (date timestamps lie;
    # only the triple gates). The fake returns no rows for the mismatched binds.
    other = GraphCacheKey(code_sha="zzz9999", bundle_version="b0", pipeline_version="p0")
    res = GraphCacheQuery(_FakeLake([])).presence(other, source_graph_id="arxiv:pending")
    assert res.exists is False
    assert res.entity_count == 0


def test_graph_cache_requires_a_locator():
    import pytest
    with pytest.raises(ValueError):
        GraphCacheQuery(_FakeLake([])).presence(GraphCacheKey(**PENDING_PROV))


# --------------------------------------------------------------------------- #
# expand_level emits needs_fetch instead of skipping
# --------------------------------------------------------------------------- #
def test_expand_level_emits_needs_fetch_for_pending_atom():
    idx = _index_with_pending()
    eng = _engine(idx)
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)

    res = eng.expand_level(m)

    assert res.paused is True
    assert len(res.needs_fetch) == 1
    # the engine surfaces a framework-light INTERNAL gap record (plain dict); the
    # API layer maps it to kgspin-interface's NeedsFetchEvent wire shape.
    gap = res.needs_fetch[0]
    assert gap["missing_source_graph_id"] == "arxiv:pending"
    assert gap["canonical_key"] == "CHIP|blackwell"
    assert gap["depth"] == 1
    # the expected artifact identity travels with the gap (so the client knows what
    # to fetch/extract and can confirm via the graph-cache query afterward).
    assert gap["provenance"]["bundle_version"] == "bundle-v9"


def test_pending_atom_is_not_stitched_but_materialized_neighbour_is():
    idx = _index_with_pending()
    eng = _engine(idx)
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)
    eng.expand_level(m)
    # arxiv:1 (materialized H100 holder) was stitched; arxiv:pending was NOT.
    assert "arxiv:1" in m.source_graph_ids
    assert "arxiv:pending" not in m.source_graph_ids


def test_no_needs_fetch_when_lake_is_fully_materialized():
    # Sanity: the ORIGINAL LAKE has no pending atoms → no needs_fetch ever fires,
    # behaviour is unchanged (the hook is inert when there is no gap).
    idx = build_index(LAKE)
    eng = _engine(idx)
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)
    results = eng.expand(m)
    assert all(not r.paused for r in results)
    assert all(not r.needs_fetch for r in results)


# --------------------------------------------------------------------------- #
# Pause/resume with EXACT frontier-cursor assertions (no loop / no dup)
# --------------------------------------------------------------------------- #
def _ckeys(frontier):
    return {b["canonical_key"] for b in frontier.unexpanded_bridges}


def test_frontier_cursor_exact_state_after_needs_fetch_and_on_resume():
    # --- expand once: hits the gap, pauses ---
    idx = _index_with_pending()
    eng = _engine(idx)
    store = InMemoryManifestStore()
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)
    store.save(m)

    res = eng.expand_level(m)
    store.save(m)

    # EXACT cursor state immediately after the needs_fetch emission:
    assert res.paused is True
    f = m.frontier
    # the gap bridge is DEFERRED — still unexpanded, NOT in the dedup ledger.
    assert "CHIP|blackwell" in _ckeys(f)
    assert "CHIP|blackwell" not in f.expanded_keys
    # the materialized bridge WAS expanded (rendered once).
    assert "CHIP|h100" in f.expanded_keys
    # exactly one deferred entry for the gap key (no duplication).
    assert [b["canonical_key"] for b in f.unexpanded_bridges].count("CHIP|blackwell") == 1
    # the pending atom is NOT in the graph; the materialized neighbour is (once).
    assert "arxiv:pending" not in m.source_graph_ids
    assert m.source_graph_ids.count("arxiv:1") == 1
    assert f.depth_reached == 1

    # --- out-of-band ingest materializes arxiv:pending; resume on a fresh worker ---
    idx_after = build_index(_LAKE_AFTER_INGEST)
    eng_after = _engine(idx_after)
    persisted = store.load(m.wg_id)  # server owns the cursor — reload from store

    # re-running the SAME level must now make progress (no loop): it stitches the
    # previously-missing atom and finally retires the gap key.
    res2 = eng_after.expand_level(persisted)
    store.save(persisted)

    f2 = persisted.frontier
    # EXACT cursor state on resume:
    assert "arxiv:pending" in persisted.source_graph_ids           # stitched now
    assert persisted.source_graph_ids.count("arxiv:pending") == 1  # exactly once
    assert persisted.source_graph_ids.count("arxiv:1") == 1        # NOT re-stitched
    assert "CHIP|blackwell" in f2.expanded_keys                    # gap retired
    assert "CHIP|blackwell" not in _ckeys(f2)                      # left the frontier
    assert res2.paused is False                                    # gap resolved


def test_resume_without_ingest_does_not_loop_or_duplicate():
    # Re-running the gap level WITHOUT materializing the atom must re-pause cleanly
    # (idempotent) — never stitch a phantom, never duplicate the deferred entry.
    idx = _index_with_pending()
    eng = _engine(idx)
    store = InMemoryManifestStore()
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)

    eng.expand_level(m)
    store.save(m)
    sgs_after_first = list(m.source_graph_ids)
    deferred_after_first = [b["canonical_key"] for b in m.frontier.unexpanded_bridges]

    # resume against the SAME (still-pending) index — no new data.
    persisted = store.load(m.wg_id)
    res2 = eng.expand_level(persisted)

    assert res2.paused is True
    assert list(persisted.source_graph_ids) == sgs_after_first  # no phantom stitch
    assert [b["canonical_key"] for b in persisted.frontier.unexpanded_bridges] == deferred_after_first


# --------------------------------------------------------------------------- #
# Over SSE — needs_fetch + paused frames, then resume
# --------------------------------------------------------------------------- #
def test_sse_emits_needs_fetch_and_paused_then_resumes():
    idx = _index_with_pending()
    eng = _engine(idx)
    store = InMemoryManifestStore()
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)
    store.save(m)

    events = _parse(list(ResumableExpansionStream(eng, store, index=idx).stream(m.wg_id)))
    kinds = [_kind(e) for e in events]
    assert "needs_fetch" in kinds
    assert kinds[-1] == "paused"           # paused is terminal (no done frame)
    assert "done" not in kinds
    # needs_fetch is the SHARED grow-live wire shape (discriminated on event_type).
    nf = next(e for e in events if _kind(e) == "needs_fetch")
    assert nf["event_type"] == "needs_fetch"
    assert nf["bridge_key"] == "CHIP|blackwell"
    assert nf["entity_surface"] == "Blackwell"
    assert nf["provenance"]["bundle_version"] == "bundle-v9"
    assert nf["candidate_urls"] == []      # loom suggests NO urls (bright line)
    assert nf["frontier_token"]["origin_bridge_key"] == "CHIP|blackwell"
    paused = events[-1]
    assert paused["resumable"] is True
    assert paused["needs_fetch_count"] == 1
    assert paused["frontier_token"]["pending"] == 1
    assert paused["frontier_token"]["token"].startswith("ft")

    # the build is paused (resumable), not complete.
    assert store.load(m.wg_id).status == "building"

    # out-of-band ingest → resume on a fresh stream/engine reading the persisted cursor.
    idx_after = build_index(_LAKE_AFTER_INGEST)
    eng_after = _engine(idx_after)
    events2 = _parse(list(
        ResumableExpansionStream(eng_after, store, index=idx_after).stream(m.wg_id)
    ))
    assert _kind(events2[0]) == "start"
    assert events2[0]["resumed"] is True
    assert _kind(events2[-1]) == "done"
    assert "arxiv:pending" in events2[-1]["source_graph_ids"]
    assert store.load(m.wg_id).status == "complete"


# --------------------------------------------------------------------------- #
# Aggressive SSE teardown
# --------------------------------------------------------------------------- #
class _ManagedResource:
    """A stand-in upstream connection / DB cursor — counts close() calls."""

    def __init__(self):
        self.close_count = 0

    @property
    def closed(self):
        return self.close_count > 0

    def close(self):
        self.close_count += 1


def _multi_level_setup():
    # K=1 over the full LAKE → several levels, so we can drop mid-stream.
    idx = build_index(LAKE)
    store = InMemoryManifestStore()
    eng = _engine(idx, n=2, k=1)
    m = eng.start("edgar:NVDA", "financial", n=2, k=1)
    store.save(m)
    return idx, store, eng, m


def test_graceful_generatorexit_releases_resource_once():
    idx, store, eng, m = _multi_level_setup()
    resource = _ManagedResource()
    stream = ResumableExpansionStream(eng, store, index=idx, resource=resource)
    gen = stream.stream(m.wg_id)
    next(gen)  # start
    next(gen)  # first level
    assert resource.closed is False
    gen.close()  # graceful client disconnect → GeneratorExit
    assert resource.close_count == 1
    # the frontier was persisted → resumable, not lost.
    assert store.load(m.wg_id).frontier.depth_reached >= 1


def test_uncooperative_disconnect_still_releases_resource():
    # An ungraceful drop surfaces as an arbitrary exception thrown into the gen
    # (e.g. a socket timeout). The stream does not catch it — but the `finally`
    # backstop MUST still reap the resource (no dangling cursor on Slowloris).
    idx, store, eng, m = _multi_level_setup()
    resource = _ManagedResource()
    gen = ResumableExpansionStream(eng, store, index=idx, resource=resource).stream(m.wg_id)
    next(gen)  # start
    next(gen)  # first level
    try:
        gen.throw(TimeoutError("simulated socket timeout"))
    except TimeoutError:
        pass
    assert resource.close_count == 1


def test_normal_completion_releases_resource_once():
    idx = build_index(LAKE)
    store = InMemoryManifestStore()
    eng = _engine(idx, n=2, k=50)
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)
    store.save(m)
    resource = _ManagedResource()
    list(ResumableExpansionStream(eng, store, index=idx, resource=resource).stream(m.wg_id))
    assert resource.close_count == 1


def test_async_cancellederror_reaps_generator_and_resource():
    idx, store, eng, m = _multi_level_setup()
    resource = _ManagedResource()
    stream = ResumableExpansionStream(eng, store, index=idx, resource=resource)

    async def drive():
        agen = stream.astream(m.wg_id)
        await agen.__anext__()  # start
        await agen.__anext__()  # first level
        # framework cancels the response task on disconnect:
        try:
            await agen.athrow(asyncio.CancelledError())
        except asyncio.CancelledError:
            pass

    asyncio.run(drive())
    assert resource.close_count == 1
    # build remains resumable (frontier persisted across the cancel).
    assert store.load(m.wg_id).frontier.depth_reached >= 1
