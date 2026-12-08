"""Stateless resumable SSE expansion ."""

from __future__ import annotations

import json

from gog_fakes import InMemoryManifestStore, build_index
from test_gog_assembly import LAKE

from kgspin_loom.api.sse.expansion import (
    ResumableExpansionStream,
    keepalive_comment,
    sse_event,
)
from kgspin_loom.engine.config import GoGConfig
from kgspin_loom.engine.expansion import ExpansionEngine
from kgspin_loom.engine.lenses import BridgeRule


def _setup(n=2, k=50):
    idx = build_index(LAKE)
    store = InMemoryManifestStore()
    cfg = GoGConfig(default_n=n, default_k=k, max_n=3, max_k=50)
    eng = ExpansionEngine(idx, config=cfg, bridge_rule=BridgeRule.from_entity_types(["CHIP"]))
    return idx, store, eng


def _parse(frames):
    out = []
    for f in frames:
        for line in f.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[len("data: "):]))
    return out


def test_sse_event_and_keepalive_format():
    frame = sse_event({"a": 1}, event="level", event_id="wg1")
    assert "event: level" in frame and "id: wg1" in frame
    assert frame.endswith("\n\n")
    assert keepalive_comment().startswith(":")


def test_stream_emits_start_levels_done():
    idx, store, eng = _setup()
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)
    store.save(m)
    stream = ResumableExpansionStream(eng, store, index=idx)
    events = _parse(list(stream.stream(m.wg_id)))
    types = [e["type"] for e in events]
    assert types[0] == "start"
    assert types[-1] == "done"
    assert "level" in types
    done = events[-1]
    assert done["status"] == "complete"
    assert "arxiv:1" in done["source_graph_ids"]
    assert done["snapshot"] == "materialized"


def test_stream_persists_frontier_after_each_level():
    idx, store, eng = _setup()
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)
    store.save(m)
    stream = ResumableExpansionStream(eng, store, index=idx)
    # consume only the first two frames (start + first level), then stop — simulating
    # a client that drops mid-build.
    gen = stream.stream(m.wg_id)
    next(gen)  # start
    next(gen)  # first level
    gen.close()  # client disconnect → GeneratorExit
    # the frontier was persisted; the manifest is mid-build, not lost.
    persisted = store.load(m.wg_id)
    assert persisted.frontier.depth_reached >= 1
    assert "arxiv:1" in persisted.source_graph_ids


def test_resume_from_persisted_frontier_on_a_fresh_worker():
    idx, store, eng = _setup(n=2)
    m = eng.start("edgar:NVDA", "financial", n=2, k=1)  # K=1 → multiple levels
    store.save(m)
    # worker A expands one level then the client drops.
    genA = ResumableExpansionStream(eng, store, index=idx).stream(m.wg_id)
    next(genA)  # start
    next(genA)  # level 1
    genA.close()
    after_a = store.load(m.wg_id)
    sgs_after_a = set(after_a.source_graph_ids)

    # worker B (a brand-new stream object — no shared memory) resumes from the DB.
    engB = ExpansionEngine(idx, config=eng.config,
                           bridge_rule=BridgeRule.from_entity_types(["CHIP"]))
    events = _parse(list(ResumableExpansionStream(engB, store, index=idx).stream(m.wg_id)))
    assert events[0]["type"] == "start"
    assert events[0]["resumed"] is True
    final = store.load(m.wg_id)
    # B made progress beyond where A left off (resumed, not restarted).
    assert set(final.source_graph_ids) >= sgs_after_a


def test_expand_one_more_level_via_additional_levels():
    idx, store, eng = _setup(n=1)
    m = eng.start("edgar:NVDA", "financial", n=1, k=50)
    store.save(m)
    ResumableExpansionStream(eng, store, index=idx).stream(m.wg_id)
    list(ResumableExpansionStream(eng, store, index=idx).stream(m.wg_id))
    # now request one more level (N+1) against the persisted frontier.
    events = _parse(list(
        ResumableExpansionStream(eng, store, index=idx).stream(m.wg_id, additional_levels=1)
    ))
    assert events[0]["type"] == "start"
    # arxiv:2 (depth-2, via AMD→MI300X) appears only after the extra level.
    assert "arxiv:2" in store.load(m.wg_id).source_graph_ids


def test_stream_missing_manifest_emits_error():
    idx, store, eng = _setup()
    events = _parse(list(ResumableExpansionStream(eng, store).stream("nope")))
    assert events[0]["type"] == "error"
