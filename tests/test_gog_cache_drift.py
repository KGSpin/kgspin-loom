"""Cached pinned views + async drift ."""

from __future__ import annotations

from gog_fakes import InMemoryManifestStore, build_index
from test_gog_assembly import LAKE

from kgspin_loom.engine.cache import (
    materialize_snapshot,
    open_pinned_view,
    resolve_live_view,
)
from kgspin_loom.engine.config import GoGConfig
from kgspin_loom.engine.expansion import ExpansionEngine
from kgspin_loom.engine.lenses import BridgeRule
from kgspin_loom.jobs.drift_checker import compute_drift, run_drift_job


def _built():
    idx = build_index(LAKE)
    store = InMemoryManifestStore()
    eng = ExpansionEngine(idx, config=GoGConfig(default_n=2, default_k=50, max_n=3),
                          bridge_rule=BridgeRule.from_entity_types(["CHIP"]))
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)
    eng.expand(m)
    store.save(m)
    return idx, store, m


def test_materialize_then_open_is_a_cache_hit():
    idx, store, m = _built()
    materialize_snapshot(idx, store, m)
    opened = open_pinned_view(idx, store, m)
    assert opened["source"] == "cache"
    assert opened["view"]["stats"]["node_count"] > 0
    # latency is a real number (the <2s open path is measured)
    assert isinstance(opened["latency_ms"], float)


def test_open_with_no_snapshot_self_heals_then_hits():
    idx, store, m = _built()
    first = open_pinned_view(idx, store, m)
    assert first["source"] == "resolved"  # cache miss → resolved + backfilled
    second = open_pinned_view(idx, store, m)
    assert second["source"] == "cache"    # now a hit


def test_drift_is_zero_when_lake_unchanged():
    idx, store, m = _built()
    materialize_snapshot(idx, store, m)
    report = compute_drift(idx, store, m.wg_id)
    assert report is not None
    assert report.drifted is False
    assert report.added_nodes == [] and report.removed_nodes == []


def test_drift_detects_a_new_entity_in_a_referenced_source_graph():
    idx, store, m = _built()
    materialize_snapshot(idx, store, m)
    # the pinned snapshot is frozen; now the live lake gains a new entity in a
    # referenced source-graph (re-extraction). The drift job must see it.
    live_before = resolve_live_view(idx, m)
    idx.source_graphs["edgar:NVDA"].canonical_keys = frozenset(
        set(idx.source_graphs["edgar:NVDA"].canonical_keys) | {"CHIP|rubin"}
    )
    idx.key_meta["CHIP|rubin"] = {"canonical_key": "CHIP|rubin", "entity_type": "CHIP",
                                  "canonical_surface": "Rubin", "canonical_id": None,
                                  "master_type": None}
    idx.by_canonical_key["CHIP|rubin"] = frozenset({"edgar:NVDA"})

    report = compute_drift(idx, store, m.wg_id)
    assert report.drifted is True
    assert "CHIP|rubin" in report.added_nodes
    assert report.live_nodes == len(live_before["nodes"]) + 1


def test_run_drift_job_stamps_each_snapshot():
    idx, store, m = _built()
    materialize_snapshot(idx, store, m)
    summary = run_drift_job(idx, store)
    assert summary["checked"] == 1
    # the drift result was persisted onto the snapshot row.
    assert store.drift  # at least one drift readout stamped
