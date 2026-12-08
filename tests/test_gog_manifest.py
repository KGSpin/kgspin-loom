"""World-graph manifest models — round-trip, frontier, ids."""

from __future__ import annotations

from kgspin_loom.models.manifest import (
    STATUS_BOUNDED,
    Frontier,
    Provenance,
    WorldGraphManifest,
    new_wg_id,
)


def test_new_wg_id_is_deterministic_and_salt_varies():
    a = new_wg_id("NVDA", "financial")
    b = new_wg_id("NVDA", "financial")
    assert a == b and a.startswith("wg")
    assert new_wg_id("NVDA", "financial", "nonce") != a


def test_manifest_row_round_trip_preserves_references_and_frontier():
    m = WorldGraphManifest(
        wg_id="wg1", seed="NVDA", lens="financial", n=2, k=25,
        provenance=Provenance(lens="financial", n=2, k=25,
                              join_spec_version="ai-1", generated_against_version="v9"),
    )
    m.add_source_graphs(["edgar:NVDA", "arxiv:1"])
    m.frontier.unexpanded_bridges.append(
        {"canonical_key": "CHIP|h100", "depth": 1, "from_source_graph_id": "edgar:NVDA", "score": 0.5}
    )
    m.frontier.expanded_keys.append("CHIP|mi300x")
    m.frontier.depth_reached = 1

    back = WorldGraphManifest.from_row(m.to_row())
    assert back.source_graph_ids == ["edgar:NVDA", "arxiv:1"]
    assert back.frontier.unexpanded_bridges[0]["canonical_key"] == "CHIP|h100"
    assert back.frontier.expanded_keys == ["CHIP|mi300x"]
    assert back.frontier.depth_reached == 1
    assert back.provenance.join_spec_version == "ai-1"
    assert back.provenance.generated_against_version == "v9"


def test_manifest_stores_references_not_flattened_entities():
    # the row must carry source_graph_ids, never a flattened entity/rel id dump.
    m = WorldGraphManifest(wg_id="wg1", seed="x", lens="l")
    m.add_source_graphs(["a", "b"])
    row = m.to_row()
    assert "source_graph_ids" in row
    assert "entity_ids" not in row and "nodes" not in row


def test_add_source_graphs_dedups_order_stable():
    m = WorldGraphManifest(wg_id="wg1", seed="x", lens="l")
    assert m.add_source_graphs(["a", "b", "a"]) == 2
    assert m.add_source_graphs(["b", "c"]) == 1
    assert m.source_graph_ids == ["a", "b", "c"]


def test_mark_bounded_sets_status_and_reason():
    m = WorldGraphManifest(wg_id="wg1", seed="x", lens="l")
    m.mark_bounded("memory_circuit_breaker")
    assert m.bounded is True
    assert m.status == STATUS_BOUNDED
    assert m.bounded_reason == "memory_circuit_breaker"


def test_frontier_from_dict_tolerates_missing_keys():
    f = Frontier.from_dict({})
    assert f.unexpanded_bridges == [] and f.expanded_keys == [] and f.depth_reached == 0
    assert Frontier.from_dict(None).is_empty()
