"""Unit tests for schema-declared metadata serialization.

The corroboration column is ``corroboration_status``
with ladder wire values; serialize ALSO emits the deprecated ``verification_status``
key as a transitional wire alias with OLD values for existing readers.
"""

from __future__ import annotations

from kgspin_loom.build.world_graph import World, corroboration_status_for_class
from kgspin_loom.serialization import (
    SCHEMA_METADATA_WHITELIST,
    edge_metadata,
    node_metadata,
    serialize_world,
)

# the deprecated transitional alias key kept on every node/edge
_ALIAS = "verification_status"


def _world_with_one_edge() -> World:
    w = World()
    rec = {
        "subject": "Acme", "subject_type": "COMPANY",
        "predicate": "offers", "object": "Widget", "object_type": "COMMERCIAL_OFFERING",
        "confidence": 1.0, "doc_id": "d1", "doc_path": "p1", "evidence_text": "",
    }
    w.add_edge_record("financial", "src1", "deterministic", "edgar_api", rec)
    return w


def test_whitelist_is_exactly_the_two_columns():
    assert SCHEMA_METADATA_WHITELIST == ("master_type", "corroboration_status")


def test_edge_corroboration_status_derives_from_class():
    # verified-backbone classes are born AUTHORITATIVE; everything else UNCORROBORATED.
    assert corroboration_status_for_class("deterministic") == "authoritative"
    assert corroboration_status_for_class("curated") == "authoritative"
    assert corroboration_status_for_class("stochastic") == "uncorroborated"


def test_nodes_and_edges_carry_whitelist_fields_and_alias():
    w = _world_with_one_edge()
    payload = serialize_world(w)
    assert payload["nodes"], "expected at least one node"
    assert payload["edges"], "expected at least one edge"
    for node in payload["nodes"]:
        assert "master_type" in node
        assert "corroboration_status" in node
        assert _ALIAS in node  # transitional wire alias
    for edge in payload["edges"]:
        assert "master_type" in edge
        assert "corroboration_status" in edge
        # deterministic edge → born-authoritative backbone
        assert edge["corroboration_status"] == "authoritative"
        # the deprecated alias mirrors it with the OLD wire value
        assert edge[_ALIAS] == "verified"


def test_set_node_metadata_populates_master_type():
    w = _world_with_one_edge()
    ok = w.set_node_metadata("COMPANY", "Acme",
                             master_type="company_master", corroboration_status="authoritative")
    assert ok
    payload = serialize_world(w)
    company = next(n for n in payload["nodes"] if n["node_type"] == "COMPANY")
    assert company["master_type"] == "company_master"
    assert company["corroboration_status"] == "authoritative"
    assert company[_ALIAS] == "verified"  # transitional alias


def test_set_node_metadata_does_not_blank_with_none():
    w = _world_with_one_edge()
    w.set_node_metadata("COMPANY", "Acme", master_type="company_master")
    # a later row with no master_type must not erase it
    w.set_node_metadata("COMPANY", "Acme", corroboration_status="authoritative")
    md = node_metadata(w.nodes["COMPANY|acme"])
    assert md["master_type"] == "company_master"
    assert md["corroboration_status"] == "authoritative"
    assert md[_ALIAS] == "verified"


def test_projection_helpers_are_closed_plus_alias():
    """node_metadata/edge_metadata expose ONLY the whitelist + the transitional alias."""
    node = {"id": "x", "label": "X", "secret": "leak", "master_type": "m"}
    assert set(node_metadata(node)) == set(SCHEMA_METADATA_WHITELIST) | {_ALIAS}
    assert "secret" not in node_metadata(node)
    edge = {"id": "e", "predicate": "p", "corroboration_status": "authoritative"}
    md = edge_metadata(edge)
    assert set(md) == set(SCHEMA_METADATA_WHITELIST) | {_ALIAS}
    assert md["corroboration_status"] == "authoritative" and md[_ALIAS] == "verified"


def test_stats_advertise_the_contract():
    payload = serialize_world(_world_with_one_edge())
    assert payload["stats"]["schema_metadata_whitelist"] == list(SCHEMA_METADATA_WHITELIST)
