"""Bulk-payload shape test (IDs as the comms layer).

The bulk graph payload
is the **comms layer of IDs** — every edge carries its relationship id and the
subject/object node ids, and the client fetches evidence BY ID on click. The heavy
provenance block is therefore explicitly NOT serialized inline. This test pins
that contract: the payload carries the IDs a by-id lookup needs, and carries no
inline ``provenance`` block (which would be the dropped v1 approach).
"""

from __future__ import annotations

from kgspin_loom.build.world_graph import World
from kgspin_loom.serialization import serialize_world

_REC = {
    "subject": "NVIDIA", "subject_type": "COMPANY",
    "predicate": "offers", "object": "DGX", "object_type": "COMMERCIAL_OFFERING",
    "confidence": None, "doc_id": "edgar:NVDA:10-Q", "doc_path": "p1", "evidence_text": "",
    # Even if core attaches a provenance block to the record, the bulk serializer
    # does not lift it into the payload — it travels in the DB, fetched by id.
    "provenance": {
        "source_span": {"char_start": 120, "char_end": 184},
        "source_sentence": "NVIDIA offers the DGX platform to enterprise customers.",
        "source_doc_id": "edgar:NVDA:10-Q",
    },
}


def _world(rec: dict) -> World:
    w = World()
    w.add_edge_record("financial", "src1", "deterministic", "edgar_api", rec)
    return w


def _the_edge(payload: dict) -> dict:
    assert payload["edges"], "expected at least one edge"
    return payload["edges"][0]


def test_edge_carries_the_ids_a_by_id_lookup_needs():
    """The comms layer: each edge carries its rel id + subject/object node ids."""
    edge = _the_edge(serialize_world(_world(_REC)))
    assert edge["id"]              # the relationship id (backs rel_id lookup)
    assert edge["from"]            # subject node id
    assert edge["to"]              # object node id
    assert edge["predicate"] == "offers"


def test_bulk_payload_carries_no_inline_provenance_block():
    """The dropped-v1 inline block must NOT appear — evidence is served by id."""
    payload = serialize_world(_world(_REC))
    assert "provenance" not in _the_edge(payload)
    assert "provenance_fields" not in payload["stats"]


def test_metadata_whitelist_still_present_on_edges():
    """The pre-existing metadata whitelist is still present on edges."""
    edge = _the_edge(serialize_world(_world(_REC)))
    assert "master_type" in edge
    assert "corroboration_status" in edge
    assert "verification_status" in edge  # transitional wire alias
