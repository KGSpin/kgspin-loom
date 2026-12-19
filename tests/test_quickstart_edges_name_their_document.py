"""The README quickstart: every joined edge names the document it came from (its `doc_ids`), here the source ids the
records were added under, since the records name no `doc_id` of their own."""
from __future__ import annotations

from kgspin_loom.build.world_graph import World
from kgspin_loom.serialization import serialize_world


def test_each_quickstart_edge_names_its_document():
    world = World()
    world.add_edge_record("tech", "doc-a", "deterministic", "example", {
        "subject": "NVIDIA", "subject_type": "COMPANY",
        "predicate": "produces", "object": "H100", "object_type": "PRODUCT"})
    world.add_edge_record("tech", "doc-b", "deterministic", "example", {
        "subject": "Acme Cloud", "subject_type": "COMPANY",
        "predicate": "partners_with", "object": "NVIDIA", "object_type": "COMPANY"})
    edges = {e["predicate"]: e["doc_ids"] for e in serialize_world(world)["edges"]}
    assert edges == {"produces": ["doc-a"], "partners_with": ["doc-b"]}


def test_a_record_that_names_its_document_keeps_it():
    world = World()
    world.add_edge_record("tech", "graph-1", "deterministic", "example", {
        "subject": "A", "subject_type": "COMPANY", "predicate": "p", "object": "B", "object_type": "COMPANY",
        "doc_id": "filing-7"})
    assert [e["doc_ids"] for e in serialize_world(world)["edges"]] == [["filing-7"]]
