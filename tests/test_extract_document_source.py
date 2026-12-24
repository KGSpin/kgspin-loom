"""The hand-over document as a World source, folding by entity form, and lineage across two folds. Made-up names only."""

from __future__ import annotations

from kgspin_loom.build.entity_resolution import canonicalize_world
from kgspin_loom.build.extract_document import source_from_extract_document
from kgspin_loom.build.name_forms import fold_name_forms
from kgspin_loom.build.world_graph import FORMAT_LOADERS, assemble_world
from kgspin_loom.snapping import InMemoryCandidateProvider, MasterCandidate, SnappingEngine
from kgspin_loom.snapping.normalize import NormalizationPolicy

FORMS = NormalizationPolicy(safe_suffixes=("inc", "ltd"))


def _document(doc_id: str, maker: str, thing: str, sentences=("made it.",)) -> dict:
    return {
        "doc_id": doc_id,
        "entities": [{"entity_id": "ORG|exact|a", "entity_type": "COMPANY", "name": maker},
                     {"entity_id": "PRODUCT|exact|b", "entity_type": "OFFERING", "name": thing}],
        "relationships": [{
            "rel_id": "r1", "subject_id": "ORG|exact|a", "predicate": "offers", "object_id": "PRODUCT|exact|b",
            "confidence": 0.9, "document_time": "2030-01-02",
            "assertions": [{"confidence": 0.9, "provenance": {
                "source_span": {"char_start": 5, "char_end": 13}, "source_sentence": s, "source_doc_id": doc_id,
                "span_status": "located"},
                "typed_metadata": {"payload": {"fields": [{"field": "tense", "value": "past"}]}}} for s in sentences],
        }],
    }


def _world(*documents: dict):
    return assemble_world([source_from_extract_document(d, {"lens": "any"}) for d in documents])


def test_the_format_is_registered():
    assert FORMAT_LOADERS["extract_document"] is source_from_extract_document


def test_node_type_is_the_entity_type_not_the_top_type_in_the_id():
    assert set(_world(_document("d1", "Zephyr Dynamics", "Quill")).nodes) == {"COMPANY|zephyr dynamics", "OFFERING|quill"}


def test_every_stating_sentence_keeps_its_date_fields_and_span():
    world = _world(_document("d1", "Zephyr Dynamics", "Quill", ("made it.", "sold it.")))
    (edge,) = world.edges.values()
    assert [r["evidence_text"] for r in edge["doc_refs"]] == ["made it.", "sold it."]
    kept = edge["doc_refs"][0]["assertion"]
    assert kept["document_time"] == "2030-01-02"
    assert kept["fields"] == [{"field": "tense", "value": "past"}]
    assert kept["source_span"] == {"char_start": 5, "char_end": 13}


def test_direction_and_formations_come_from_the_envelope():
    envelope = {"document": _document("d1", "Zephyr Dynamics", "Quill"),
                "outside_contract": {"direction": {"r1": "undirected"}, "formations": {"r1": [[{"producer": "p"}]]}}}
    (edge,) = _world(envelope).edges.values()
    assert edge["direction"] == "undirected"
    assert edge["doc_refs"][0]["assertion"]["formations"] == [{"producer": "p"}]


def test_forms_fold_within_a_type_and_only_for_the_named_types():
    world = _world(_document("d1", "Zephyr Dynamics, Inc.", "Quill Ltd"), _document("d2", "Zephyr Dynamics", "Quill"))
    fold_name_forms(world, FORMS, surface_types=["COMPANY"])
    assert set(world.nodes) == {"COMPANY|zephyr dynamics", "OFFERING|quill ltd", "OFFERING|quill"}
    node = world.nodes["COMPANY|zephyr dynamics"]
    assert node["canonical_id"] is None and node["label"] == "Zephyr Dynamics, Inc."
    assert node["merge_lineage"] == ["COMPANY|zephyr dynamics", "COMPANY|zephyr dynamics, inc"]


def test_an_empty_policy_folds_nothing():
    world = _world(_document("d1", "Zephyr Dynamics, Inc.", "Quill"), _document("d2", "Zephyr Dynamics", "Quill"))
    before = set(world.nodes)
    fold_name_forms(world, NormalizationPolicy(), surface_types=["COMPANY"])
    assert set(world.nodes) == before


def test_a_second_fold_keeps_the_lineage_of_the_first():
    world = _world(_document("d1", "Zephyr Dynamics, Inc.", "Quill"), _document("d2", "Zephyr Dynamics", "Quill"),
                   _document("d3", "Zephyrdyne", "Quill"))
    fold_name_forms(world, FORMS, surface_types=["COMPANY"])
    master = MasterCandidate(canonical_id="m:1", master_type="t", canonical_surface="Zephyr Dynamics",
                             exact_keys=[("zephyr dynamics, inc", "name"), ("zephyrdyne", "name")],
                             search_terms=["zephyr dynamics, inc", "zephyrdyne"])
    canonicalize_world(world, SnappingEngine(InMemoryCandidateProvider([master])), surface_types={"COMPANY"})
    assert world.nodes["m:1"]["merge_lineage"] == [
        "COMPANY|zephyr dynamics", "COMPANY|zephyr dynamics, inc", "COMPANY|zephyrdyne"]
