"""Reader for the interface hand-over document (``kgspin_interface.ingest.ExtractDocument``).

``source_from_extract_document(data, src)`` turns one document's extract, as JSON, into the source dict
:func:`kgspin_loom.build.world_graph.assemble_world` takes. It is registered as the ``extract_document`` format.

``data`` is the document itself, or an envelope ``{"document": ..., "outside_contract": ...}`` whose second part may
give what the contract does not carry: ``direction`` and ``formations``, each keyed by ``rel_id``, and the
``extraction_class`` / ``extraction_method`` of the run.

One record per assertion, so every stating sentence of a fact stays on the joined edge. The entity's own type is the
node type; the top-level type inside the entity id is not read. An entity no relationship names is in ``entities`` and
gets no node, as for every other format.
"""

from __future__ import annotations

from collections.abc import Mapping

from kgspin_loom.relation_direction import carry_direction


def _assertion(assertion: Mapping, rel: Mapping, formations) -> dict:
    """What a joined edge keeps of one stating sentence beside its text; empty keys are left out."""
    provenance = assertion.get("provenance") or {}
    located = provenance.get("span_status") in (None, "located")
    kept = {
        "source_span": provenance.get("source_span") if located else None,
        "subject_span": provenance.get("subject_span"),
        "object_span": provenance.get("object_span"),
        "confidence": assertion.get("confidence"),
        "fields": ((assertion.get("typed_metadata") or {}).get("payload") or {}).get("fields"),
        "document_time": rel.get("document_time") or provenance.get("document_time"),
        "formations": formations,
    }
    return {k: v for k, v in kept.items() if v}


def source_from_extract_document(data: Mapping, src: Mapping) -> dict:
    """One hand-over document as a source dict. The lens and any overrides come from ``src``."""
    document = data.get("document") or data
    outside = data.get("outside_contract") or {}
    doc_id = document["doc_id"]
    by_id = {e["entity_id"]: e for e in document.get("entities", [])}
    direction, formations = outside.get("direction") or {}, outside.get("formations") or {}
    relationships, records = [], []
    for rel in document.get("relationships", []):
        subject, object_ = by_id[rel["subject_id"]], by_id[rel["object_id"]]
        way = {"direction": rel.get("direction") or direction.get(rel["rel_id"])}
        relationships.append(carry_direction(
            {"subject": subject["name"], "predicate": rel["predicate"], "object": object_["name"]}, way))
        formed = formations.get(rel["rel_id"]) or []
        assertions = rel.get("assertions") or [{"provenance": rel.get("provenance"), "confidence": rel.get("confidence")}]
        for i, assertion in enumerate(assertions):
            record = carry_direction({
                "subject": subject["name"], "subject_type": subject["entity_type"],
                "predicate": rel["predicate"],
                "object": object_["name"], "object_type": object_["entity_type"],
                "confidence": rel.get("confidence"),
                "evidence_text": (assertion.get("provenance") or {}).get("source_sentence", ""),
                "doc_id": doc_id, "doc_path": src.get("doc_path", ""),
            }, way)
            kept = _assertion(assertion, rel, formed[i] if i < len(formed) else None)
            if kept:
                record["assertion"] = kept
            records.append(record)
    return {
        "lens": src.get("lens", ""),
        "source_id": src.get("id") or doc_id,
        "partition": str(src.get("partition") or ""),
        "extraction_class": src.get("extraction_class") or outside.get("extraction_class") or "deterministic",
        "extraction_method": src.get("extraction_method") or outside.get("extraction_method") or "",
        "entities": [{"text": e["name"], "entity_type": e["entity_type"]} for e in document.get("entities", [])],
        "relationships": relationships,
        "records": records,
    }
