"""Handler 2 — bridge/grow planning superset.

Incidences widen "the graph's own entities" for the GKG bridge query and the
entity-type → corpus growth routing — the discovery payoff, with **zero render
dependency** (nothing here draws a canvas mark; the badge law is untouched).

Both reads are **indexed and per-request-scoped** to the focus/source-graph doc
set (or an explicit canonical-id set) — **never a collection scan** (the
whole-store-scan pathology is a scar, §4). The set forms are N+1-safe: one call for
the whole scope, not one per document/id.

Domain-agnostic: this widens a set of *canonical entities* — loom names no domain,
no master table, no company. The universe that produced the incidences was injected
at the resolution gate; handler 2 only reads the resulting collection through the
sanctioned port.
"""

from __future__ import annotations

from typing import Iterable


def incidence_widened_entities(
    doc_ids: Iterable[str],
    entity_ids: Iterable[str],
    store,
) -> frozenset[str]:
    """The bridge/grow planning superset: a graph's in-graph entities UNIONed with
    the resolved-incidence canonical ids referenced by the graph's own documents.

    "The graph's own entities" for the bridge query is no longer just the edged
    nodes — it includes every entity the graph's documents *mention* (resolved,
    edgeless). One indexed ``incidences_by_documents`` call over the graph's doc
    set; nothing store-wide.

    :param doc_ids: the graph's document set ``D(G)`` (the request scope).
    :param entity_ids: the graph's in-graph canonical entities (the edged nodes —
        which never enter the incidence collection, so they must be unioned in).
    :param store: a ``GraphStore`` exposing ``incidences_by_documents``.
    """
    scoped = store.incidences_by_documents(frozenset(doc_ids))
    return frozenset(set(entity_ids) | {inc.canonical_id for inc in scoped})


def documents_for_growth(canonical_ids: Iterable[str], store) -> frozenset[str]:
    """Entity-type → corpus growth routing: the documents that reference the target
    canonical entities, read through the **single sanctioned accessor**
    (membership ∪ incidence, ``referencing_documents``) — so a doc that references a
    target only as a resolved mention (edgeless) is surfaced as a growth candidate.

    One indexed, per-request-scoped call over the explicit target set; N+1-safe.
    Direct dual reads of membership and incidence are forbidden — the union is the
    accessor's job, so growth routing reads doc-reference truth in
    exactly one place.
    """
    docs: set[str] = set()
    for drs in store.referencing_documents(frozenset(canonical_ids)):
        docs |= set(drs.document_ids)
    return frozenset(docs)
