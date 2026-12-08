"""A dependency-free fake ``GraphStore`` with the mention-incidence surface.

Mirrors the interface's ``InMemoryGraphStore`` reference semantics (membership ∪
incidence, the 5 incidence methods) and computes ``incidence_store_stats().N``
honestly over the SAME membership∪incidence population df is drawn from, so the ``df ≤ N`` invariant holds and handler-3 tests need no DB.
"""

from __future__ import annotations

from kgspin_interface.graph_store import (
    DocumentReferenceSet,
    IncidenceStoreStats,
    MentionIncidence,
)


class FakeIncidenceStore:
    def __init__(self) -> None:
        self._membership: dict[str, set[str]] = {}  # canonical_id -> doc_ids
        self._incidences: dict[str, tuple[MentionIncidence, ...]] = {}  # doc_id -> incs
        self._revision = 0

    # -- membership (stands in for persist's source_doc_ids write) -------
    def add_membership(self, canonical_id: str, doc_ids) -> None:
        self._membership[canonical_id] = set(doc_ids)
        self._revision += 1

    # -- the incidence write path -----------------------------------------------
    def materialize_incidences(self, doc_id, incidences) -> None:
        for inc in incidences:
            if inc.doc_id != doc_id:
                raise ValueError("incidence.doc_id must equal the write-scope doc_id")
        if incidences:
            self._incidences[doc_id] = tuple(incidences)
        else:
            self._incidences.pop(doc_id, None)
        self._revision += 1

    # -- the incidence reads -----------------------------------------------------
    def incidences_by_documents(self, doc_ids):
        out = []
        for d in doc_ids:
            out.extend(self._incidences.get(d, ()))
        return tuple(out)

    def incidences_by_canonical_ids(self, canonical_ids):
        return tuple(
            inc
            for incs in self._incidences.values()
            for inc in incs
            if inc.canonical_id in canonical_ids
        )

    def referencing_documents(self, canonical_ids):
        out = []
        for cid in canonical_ids:
            docs: set[str] = set(self._membership.get(cid, set()))
            for incs in self._incidences.values():
                for inc in incs:
                    if inc.canonical_id == cid:
                        docs.add(inc.doc_id)
            out.append(DocumentReferenceSet(canonical_id=cid, document_ids=frozenset(docs)))
        return tuple(out)

    def incidence_store_stats(self):
        docs: set[str] = set()
        for member_docs in self._membership.values():
            docs |= member_docs
        for incs in self._incidences.values():
            for inc in incs:
                docs.add(inc.doc_id)
        return IncidenceStoreStats(
            n_reference_docs=len(docs), store_revision=str(self._revision)
        )
