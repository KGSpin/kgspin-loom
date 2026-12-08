"""Handler 2, the bridge/grow planning superset.

Incidences widen "the graph's own entities"; the reads are indexed and
per-request-scoped (a query counter proves no whole-collection scan); no render
dependency.
"""

from __future__ import annotations

from kgspin_interface.graph_store import (
    MentionIncidence,
    MentionOccurrence,
    SourceSpan,
)

from kgspin_loom.incidence.planning import (
    documents_for_growth,
    incidence_widened_entities,
)
from _fake_store import FakeIncidenceStore


def _inc(doc_id: str, canonical_id: str) -> MentionIncidence:
    return MentionIncidence(
        doc_id=doc_id,
        canonical_id=canonical_id,
        occurrences=(
            MentionOccurrence(
                surface=canonical_id, span=SourceSpan(char_start=0, char_end=1),
                entity_type="ORG",
            ),
        ),
        resolution_universe_fingerprint="fp",
    )


class _CountingStore:
    """Wraps the fake to count calls — proves per-request-scoping (no scan)."""

    def __init__(self, inner: FakeIncidenceStore) -> None:
        self.inner = inner
        self.calls: dict[str, int] = {}

    def __getattr__(self, name):
        attr = getattr(self.inner, name)
        if callable(attr):
            def wrapped(*a, **k):
                self.calls[name] = self.calls.get(name, 0) + 1
                return attr(*a, **k)
            return wrapped
        return attr


def _store() -> FakeIncidenceStore:
    store = FakeIncidenceStore()
    # Graph A's docs d1,d2 mention 'intel' (resolved incidence) + 'amd'.
    store.materialize_incidences("d1", (_inc("d1", "intel"),))
    store.materialize_incidences("d2", (_inc("d2", "amd"),))
    # A different doc d9 mentions 'nvidia' — must NOT leak into A's superset.
    store.materialize_incidences("d9", (_inc("d9", "nvidia"),))
    return store


def test_widened_superset_unions_in_graph_entities_and_incidences():
    store = _store()
    widened = incidence_widened_entities(
        doc_ids={"d1", "d2"}, entity_ids={"acme"}, store=store
    )
    assert widened == frozenset({"acme", "intel", "amd"})


def test_widening_is_request_scoped_no_leak_no_scan():
    store = _CountingStore(_store())
    widened = incidence_widened_entities(
        doc_ids={"d1", "d2"}, entity_ids=set(), store=store
    )
    assert "nvidia" not in widened  # d9 is out of scope
    # exactly ONE indexed read for the whole doc set — N+1-safe, not a scan.
    assert store.calls == {"incidences_by_documents": 1}


def test_documents_for_growth_reads_membership_union_incidence():
    store = FakeIncidenceStore()
    store.add_membership("intel", {"d1"})           # edged (membership)
    store.materialize_incidences("d5", (_inc("d5", "intel"),))  # edgeless mention
    docs = documents_for_growth({"intel"}, store)
    assert docs == frozenset({"d1", "d5"})  # union surfaced for growth


def test_documents_for_growth_is_single_call():
    store = _CountingStore(_store())
    documents_for_growth({"intel", "amd"}, store)
    assert store.calls == {"referencing_documents": 1}


def test_empty_scope_is_empty_superset():
    store = _store()
    assert incidence_widened_entities(set(), set(), store) == frozenset()
