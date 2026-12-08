"""Store-backed sectioned search over the resolved store.

Given a query string, return **sectioned** results read entirely THROUGH the
``GraphStore`` port — there is no SurQL/raw-query string anywhere on this path
(a negative assertion in the tests pins that). Two sections ship now:

  * **Master entities** — ``GraphQuery(surface=q, master_only=True)``. The adapter
    resolves ``q`` against its indexed alias table (exact-after-normalization), so a
    ticker/cik/aka surface like ``"jnj"`` lands on the Johnson & Johnson master. This
    is the flagship "Master entities" section (``jnj`` → J&J).
  * **Entities + relationships** — ``GraphQuery(surface=q)`` (no master filter):
    the surrounding resolved subgraph the same surface seeds into.

Deferred seams (spans are not populated yet — noted, not silently dropped):

  * **Saved-graphs** section — a persisted-world-graph match. Later.
  * **Span-BM25 free-text ranking** — needs populated source spans. Later. Until
    then results are id/alias-resolved, not free-text-ranked.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SearchSectionNote:
    """A documented later-section seam (kept visible, never silently dropped)."""

    section: str
    status: str
    note: str

    def to_dict(self) -> dict:
        return {"section": self.section, "status": self.status, "note": self.note}


# The seams search defers (spans not populated / persistence later).
DEFERRED_SECTIONS: tuple[SearchSectionNote, ...] = (
    SearchSectionNote(
        "saved_graphs", "deferred",
        "saved-graph persistence is not implemented",
    ),
    SearchSectionNote(
        "span_bm25", "deferred",
        "span-BM25 free-text ranking needs populated source spans (not yet "
        "materialized); results are alias-resolved, not free-text-ranked",
    ),
)


@dataclass
class SearchResults:
    """Sectioned search results over the resolved store.

    Holds the port DTOs verbatim (``Entity`` / ``Relationship``) — no reshaping, no
    re-resolution. ``deferred`` documents the later sections so the contract is
    honest about what is and is not searched yet.
    """

    query: str
    master_entities: list = field(default_factory=list)        # list[Entity]
    entities: list = field(default_factory=list)               # list[Entity]
    relationships: list = field(default_factory=list)          # list[Relationship]
    deferred: tuple[SearchSectionNote, ...] = DEFERRED_SECTIONS

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "sections": {
                "master_entities": [_entity_dict(e) for e in self.master_entities],
                "entities": [_entity_dict(e) for e in self.entities],
                "relationships": [_rel_dict(r) for r in self.relationships],
            },
            "deferred": [d.to_dict() for d in self.deferred],
            "counts": {
                "master_entities": len(self.master_entities),
                "entities": len(self.entities),
                "relationships": len(self.relationships),
            },
        }


def _entity_dict(e) -> dict:
    return {
        "entity_id": getattr(e, "entity_id", ""),
        "name": getattr(e, "name", ""),
        "entity_type": getattr(e, "entity_type", ""),
        "master_type": getattr(e, "master_type", None),
        "extraction_method": getattr(e, "extraction_method", None),
    }


def _rel_dict(r) -> dict:
    return {
        "rel_id": getattr(r, "rel_id", ""),
        "subject_id": getattr(r, "subject_id", ""),
        "predicate": getattr(r, "predicate", ""),
        "object_id": getattr(r, "object_id", ""),
    }


def sectioned_search(store, query: str) -> SearchResults:
    """Sectioned search over ``store`` for ``query`` — through the port, no SurQL.

    Two live ``GraphStore.query`` calls (typed :class:`GraphQuery` objects only):
    one ``master_only`` master-entity resolution, one open resolution for the
    surrounding ents/rels. Alias resolution (``jnj`` → J&J) is the adapter's job —
    loom passes the surface as a typed query value, never a query string.
    """
    from kgspin_interface.graph_store import GraphQuery

    q = (query or "").strip()
    if not q:
        return SearchResults(query=query or "")

    master_view = store.query(GraphQuery(surface=q, master_only=True))
    ents_rels_view = store.query(GraphQuery(surface=q))

    return SearchResults(
        query=q,
        master_entities=list(getattr(master_view, "entities", ()) or ()),
        entities=list(getattr(ents_rels_view, "entities", ()) or ()),
        relationships=list(getattr(ents_rels_view, "relationships", ()) or ()),
    )
