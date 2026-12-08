"""In-memory fakes for the graph-of-graphs engine tests (ports-and-fakes).

Keeps the unit tests offline + deterministic: an :class:`InMemoryManifestStore`
duck-types the :class:`~kgspin_loom.engine.manifest_store.ManifestStore` public
surface over plain dicts, and :func:`build_index` assembles an
:class:`~kgspin_loom.engine.assembly.AssemblyIndex` from a compact spec so a test
declares a tiny lake without touching SurrealDB.
"""

from __future__ import annotations

from kgspin_interface.graph_store import (
    DocumentReferenceSet,
    EdgeDirection,
    Entity,
    EvidenceProvenance,
    GraphQuery,
    GraphView,
    IncidenceStoreStats,
    NeighborhoodQuery,
    NeighborhoodView,
    Relationship,
    RelationshipDetail,
    SourceSpan,
    TextMatchQuery,
    TextMatchView,
    TrustFilter,
)
from kgspin_interface.provenance import ProvenanceTriple

from kgspin_loom.engine.assembly import AssemblyIndex
from kgspin_loom.models.manifest import WorldGraphManifest


class _FakeClient:
    """Minimal client stub: the only raw query cleanup issues returns no rows."""

    def query(self, surql, binds=None):
        return []


class InMemoryManifestStore:
    """Dict-backed stand-in for ManifestStore (same public methods)."""

    def __init__(self) -> None:
        self.manifests: dict[str, dict] = {}
        self.snapshots: dict[str, dict] = {}
        self.drift: dict[str, dict] = {}
        # cleanup's stale-building detection issues a server-side time query; the
        # fake has no clock, so it reports no stale rows (integration covers that).
        self.client = _FakeClient()

    # -- manifest --
    def save(self, manifest: WorldGraphManifest) -> None:
        self.manifests[manifest.wg_id] = manifest.to_row()

    def load(self, wg_id: str):
        row = self.manifests.get(wg_id)
        return WorldGraphManifest.from_row(row) if row else None

    def list_by_status(self, status: str, *, limit: int = 200):
        return [
            WorldGraphManifest.from_row(r)
            for r in self.manifests.values()
            if r.get("status") == status
        ][:limit]

    def archive(self, wg_ids) -> int:
        ids = list(wg_ids)
        for i in ids:
            if i in self.manifests:
                self.manifests[i]["status"] = "archived"
        return len(ids)

    def delete(self, wg_ids) -> int:
        ids = list(wg_ids)
        for i in ids:
            self.manifests.pop(i, None)
            for sid in [s for s, v in self.snapshots.items() if v.get("wg_id") == i]:
                self.snapshots.pop(sid, None)
        return len(ids)

    # -- snapshot --
    def save_snapshot(
        self, wg_id: str, version: str, view: dict, *, policy_fingerprint: str = ""
    ) -> str:
        from kgspin_loom.engine.manifest_store import snapshot_id_for

        sid = snapshot_id_for(wg_id, version, policy_fingerprint)
        self.snapshots[sid] = {
            "snapshot_id": sid, "wg_id": wg_id,
            "generated_against_version": version or "", "view": view,
            "node_count": len(view.get("nodes", [])),
            "edge_count": len(view.get("edges", [])),
        }
        return sid

    def load_snapshot(self, wg_id: str, version: str, *, policy_fingerprint: str = ""):
        from kgspin_loom.engine.manifest_store import snapshot_id_for

        return self.snapshots.get(snapshot_id_for(wg_id, version, policy_fingerprint))

    def save_drift(self, snapshot_id: str, drift: dict) -> None:
        self.drift[snapshot_id] = drift
        if snapshot_id in self.snapshots:
            self.snapshots[snapshot_id]["drift"] = drift

    def all_snapshots(self, *, limit: int = 500):
        return list(self.snapshots.values())[:limit]


def build_index(source_graphs: dict[str, dict]) -> AssemblyIndex:
    """Assemble an index from a compact spec.

    ``source_graphs`` maps source_graph_id -> {"lens": str, "entities": [
    {"type","surface"[, "master_type","canonical_id"]}], "rels": [
    (subject_surface, predicate, object_surface)]}. Canonical key = TYPE|surface
    (lowercased), matching the live lake's keying.
    """
    ent_rows: list[dict] = []
    rel_rows: list[dict] = []
    for sgid, spec in source_graphs.items():
        lens = spec.get("lens", "")
        for ent in spec.get("entities", []):
            etype = ent["type"].strip().upper()
            surface = ent["surface"]
            ckey = f"{etype}|{surface.strip().lower()}"
            ent_rows.append({
                "entity_id": f"{sgid}::{ckey}",
                "source_id": sgid, "domain": lens,
                "entity_type": etype, "canonical_surface": surface,
                "canonical_key": ckey, "canonical_id": ent.get("canonical_id"),
                "master_type": ent.get("master_type"),
                "corroboration_status": ent.get("corroboration_status", ent.get("verification_status")),
            })
        for i, (subj, pred, obj) in enumerate(spec.get("rels", [])):
            rel_rows.append({
                "rel_id": f"{sgid}::REL::{i}", "source_id": sgid, "domain": lens,
                "predicate": pred,
                "subject_id": f"{_etype_of(spec, subj)}|{subj.strip().lower()}",
                "object_id": f"{_etype_of(spec, obj)}|{obj.strip().lower()}",
                "subject_surface": subj, "object_surface": obj,
                "extraction_class": "deterministic",
            })
    return AssemblyIndex.from_rows(ent_rows, rel_rows)


def _etype_of(spec: dict, surface: str) -> str:
    norm = surface.strip().lower()
    for ent in spec.get("entities", []):
        if ent["surface"].strip().lower() == norm:
            return ent["type"].strip().upper()
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# InMemoryGraphStore — a ports-and-fakes GraphStore
# ---------------------------------------------------------------------------


class InMemoryGraphStore:
    """In-memory stand-in for ``kgspin_interface.graph_store.GraphStore``.

    Satisfies the ``@runtime_checkable`` Protocol structurally (no inheritance):
    ``query`` / ``neighbors`` return a :class:`GraphView` of light edges carrying
    ``source_doc_id`` (the 2c field loom partitions on), while ``get_relationship``
    returns the heavy :class:`RelationshipDetail` with the source sentence/span — so
    a test can assert "an edge resolves to a real source sentence by id" without a
    database. ``query(GraphQuery())`` returns the WHOLE graph in one pass (the
    sanctioned unbounded bulk read), exactly what :meth:`AssemblyIndex.from_store`
    relies on.
    """

    def __init__(
        self,
        entities: list[Entity] | None = None,
        details: list[RelationshipDetail] | None = None,
    ) -> None:
        self._entities: dict[str, Entity] = {e.entity_id: e for e in (entities or [])}
        self._details: dict[str, RelationshipDetail] = {
            d.rel_id: d for d in (details or [])
        }
        # The SEPARATE incidence collection, keyed by doc_id (the
        # delete-and-rewrite-per-doc scope). NEVER co-mingled with ent/rel.
        self._incidences: dict[str, tuple] = {}
        # doc_id -> the distinct artifact-identity triples persisted under it.
        self._doc_scopes: dict[str, dict[tuple[str, str, str], ProvenanceTriple]] = {}
        self._revision = 0

    # -- write path --
    def persist(self, graph_with_provenance) -> None:
        triple = graph_with_provenance.provenance_triple
        key = (triple.code_sha, triple.bundle_version, triple.pipeline_version)
        docs: set[str] = set()
        for e in graph_with_provenance.entities:
            self._entities[e.entity_id] = e
            docs |= set(e.source_doc_ids or ())
        for d in graph_with_provenance.relationships:
            self._details[d.rel_id] = d
            if d.provenance and d.provenance.source_doc_id:
                docs.add(d.provenance.source_doc_id)
        for doc_id in docs:
            self._doc_scopes.setdefault(doc_id, {})[key] = triple

    def kg_scopes_for_document(self, doc_id: str) -> tuple[ProvenanceTriple, ...]:
        # Read half. The fake has no soft-invalidation, so every persisted
        # scope is live; returns the distinct triples, empty when the doc has none.
        return tuple(self._doc_scopes.get(doc_id, {}).values())

    # -- by-id read path --
    def get_entity(self, entity_id: str) -> Entity | None:
        return self._entities.get(entity_id)

    def get_relationship(self, rel_id: str) -> RelationshipDetail | None:
        return self._details.get(rel_id)

    def get_relationship_by_edge(
        self, subject_id: str, predicate: str, object_id: str
    ) -> RelationshipDetail | None:
        for d in self._details.values():
            if (d.subject_id, d.predicate, d.object_id) == (subject_id, predicate, object_id):
                return d
        return None

    # -- traversal / typed query read path --
    def _light(self, d: RelationshipDetail) -> Relationship:
        return Relationship(
            rel_id=d.rel_id,
            subject_id=d.subject_id,
            predicate=d.predicate,
            object_id=d.object_id,
            trusted=d.trusted,
            source_doc_id=d.provenance.source_doc_id if d.provenance else None,
        )

    # -- alias resolution (adapter-side in the real store; faked here) -----
    @staticmethod
    def _norm(s: str) -> str:
        return (s or "").strip().lower()

    def _resolve_surface(self, surface: str) -> set[str]:
        """Resolve a surface to entity-ids by EXACT-after-normalization on the node's
        name + its aliases / kinded alias_entries (mirrors the port's alias table —
        not substring, not fuzzy). Empty when the surface matches no alias."""
        want = self._norm(surface)
        if not want:
            return set()
        out: set[str] = set()
        for e in self._entities.values():
            surfaces = {self._norm(e.name)}
            surfaces.update(self._norm(a) for a in (e.aliases or ()))
            surfaces.update(self._norm(a.surface) for a in (e.alias_entries or ()))
            if want in surfaces:
                out.add(e.entity_id)
        return out

    def _apply_membership(self, ents: dict[str, "Entity"], include: bool) -> dict[str, "Entity"]:
        """Honor the membership contract on the returned entities.

        ``include_membership=True`` ⇒ populate ``Entity.source_doc_ids`` (the per-node
        document-membership SET the adapter would fill); ``False`` (the default light
        read) ⇒ leave it ``None`` so the whole-graph read stays light. Membership is the
        union of the node's stamped membership and the docs of every incident edge — so
        a relationship-LESS (orphan) node still reports the document(s) it belongs to.
        """
        out: dict[str, Entity] = {}
        for eid, e in ents.items():
            if not include:
                out[eid] = e.model_copy(update={"source_doc_ids": None}) if e.source_doc_ids is not None else e
                continue
            docs: set[str] = set(e.source_doc_ids or ())
            for d in self._details.values():
                if (d.subject_id == eid or d.object_id == eid) and d.provenance and d.provenance.source_doc_id:
                    docs.add(d.provenance.source_doc_id)
            out[eid] = e.model_copy(update={"source_doc_ids": frozenset(docs)})
        return out

    def query(self, q: GraphQuery) -> GraphView:
        # Unanchored empty query == the whole graph (the bulk read loom uses).
        details = list(self._details.values())
        ents = dict(self._entities)

        # Anchored when a seed id OR an alias-resolution surface is supplied. An
        # anchored query whose seed set resolves to nothing yields an EMPTY view
        # (the port contract: empty resolution is not "ignore the filter").
        anchored = bool(q.seed_ids) or (q.surface is not None)
        if anchored:
            seeds = set(q.seed_ids) | (
                self._resolve_surface(q.surface) if q.surface else set()
            )
            if not seeds:
                return GraphView(entities=(), relationships=())
            details = [
                d for d in details if d.subject_id in seeds or d.object_id in seeds
            ]
            # entities = the seeds + the neighbours their incident edges reach
            keep_ids = set(seeds)
            for d in details:
                keep_ids.add(d.subject_id)
                keep_ids.add(d.object_id)
            ents = {eid: e for eid, e in ents.items() if eid in keep_ids}

        # typed filters compose on the (possibly anchored) set.
        if q.master_only:
            ents = {eid: e for eid, e in ents.items() if e.master_type}
        if q.master_type is not None:
            ents = {eid: e for eid, e in ents.items() if e.master_type == q.master_type}
        if q.node_types:
            keep_types = set(q.node_types)
            ents = {eid: e for eid, e in ents.items() if e.entity_type in keep_types}

        ents = self._apply_membership(ents, q.include_membership)
        rels = tuple(self._light(d) for d in details)
        return GraphView(entities=tuple(ents.values()), relationships=rels)

    def neighbors(self, node_id: str, hops: int) -> GraphView:
        return self.query(GraphQuery(seed_ids=(node_id,), hops=hops))

    # -- budgeted multi-hop exploration read --
    def _hop_steps(self, d: RelationshipDetail, direction: EdgeDirection) -> tuple:
        """(near, far) pairs for one edge, honoring the frontier-relative direction."""
        if direction is EdgeDirection.OUTGOING:
            return ((d.subject_id, d.object_id),)
        if direction is EdgeDirection.INCOMING:
            return ((d.object_id, d.subject_id),)
        return ((d.subject_id, d.object_id), (d.object_id, d.subject_id))

    def neighborhood_subgraph(self, q: NeighborhoodQuery) -> NeighborhoodView:
        """The remainder-DECLARING exploration read (mirrors the interface's
        reference fake). Anchored by construction: empty seeds ⇒ empty view, never
        a whole-graph scan. Every node not returned is accounted for on exactly one
        axis (beyond-hops vs beyond-budget) and ``complete`` is DERIVED from those
        counts, never asserted — reporting ``complete=True`` on a cut view is the
        contract violation the port names.
        """
        if not q.seed_ids:
            return NeighborhoodView(seed_ids=(), hops_requested=0, hops_traversed=0)

        def passes(d: RelationshipDetail) -> bool:
            if q.exclude_self_loops and d.subject_id == d.object_id:
                return False
            if d.predicate in q.exclude_predicates:
                return False
            if any(d.predicate.startswith(p) for p in q.exclude_predicate_prefixes):
                return False
            return not (q.trust is TrustFilter.TRUSTED_ONLY and not d.trusted)

        edges = [d for d in self._details.values() if passes(d)]
        reached = list(dict.fromkeys(q.seed_ids))
        hops_traversed = 0
        for hop in range(1, q.hops + 1):
            frontier = set(reached)
            grew: list[str] = []
            for d in edges:
                for near, far in self._hop_steps(d, q.direction):
                    if near in frontier and far not in reached and far not in grew:
                        grew.append(far)
            if not grew:
                break
            reached.extend(grew)
            hops_traversed = hop

        # Adjacent-but-further: the honest "N more beyond this view".
        inside = set(reached)
        beyond = {
            far
            for d in edges
            for near, far in self._hop_steps(d, q.direction)
            if near in inside and far not in inside
        }

        # The cut is hop-ordered (seeds first), so it is centre-preserving.
        kept_ids = [i for i in reached[: q.node_budget] if i in self._entities]
        kept = set(kept_ids)
        among = [d for d in edges if d.subject_id in kept and d.object_id in kept]
        shown = among[: q.edge_budget]
        ents = self._apply_membership(
            {i: self._entities[i] for i in kept_ids}, q.include_membership
        )
        return NeighborhoodView(
            entities=tuple(ents.values()),
            relationships=tuple(self._light(d) for d in shown),
            seed_ids=tuple(q.seed_ids),
            hops_requested=q.hops,
            hops_traversed=hops_traversed,
            nodes_beyond_hops=len(beyond),
            nodes_beyond_budget=max(0, len(reached) - q.node_budget),
            edges_beyond_budget=max(0, len(among) - len(shown)),
            complete=(
                not beyond
                and len(reached) <= q.node_budget
                and len(among) <= q.edge_budget
            ),
        )

    # -- free-text filter over the "indexed" text columns --
    def match_text(self, q: TextMatchQuery) -> TextMatchView:
        """The three-GRAIN free-text filter (mirrors the interface's reference fake).

        Name / alias-surface / evidence-sentence hits are reported APART. The
        ``*_matched`` counts are taken over the FULL match set while the id lists are
        bounded by ``limit``, and ``complete`` is derived from the difference — so a
        caller can say "matched 239, anchored on 200" honestly. Empty text ⇒ an empty
        view (anchored by a phrase, never a whole-table scan). ``aliases`` is the
        pinned projection of ``alias_entries``, so matching it covers both spellings.
        """
        text = self._norm(q.text)
        if not text:
            return TextMatchView()

        names = [
            e.entity_id
            for e in self._entities.values()
            if q.match_entity_names and text in self._norm(e.name)
        ]
        aliases = [
            e.entity_id
            for e in self._entities.values()
            if q.match_aliases
            and any(text in self._norm(a) for a in (e.aliases or ()))
        ]
        sentences = [
            d
            for d in self._details.values()
            if q.match_evidence_sentences
            and text
            in self._norm(d.provenance.source_sentence if d.provenance else "")
        ]
        endpoints = list(
            dict.fromkeys(
                [d.subject_id for d in sentences] + [d.object_id for d in sentences]
            )
        )
        return TextMatchView(
            entity_ids=tuple(names[: q.limit]),
            alias_entity_ids=tuple(aliases[: q.limit]),
            relationship_ids=tuple(d.rel_id for d in sentences[: q.limit]),
            relationship_endpoint_ids=tuple(endpoints),
            entities_matched=len(names),
            aliases_matched=len(aliases),
            sentences_matched=len(sentences),
            complete=(
                len(names) <= q.limit
                and len(aliases) <= q.limit
                and len(sentences) <= q.limit
            ),
            index_available=True,
        )

    # -- mention-incidence collection --
    def materialize_incidences(self, doc_id: str, incidences) -> None:
        if incidences:
            self._incidences[doc_id] = tuple(incidences)
        else:
            self._incidences.pop(doc_id, None)
        self._revision += 1

    def incidences_by_documents(self, doc_ids) -> tuple:
        out: list = []
        for d in doc_ids:
            out.extend(self._incidences.get(d, ()))
        return tuple(out)

    def incidences_by_canonical_ids(self, canonical_ids) -> tuple:
        return tuple(
            inc
            for incs in self._incidences.values()
            for inc in incs
            if inc.canonical_id in canonical_ids
        )

    def referencing_documents(self, canonical_ids) -> tuple:
        out: list = []
        for cid in canonical_ids:
            docs: set[str] = set()
            ent = self._entities.get(cid)
            if ent is not None and ent.source_doc_ids:
                docs |= set(ent.source_doc_ids)
            for incs in self._incidences.values():
                for inc in incs:
                    if inc.canonical_id == cid:
                        docs.add(inc.doc_id)
            out.append(DocumentReferenceSet(canonical_id=cid, document_ids=frozenset(docs)))
        return tuple(out)

    def incidence_store_stats(self) -> IncidenceStoreStats:
        docs: set[str] = set()
        for ent in self._entities.values():
            if ent.source_doc_ids:
                docs |= set(ent.source_doc_ids)
        for incs in self._incidences.values():
            for inc in incs:
                docs.add(inc.doc_id)
        return IncidenceStoreStats(
            n_reference_docs=len(docs), store_revision=str(self._revision)
        )


def _entity_id(etype: str, surface: str) -> str:
    """Stable cross-doc entity_id == the canonical_key form (a calling application's
    persist path stitches on canonical_key AS entity_id, so same-surface entities in
    different documents share one mastered id and therefore bridge)."""
    return f"{etype.strip().upper()}|{surface.strip().lower()}"


def build_store(source_docs: dict[str, dict]) -> InMemoryGraphStore:
    """Seed an :class:`InMemoryGraphStore` from a compact per-document spec.

    ``source_docs`` maps ``source_doc_id`` -> ``{"entities": [{"type","surface"}],
    "rels": [(subject_surface, predicate, object_surface, sentence)]}``. Each rel is
    persisted with an :class:`EvidenceProvenance` carrying ``source_doc_id`` and the
    ``sentence`` so the by-id evidence lookup returns a real source sentence. Entity
    ids are the stable cross-doc :func:`_entity_id` form, so a surface shared across
    documents masters to ONE node and bridges.
    """
    entities: dict[str, Entity] = {}
    details: list[RelationshipDetail] = []
    # per-entity document membership: a node → {doc_ids} SET stamped from
    # every doc whose spec lists the entity. A relationship-LESS (orphan) entity listed
    # under a doc's "entities" therefore still carries that document, so the store's
    # include_membership read attributes it and it survives resolve.
    membership: dict[str, set[str]] = {}
    for doc_id, spec in source_docs.items():
        type_of: dict[str, str] = {}
        for ent in spec.get("entities", []):
            etype = ent["type"].strip().upper()
            surface = ent["surface"]
            eid = _entity_id(etype, surface)
            type_of[surface.strip().lower()] = etype
            membership.setdefault(eid, set()).add(doc_id)
            entities.setdefault(
                eid, Entity(entity_id=eid, entity_type=etype, name=surface)
            )
        for i, rel in enumerate(spec.get("rels", [])):
            subj, pred, obj = rel[0], rel[1], rel[2]
            sentence = rel[3] if len(rel) > 3 else f"{subj} {pred} {obj}."
            seid = _entity_id(type_of.get(subj.strip().lower(), "UNKNOWN"), subj)
            oeid = _entity_id(type_of.get(obj.strip().lower(), "UNKNOWN"), obj)
            details.append(
                RelationshipDetail(
                    rel_id=f"{doc_id}::REL::{i}",
                    subject_id=seid,
                    predicate=pred,
                    object_id=oeid,
                    provenance=EvidenceProvenance(
                        source_span=SourceSpan(char_start=0, char_end=len(sentence)),
                        source_sentence=sentence,
                        source_doc_id=doc_id,
                    ),
                )
            )
    stamped = [
        e.model_copy(update={"source_doc_ids": frozenset(membership.get(eid, set()))})
        for eid, e in entities.items()
    ]
    return InMemoryGraphStore(stamped, details)
