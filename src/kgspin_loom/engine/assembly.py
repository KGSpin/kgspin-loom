"""Source-graph assembly & atomic keying.

The atom of the graph-of-graphs is a **source-graph**: the KG extracted from one
document, already keyed by source (``edgar10q:NVDA:…``, ``arxiv:2401…``,
``ctgov:NCT…``). This module treats those as *addressable atoms* and builds the
index the bridge-expansion engine traverses.

The load-bearing data structure is the **inverted canonical-entity index**
(``by_canonical_key``: ``canonical_key -> {source_graph_ids}``). Bridges are
*shared canonical entities*, so finding "which other source-graphs bridge to this
one" is a set-membership lookup in that index — O(postings), never an O(N²)
pairwise scan of source-graphs against each other (pre-indexed
lookups / set intersection, no per-item full-structure rescan, no N+1 on the lake).

Dedup is **intrinsic**: a canonical entity is one node that
many source-graphs attach to. :func:`resolve_view` renders it ONCE, recording the
``source_graph_ids`` that reference it — so "NVIDIA ×2" / "H100 ×3" dissolves by
construction, and the dedup count falls straight out of the index.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgspin_loom.corroboration import Corroborator
from kgspin_loom.engine.corroboration_propagation import (
    corroborate_node,
    independent_source_of,
)
from kgspin_loom.engine.holistic_scorer import (
    DEFAULT_EXTRACTION_CONF,
    DEFAULT_SOURCE_PRIOR,
    score_entity,
    score_relationship,
)
from kgspin_loom.relation_direction import (
    DIRECTION_KEY,
    UNDIRECTED,
    canonical_endpoints,
    carry_direction,
    is_undirected,
)

# Bulk-read column lists (kept here so the two queries are the only lake reads —
# no per-source-graph N+1).
# corroboration_status renamed from verification_status:
# the adapter entity table column is now corroboration_status. This SELECT does not
# consume the column today (from_rows reads only the keying/label fields), but the
# name is kept current so the bulk read stays valid against the migrated table.
_ENTITY_COLS = (
    "entity_id, source_id, domain, entity_type, canonical_surface, canonical_key, "
    "canonical_id, master_type, corroboration_status, merge_lineage"
)
_REL_COLS = (
    "rel_id, source_id, domain, predicate, subject_id, object_id, subject_surface, "
    "object_surface, subject_type, object_type, confidence, extraction_class, "
    "extraction_method, direction"
)


# The relationship-row born-authoritative classes — the verified backbone, mirroring
# kgspin_loom.gate.projection.EDGE_BORN_AUTHORITATIVE_CLASSES (kept local so the
# assembly path carries no gate dependency).
_EDGE_BORN_AUTHORITATIVE_CLASSES: frozenset[str] = frozenset({"deterministic", "curated"})


def _edge_corroboration_status(
    from_status: object | None,
    to_status: object | None,
    *,
    born_authoritative: bool = False,
) -> str:
    """The denormalized edge tier: the rank-``min`` of the two endpoint tiers.

    An edge's ``corroboration_status`` is a DENORMALIZED projection
    of its endpoints, not an independent edge-trust claim — ``AUTHORITATIVE`` only when
    the edge is born-authoritative (a verified-backbone ``extraction_class``), else the
    rank-min (the AND-rule: a SIC-peer edge between two ``UNCORROBORATED`` stubs stays
    ``UNCORROBORATED``). Mirrors
    :func:`kgspin_loom.gate.projection.project_edge_corroboration` — kept inline so
    this widely-imported core module carries no gate dependency. ``None ≡
    UNCORROBORATED`` (the fail-safe floor).
    """
    from kgspin_interface.graph_store import CorroborationStatus

    from kgspin_loom.corroboration import coerce_corroboration_status

    if born_authoritative:
        return str(CorroborationStatus.AUTHORITATIVE)
    s = coerce_corroboration_status(from_status) or CorroborationStatus.UNCORROBORATED
    o = coerce_corroboration_status(to_status) or CorroborationStatus.UNCORROBORATED
    return str(s if s.rank <= o.rank else o)


def bridge_key(canonical_id, canonical_key: str) -> str:
    """The seam a source-graph bridges/dedups on.

    Prefer the master ``canonical_id`` (the entity-resolution merge target) when
    present, else fall back to ``canonical_key`` (``TYPE|surface``). Bridging on
    ``canonical_id`` means a shared entity stitches even when two corpora disagree
    on TYPE (``COMPANY|nvidia`` vs ``RESEARCH_LAB|nvidia`` both → master
    ``company:NVDA``), and two keys that merge to one master collapse to one node
    id (no duplicate nodes). With no ER yet (``canonical_id`` null) behaviour is
    unchanged — the key IS ``canonical_key``.
    """
    cid = (canonical_id or "").strip()
    return cid if cid else canonical_key


def _upgrade_born_status(meta: dict, candidate: object | None) -> None:
    """Keep the STRONGEST born corroboration tier seen for a merged node.

    The born tier (the ingest stamp) of a node folded from several rows is the
    rank-max of its rows' born tiers — so a born-``AUTHORITATIVE`` row anywhere in
    the fold makes the merged node born-authoritative (the only AUTHORITATIVE path).
    ``None``/unknown is the floor and never overrides a present tier.
    """
    from kgspin_loom.corroboration import coerce_corroboration_status

    cand = coerce_corroboration_status(candidate)
    if cand is None:
        return
    cur = coerce_corroboration_status(meta.get("born_corroboration_status"))
    if cur is None or cand.rank > cur.rank:
        meta["born_corroboration_status"] = str(cand)


def _store_key_meta(entity_id: str, entity_type: str, surface: str) -> dict:
    """``key_meta`` entry for a store-backed (already-mastered) entity (2c).

    The bridge key IS the ``entity_id`` and there is no folding, so the entry is
    flat: the canonical key, surface and type all derive from the single mastered
    node. Shape matches the row-path entries so :func:`resolve_view` and the
    expansion engine consume both identically.
    """
    return {
        "bridge_key": entity_id,
        "canonical_key": entity_id,
        "entity_type": entity_type,
        "canonical_surface": surface or entity_id,
        "canonical_id": None,
        "master_type": None,
        "born_corroboration_status": None,
        "extraction_method": None,
        "merged_canonical_keys": [entity_id],
        "_folded_representative": False,
    }


@dataclass
class SourceGraph:
    """One document's KG as an addressable atom.

    ``canonical_keys`` is the set of **bridge keys** the document contains
    (``canonical_id`` when an entity is master-resolved, else ``canonical_key`` —
    see :func:`bridge_key`). Set-intersection with another source-graph's keys
    yields the shared-entity bridges. ``entity_ids`` / ``rel_ids`` are the derived
    id-set pointers (kept in the lake; the manifest never flattens them).
    """

    source_graph_id: str
    lens: str
    canonical_keys: frozenset[str] = frozenset()
    entity_ids: tuple[str, ...] = ()
    rel_ids: tuple[str, ...] = ()


@dataclass
class AssemblyIndex:
    """The assembled lake: source-graph atoms + the inverted bridge index.

    Built ONCE per build from two bulk lake reads (or injected rows in tests).
    All expansion lookups are O(1)/O(postings) against the in-memory maps.
    """

    source_graphs: dict[str, SourceGraph] = field(default_factory=dict)
    # inverted index: bridge_key -> source-graph ids that contain it (the bridge map)
    by_canonical_key: dict[str, frozenset[str]] = field(default_factory=dict)
    # bridge_key -> representative entity metadata (type/surface/master/canonical_id)
    key_meta: dict[str, dict] = field(default_factory=dict)
    # canonical_key (TYPE|surface) -> bridge_key, so relationship endpoints (stored
    # in canonical-key form) resolve to the merged node id.
    ckey_to_bkey: dict[str, str] = field(default_factory=dict)
    # entity_id -> row and rel_id -> row, for view-time resolution (no re-query)
    entities: dict[str, dict] = field(default_factory=dict)
    relationships: dict[str, dict] = field(default_factory=dict)
    # KNOWN-BUT-UNMATERIALIZED atoms: a source-graph id the
    # catalog knows bridges here, whose document has NOT been fetched/extracted into
    # the lake yet. It is posted into ``by_canonical_key`` (so the bridge surfaces in
    # the frontier) but is ABSENT from ``source_graphs`` (it has no content). The
    # expansion engine emits a ``needs_fetch`` event for it rather than stitching it
    # (loom never fetches). Value = the expected artifact identity
    # the client should fetch/extract against ({"provenance": {...triple...}}).
    pending_source_graphs: dict[str, dict] = field(default_factory=dict)
    # Edges read from the GraphStore whose ``source_doc_id`` is
    # None belong to NO source-graph atom — they cannot be
    # partitioned or bridged, but :func:`resolve_view` still RENDERS them when both
    # endpoints are present. Kept separate so the source-graph partition stays clean.
    # Populated only by :meth:`from_graph_view`; empty on the legacy row path.
    unkeyed_relationships: dict[str, dict] = field(default_factory=dict)
    # Bridge keys whose extracted surface SNAPPED to a canonical master
    # (read-time snapping on the build/resolve path). bridge_key -> {canonical_id,
    # master_type, snap_method}. The master-snap corroboration signal (the strongest)
    # consumed by :func:`resolve_view`. Populated by the build path
    # (``service.snap_world``); empty otherwise (resolve still emits the born tier +
    # RIS/CCA signals).
    snapped_bridge_keys: dict[str, dict] = field(default_factory=dict)
    # Per-source-document provenance overrides for the RIS/CCA partition
    # (corpus + the syndication-de-dup independent_key / wire_id). Optional — when a
    # sgid is absent the partition is derived from the source_doc_id convention
    # (:func:`kgspin_loom.engine.corroboration_propagation.corpus_of`). A caller may
    # pass richer provenance through ``build_world_graph``.
    source_meta: dict[str, dict] = field(default_factory=dict)
    # The per-entity document-membership
    # SET as read from ``Entity.source_doc_ids`` (entity_id → sorted doc ids).
    # Populated by :meth:`from_graph_view` when the store read carried membership;
    # empty on a light read and on the legacy row path. Recorded on the index so
    # :func:`resolve_view` can EMIT it per node — emission is opt-in
    # (``resolve_view(include_membership=True)``), so merely holding this data
    # never changes a caller's serialized view.
    membership_docs: dict[str, tuple[str, ...]] = field(default_factory=dict)

    # -- construction ------------------------------------------------------
    @classmethod
    def from_rows(cls, entity_rows: list[dict], rel_rows: list[dict]) -> "AssemblyIndex":
        """Assemble the index from raw entity + relationship rows.

        Groups rows by ``source_id`` into source-graphs and builds the inverted
        canonical-key index in a single linear pass over each table. A row with no
        ``source_id`` (legacy/unkeyed) is skipped — it is not an addressable atom.
        """
        idx = cls()
        sg_keys: dict[str, set[str]] = {}
        sg_ents: dict[str, list[str]] = {}
        sg_lens: dict[str, str] = {}
        postings: dict[str, set[str]] = {}

        for r in entity_rows:
            sgid = (r.get("source_id") or "").strip()
            if not sgid:
                continue
            eid = r.get("entity_id", "")
            ckey = (r.get("canonical_key") or "").strip()
            bkey = bridge_key(r.get("canonical_id"), ckey)  # prefer master id
            if eid:
                idx.entities[eid] = r
                sg_ents.setdefault(sgid, []).append(eid)
            # lens = the source-graph's domain (first non-empty wins, stable).
            dom = (r.get("domain") or "").strip()
            if dom and sgid not in sg_lens:
                sg_lens[sgid] = dom
            if bkey:
                if ckey:
                    idx.ckey_to_bkey[ckey] = bkey
                sg_keys.setdefault(sgid, set()).add(bkey)
                postings.setdefault(bkey, set()).add(sgid)
                # A row is "folded" if it was snapped onto this node by cross-type ER
                # (non-empty merge_lineage breadcrumb). The node's representative
                # label should prefer a NON-folded (master) surface — so a merged
                # NVDA node renders "NVIDIA"/COMPANY, not the absorbed RESEARCH_LAB
                # surface.
                folded = bool(r.get("merge_lineage"))
                if bkey not in idx.key_meta:
                    idx.key_meta[bkey] = {
                        "bridge_key": bkey,
                        "canonical_key": ckey,
                        "entity_type": r.get("entity_type", ""),
                        "canonical_surface": r.get("canonical_surface", "") or ckey,
                        "canonical_id": r.get("canonical_id"),
                        "master_type": r.get("master_type"),
                        "born_corroboration_status": r.get("corroboration_status"),
                        "extraction_method": r.get("extraction_method"),
                        "merged_canonical_keys": [ckey] if ckey else [],
                        "_folded_representative": folded,
                    }
                else:
                    meta = idx.key_meta[bkey]
                    # the strongest born tier among merged rows wins (a born-
                    # AUTHORITATIVE row makes the merged node born-authoritative).
                    _upgrade_born_status(meta, r.get("corroboration_status"))
                    if ckey and ckey not in meta["merged_canonical_keys"]:
                        meta["merged_canonical_keys"].append(ckey)
                        # a master row's master_type wins as the representative
                        if r.get("master_type") and not meta.get("master_type"):
                            meta["master_type"] = r.get("master_type")
                    # upgrade the representative label when a NON-folded (master)
                    # surface arrives after a folded one was seen first.
                    if meta.get("_folded_representative") and not folded:
                        meta["canonical_key"] = ckey or meta["canonical_key"]
                        meta["entity_type"] = r.get("entity_type", "") or meta["entity_type"]
                        meta["canonical_surface"] = (
                            r.get("canonical_surface", "") or meta["canonical_surface"]
                        )
                        meta["_folded_representative"] = False

        sg_rels: dict[str, list[str]] = {}
        for r in rel_rows:
            sgid = (r.get("source_id") or "").strip()
            if not sgid:
                continue
            rid = r.get("rel_id", "")
            if rid:
                idx.relationships[rid] = r
                sg_rels.setdefault(sgid, []).append(rid)
            dom = (r.get("domain") or "").strip()
            if dom and sgid not in sg_lens:
                sg_lens[sgid] = dom

        all_sgids = set(sg_keys) | set(sg_ents) | set(sg_rels) | set(sg_lens)
        for sgid in all_sgids:
            idx.source_graphs[sgid] = SourceGraph(
                source_graph_id=sgid,
                lens=sg_lens.get(sgid, ""),
                canonical_keys=frozenset(sg_keys.get(sgid, ())),
                entity_ids=tuple(sorted(sg_ents.get(sgid, ()))),
                rel_ids=tuple(sorted(sg_rels.get(sgid, ()))),
            )
        idx.by_canonical_key = {k: frozenset(v) for k, v in postings.items()}
        return idx

    @classmethod
    def from_client(cls, client) -> "AssemblyIndex":
        """Assemble the index from a live lake in exactly TWO bulk reads.

        One ``SELECT`` over ``entity`` and one over ``relationship`` — no per-
        source-graph N+1. The client is any object exposing
        ``query(surql, binds)``.
        """
        ent_rows = client.query(f"SELECT {_ENTITY_COLS} FROM entity;")
        rel_rows = client.query(f"SELECT {_REL_COLS} FROM relationship;")
        return cls.from_rows(ent_rows, rel_rows)

    @classmethod
    def from_store(cls, store, *, include_membership: bool = True) -> "AssemblyIndex":
        """Assemble the index from the typed ``GraphStore`` port in ONE bulk read.

        loom programs against the DB-agnostic
        :class:`kgspin_interface.graph_store.GraphStore`, never a database. A single
        ``store.query(GraphQuery())`` is the sanctioned *unbounded whole-graph* read
        — the entire node/edge set in one call, no N+1. The
        returned :class:`~kgspin_interface.graph_store.GraphView` is partitioned into
        per-document source-graphs by :meth:`from_graph_view`.

        ``include_membership``: opt into the per-node
        document-membership SET so a relationship-LESS (orphan) entity can be
        attributed to its document(s) and survive resolve. The SET is small per node
        (a node's doc-ids), so the light whole-graph read still holds
        on a ~10k-node store. Default ``True`` — the shipped
        open/stream-path behaviour is unchanged; ``False`` is exactly the earlier
        endpoint-only attribution (``source_doc_ids`` left ``None``).
        """
        from kgspin_interface.graph_store import GraphQuery

        return cls.from_graph_view(
            store.query(GraphQuery(include_membership=include_membership))
        )

    @classmethod
    def from_graph_view(cls, view) -> "AssemblyIndex":
        """Assemble the index from a kgspin-interface ``GraphView``.

        Two binding rules of the interface:

        * **The source-graph atom is the source document.** Edges are partitioned by
          ``relationship.source_doc_id``. An edge with ``source_doc_id is None``
          belongs to NO source-graph: it is recorded in
          :attr:`unkeyed_relationships` (rendered by :func:`resolve_view`, never
          partitioned/bridged).
        * **The bridge key is the ``entity_id``.** Cross-corpus entity *mastering*
          happens upstream of the port, so ``Entity.entity_id`` is
          already the mastered identity. loom does **no** row-level
          ``canonical_id`` / ``canonical_key`` / ``merge_lineage`` folding here
          — two graphs bridge iff they share an ``entity_id``.
        """
        idx = cls()
        # sg_ents / postings are built up over BOTH the entity membership SET (below) and the relationship-endpoint pass — a set, so a node that is both a
        # rel endpoint AND membership-attributed is recorded ONCE
        # (single-surface, no double render).
        sg_ents: dict[str, set[str]] = {}
        sg_rels: dict[str, list[str]] = {}
        postings: dict[str, set[str]] = {}
        # entity metadata (display label / type), keyed by the mastered entity_id,
        # which IS the bridge key (canonical_id None → bridge_key == entity_id).
        for e in view.entities:
            eid = (getattr(e, "entity_id", "") or "").strip()
            if not eid:
                continue
            master_type = getattr(e, "master_type", None)
            # the entity's BORN corroboration tier (the ingest stamp). The ONLY
            # source of AUTHORITATIVE (the over-trust guard); the corroboration
            # propagation never promotes to it. Carried as the bare wire value so the
            # propagation reads it without a storage import.
            born_cs = getattr(e, "corroboration_status", None)
            born_cs_wire = str(born_cs) if born_cs is not None else None
            extraction_method = getattr(e, "extraction_method", None)
            idx.entities[eid] = {
                "entity_id": eid,
                "source_id": "",
                "entity_type": getattr(e, "entity_type", "") or "",
                "canonical_surface": getattr(e, "name", "") or eid,
                "canonical_key": eid,
                "canonical_id": None,
                "master_type": master_type,
                "corroboration_status": born_cs_wire,
                "extraction_method": extraction_method,
                "trusted": getattr(e, "trusted", True),
            }
            meta = _store_key_meta(
                eid, getattr(e, "entity_type", "") or "", getattr(e, "name", "") or eid
            )
            # carry the master-data + born-tier fields onto the render meta so
            # resolve_view emits master_type and the born corroboration tier (the
            # application-facing contract).
            meta["master_type"] = master_type
            meta["born_corroboration_status"] = born_cs_wire
            meta["extraction_method"] = extraction_method
            idx.key_meta[eid] = meta

            # Attribute the entity to EVERY document in its
            # membership SET. This is the SOLE surfacing path for a relationship-LESS
            # (orphan) entity: it was previously discovered ONLY as a rel endpoint
            # (below) and so vanished from resolve when it had no relationship. ``None``
            # ≡ membership not requested/populated (the light read / ``neighbors`` path)
            # → unchanged endpoint-only behaviour; an empty frozenset ≡ requested but no
            # known document (nothing to attribute). Membership-scoped, never a
            # whole-store scan: we read exactly the doc-ids the store bound onto the node.
            membership = getattr(e, "source_doc_ids", None)
            if membership:
                kept_docs: set[str] = set()
                for doc_id in membership:
                    doc_id = (doc_id or "").strip()
                    if not doc_id:
                        continue
                    kept_docs.add(doc_id)
                    sg_ents.setdefault(doc_id, set()).add(eid)
                    postings.setdefault(eid, set()).add(doc_id)
                if kept_docs:
                    # Keep the entity's OWN membership SET
                    # (store-global, not view-scoped) so resolve_view can emit it per
                    # node when the caller opts in (``include_membership=True``).
                    idx.membership_docs[eid] = tuple(sorted(kept_docs))

        for r in view.relationships:
            rid = (getattr(r, "rel_id", "") or "").strip()
            subj = (getattr(r, "subject_id", "") or "").strip()
            obj = (getattr(r, "object_id", "") or "").strip()
            sgid = (getattr(r, "source_doc_id", None) or "").strip()
            row = {
                "rel_id": rid,
                "source_id": sgid,
                "domain": "",
                "predicate": getattr(r, "predicate", "") or "",
                "subject_id": subj,
                "object_id": obj,
                "extraction_class": "",
                "confidence": None,
                "trusted": getattr(r, "trusted", True),
            }
            # Carry an explicit edge direction (absent ⇒ directed, no key).
            carry_direction(row, {DIRECTION_KEY: getattr(r, DIRECTION_KEY, None)})
            if not sgid:
                # No source document → not an atom, not a bridge. Render only.
                if rid:
                    idx.unkeyed_relationships[rid] = row
                continue
            if rid:
                idx.relationships[rid] = row
                sg_rels.setdefault(sgid, []).append(rid)
            for endpoint in (subj, obj):
                if not endpoint:
                    continue
                postings.setdefault(endpoint, set()).add(sgid)
                sg_ents.setdefault(sgid, set()).add(endpoint)
                # an endpoint with no Entity row still gets minimal render meta.
                idx.key_meta.setdefault(endpoint, _store_key_meta(endpoint, "", endpoint))

        for sgid in set(sg_ents) | set(sg_rels):
            ents = sg_ents.get(sgid, set())
            idx.source_graphs[sgid] = SourceGraph(
                source_graph_id=sgid,
                lens="",
                canonical_keys=frozenset(ents),
                entity_ids=tuple(sorted(ents)),
                rel_ids=tuple(sorted(sg_rels.get(sgid, ()))),
            )
        idx.by_canonical_key = {k: frozenset(v) for k, v in postings.items()}
        return idx

    # -- pending (un-materialized) atoms --------------
    def is_materialized(self, source_graph_id: str) -> bool:
        """True if the source-graph's content is loaded (stitchable), not pending."""
        return source_graph_id in self.source_graphs

    def register_pending(
        self,
        source_graph_id: str,
        canonical_key: str,
        *,
        provenance: dict | None = None,
        entity_type: str = "",
        canonical_surface: str = "",
        registry=None,
        component_pair: tuple[int, int] | None = None,
        lens: str = "",
    ) -> None:
        """Register a KNOWN-BUT-UNMATERIALIZED bridge atom (the ``needs_fetch`` seam).

        Posts ``canonical_key -> source_graph_id`` into the inverted bridge index so
        the bridge SURFACES during expansion, while leaving ``source_graphs`` without
        an entry — so the engine classifies the neighbour as a *gap* and emits a
        ``needs_fetch`` instead of stitching an empty atom. ``provenance`` is the
        expected artifact identity (triple) the client fetches/extracts against and
        can later confirm via the graph-cache query. Idempotent.

        Bridging on an already-materialized id is rejected (it is not a gap) so a
        live atom can never be silently demoted to pending.

        ``registry`` (an optional
        :class:`~kgspin_loom.engine.anti_bridge.AntiBridgeRegistry`) refuses to
        re-open a gap already known DEAD under the same ``(component_pair, target,
        lens)`` — ``target`` is ``canonical_key``. ``None`` (the default) skips the
        check entirely, so every existing caller is unaffected. A different ``lens``
        is always free to retry a gap another lens gave up on.
        """
        ckey = (canonical_key or "").strip()
        sgid = (source_graph_id or "").strip()
        if not ckey or not sgid:
            raise ValueError("register_pending requires a canonical_key and a source_graph_id")
        if sgid in self.source_graphs:
            raise ValueError(
                f"source-graph {sgid!r} is already materialized — cannot register it as pending"
            )
        if registry is not None and component_pair is not None and registry.is_dead(
            component_pair, ckey, lens
        ):
            from kgspin_loom.engine.anti_bridge import DeadGapError

            raise DeadGapError(
                f"gap {ckey!r} between components {component_pair} is a known dead end "
                f"under lens {lens!r} — refusing to re-open (a different lens may retry)"
            )
        holders = set(self.by_canonical_key.get(ckey, frozenset()))
        holders.add(sgid)
        self.by_canonical_key[ckey] = frozenset(holders)
        self.key_meta.setdefault(
            ckey,
            {
                "bridge_key": ckey,
                "canonical_key": ckey,
                "entity_type": entity_type,
                "canonical_surface": canonical_surface or ckey,
                "canonical_id": None,
                "master_type": None,
                "merged_canonical_keys": [ckey],
                "_folded_representative": False,
            },
        )
        self.pending_source_graphs[sgid] = {"provenance": provenance or None}

    def pending_provenance(self, source_graph_id: str) -> dict | None:
        """The expected artifact-identity triple registered for a pending atom."""
        rec = self.pending_source_graphs.get(source_graph_id)
        return rec.get("provenance") if rec else None

    # -- bridge lookups (the expansion primitive) --------------------------
    def bridges_for(
        self, source_graph_id: str, *, admits=None, exclude: set[str] | None = None
    ) -> dict[str, set[str]]:
        """Shared-canonical-entity bridges out of ``source_graph_id``.

        Returns ``{canonical_key: {neighbour_source_graph_ids}}`` for every
        canonical key this source-graph shares with at least one OTHER source-
        graph. ``admits(canonical_key, key_meta) -> bool`` (the lens bridge rule)
        filters which keys count as a valid bridge; ``exclude`` drops already-
        expanded keys. O(sum of postings of this graph's keys) — pre-indexed.
        """
        sg = self.source_graphs.get(source_graph_id)
        if sg is None:
            return {}
        exclude = exclude or set()
        out: dict[str, set[str]] = {}
        for ckey in sg.canonical_keys:
            if ckey in exclude:
                continue
            if admits is not None and not admits(ckey, self.key_meta.get(ckey, {})):
                continue
            holders = self.by_canonical_key.get(ckey, frozenset())
            neighbours = {h for h in holders if h != source_graph_id}
            if neighbours:
                out[ckey] = neighbours
        return out

    def document_frequency(self, canonical_key: str) -> int:
        """In how many source-graphs does this canonical key appear (hub size)."""
        return len(self.by_canonical_key.get(canonical_key, ()))

    def seed_source_graphs(self, seed: str) -> list[str]:
        """Resolve a seed surface/key to the source-graph(s) that contain it.

        Accepts a canonical key (``COMPANY|nvidia``), a bare surface (``NVIDIA``,
        matched case-insensitively against canonical surfaces), or a source-graph
        id directly. Returns the matching source-graph ids (order-stable).
        """
        seed = seed.strip()
        if seed in self.source_graphs:
            return [seed]
        # A seed must resolve to MATERIALIZED atoms only — a pending (un-fetched)
        # source-graph is a gap to expand INTO, never a place to start from.
        def _materialized(sgids):
            return [s for s in sgids if s in self.source_graphs]
        # exact bridge-key hit (or a canonical_key that maps to one)
        if seed in self.by_canonical_key:
            return _materialized(sorted(self.by_canonical_key[seed]))
        if seed in self.ckey_to_bkey:
            return _materialized(sorted(self.by_canonical_key.get(self.ckey_to_bkey[seed], ())))
        # bare surface → any bridge key whose surface/key matches
        norm = seed.lower()
        matched_keys = [
            k for k, m in self.key_meta.items()
            if (m.get("canonical_surface") or "").strip().lower() == norm
            or (m.get("canonical_key") or "").split("|", 1)[-1] == norm
            or k.split("|", 1)[-1] == norm
        ]
        sgids: list[str] = []
        seen: set[str] = set()
        for k in matched_keys:
            for sgid in sorted(self.by_canonical_key.get(k, ())):
                if sgid not in seen and sgid in self.source_graphs:
                    seen.add(sgid)
                    sgids.append(sgid)
        return sgids


def resolve_view(
    index: AssemblyIndex,
    source_graph_ids: list[str],
    *,
    merge_policy=None,
    include_membership: bool = False,
) -> dict:
    """Resolve a manifest's ``source_graph_ids`` into the derived render view.

    This is the **view-time resolution**: the manifest stores
    only references; the node/edge id-set is derived here by resolving the
    referenced source-graphs against the (in-memory) lake index. Dedup is
    intrinsic — a canonical entity present in several referenced source-graphs is
    emitted as ONE node carrying the list of ``source_graph_ids`` that reference
    it (``dedup_count`` = how many canonical entities are shared by ≥2 of them).

    Edges are the relationships of the referenced source-graphs, with endpoints
    remapped to canonical-key node ids so a shared entity is one join seam.
    Returns a payload the cache materializes and the caller renders.

    ``merge_policy`` is the OPTIONAL injected
    :class:`~kgspin_loom.engine.merge_policy.MergePolicy`. ``None`` (or an identity
    policy) leaves the view byte-identical to the bridge-key-only behaviour; a real
    policy runs :func:`~kgspin_loom.engine.merge_policy.cluster_view_by_policy` to
    collapse master-anchored equivalence at the dialed tier (with the cannot-link
    veto + the not-single-linkage guard) BEFORE node/edge rendering.

    ``include_membership`` is the
    OPT-IN emission of the per-node document-membership contract. ``True`` adds to
    EVERY rendered node:

    * ``source_doc_ids`` — the entity's own membership SET (sorted; unioned across
      policy-merged members), as read from ``Entity.source_doc_ids``;
    * ``membership_only`` — ``True`` iff NO member of the node participates in any
      relationship row of the lake (its only linkage is doc membership — the
      orphan/member typing; a rel-edge-bearing node is a member, not an orphan);

    and ``membership_only_count`` to ``stats``. Default ``False`` emits NONE of
    these fields — the serialized view is byte-identical whether or not the index
    happens to hold membership data (the golden/parity guard).
    """
    from kgspin_loom.engine.merge_policy import cluster_view_by_policy

    selected = [sgid for sgid in source_graph_ids if sgid in index.source_graphs]
    selected_set = set(selected)

    # nodes: one per canonical key referenced by the selected source-graphs.
    node_sources: dict[str, list[str]] = {}
    for sgid in selected:
        for ckey in index.source_graphs[sgid].canonical_keys:
            node_sources.setdefault(ckey, [])
            if sgid not in node_sources[ckey]:
                node_sources[ckey].append(sgid)

    # Policy-driven clustering pass. Master-anchored equivalence + the
    # non-master normalized-exact rung collapse at the dialed tier (bounded by the
    # cannot-link veto + the not-single-linkage star guard + exact-equality classes).
    # ``cluster`` maps every bridge key to its representative; an identity/None policy is
    # the identity map, so the collapse below is a no-op and the rest of resolve_view is
    # byte-identical (the non-master rung NEVER fires
    # under None/identity/STRICT).
    #
    # ``members_of`` records the cluster members folded onto each representative
    # (evidence-completeness): every contributing surface stays exposed on the merged node,
    # so ``span-count == cluster members`` — NO span dropped on collapse. ``member_refs``
    # keeps each member's OWN pre-collapse source-graph refs so its span is attributable.
    cluster_telemetry: dict = {}
    cluster = cluster_view_by_policy(
        node_sources, index, policy=merge_policy, telemetry=cluster_telemetry
    )
    did_collapse = any(cluster[b] != b for b in cluster)
    member_refs = {b: list(refs) for b, refs in node_sources.items()}
    members_of: dict[str, list[str]] = {}
    if did_collapse:
        collapsed: dict[str, list[str]] = {}
        for bkey, refs in node_sources.items():
            rep_key = cluster[bkey]
            bucket = collapsed.setdefault(rep_key, [])
            for s in refs:
                if s not in bucket:
                    bucket.append(s)
            members_of.setdefault(rep_key, []).append(bkey)
        node_sources = collapsed

    # node id IS the bridge key (== canonical_id when master-resolved, else the
    # canonical_key) — so two keys that merge to one master collapse to one node
    # node_sources is already keyed by bridge key.
    nodes = []
    dedup_count = 0
    corroborated_count = 0
    # bridge_key -> resolved corroboration tier, so edges can carry the
    # denormalized min(endpoints) projection without re-deriving.
    node_status: dict[str, str] = {}
    # bridge_key -> the holistic confidence score:
    # computed ONCE here at the render-once seam and read by the edge composition below
    # (P_endpoints) — never recomputed downstream.
    node_score: dict[str, float] = {}
    for bkey in sorted(node_sources):
        meta = index.key_meta.get(bkey, {})
        refs = sorted(node_sources[bkey])
        if len(refs) >= 2:
            dedup_count += 1
        # Per-node corroboration_status — part of the application-facing contract (a
        # missing tier would leave every node at the lowest display tier). Master-snap is the strongest
        # signal where it exists; RIS/CCA corroborate master-less dimensions; the born
        # tier is the AUTHORITATIVE floor. The promotion can NEVER reach AUTHORITATIVE
        # (enforced in promote_corroboration).
        snap = index.snapped_bridge_keys.get(bkey)
        corr = corroborate_node(
            bkey, refs,
            born_status=meta.get("born_corroboration_status"),
            master_snapped=snap is not None,
            source_meta=index.source_meta,
        )
        if corr.corroborated:
            corroborated_count += 1
        node_status[bkey] = corr.status
        # a master-snap surfaces the master↔extraction bridge: the extracted node
        # carries the master identity it resolved to (loom half of the bridge).
        master_type = meta.get("master_type")
        snapped_canonical_id = None
        if snap is not None:
            master_type = snap.get("master_type") or master_type
            snapped_canonical_id = snap.get("canonical_id")
        # holistic confidence — compute ONCE.
        # Each referencing source document is one existence corroborator at the
        # conservative per-source prior, INDEPENDENCE-keyed so syndicated copies of one
        # wire story collapse to one (no FP-reinforcement). Identity axis only — the
        # snap chain + corroboration + born authority feed it; verification_status does
        # not. NULL factors → conservative (never 1.0).
        ent_corroborators = [
            Corroborator(
                independence_key=independent_source_of(s, index.source_meta),
                p=DEFAULT_SOURCE_PRIOR,
                label=s,
            )
            for s in refs
        ]
        escore = score_entity(
            corroborators=ent_corroborators,
            snap_method=(snap or {}).get("snap_method"),
            snap_confidence=(snap or {}).get("snap_confidence"),
            born_status=meta.get("born_corroboration_status"),
            extraction_method=meta.get("extraction_method"),
        )
        node_score[bkey] = escore.confidence_score
        node = {
            "id": bkey,
            "canonical_key": meta.get("canonical_key", bkey),
            "bridge_key": bkey,
            "label": meta.get("canonical_surface", bkey),
            "node_type": meta.get("entity_type", ""),
            "master_type": master_type,
            # the discrete corroboration tier (the queryable filter) is KEPT; the
            # continuous holistic score is ADDED alongside it (not a replacement).
            "corroboration_status": corr.status,
            "corroboration_signals": corr.signals,
            "independent_sources": corr.independent_sources,
            "corpora": corr.corpora,
            "snapped_canonical_id": snapped_canonical_id,
            "merged_canonical_keys": meta.get("merged_canonical_keys", []),
            "source_graph_ids": refs,
            "shared": len(refs) >= 2,  # rendered once though ≥2 graphs reference it
            "confidence_score": escore.confidence_score,
            "score_factors": escore.factors,
        }
        # Evidence-completeness on a policy-MERGED node. Only emitted when a
        # collapse actually happened (byte-identical no-op path under identity/None).
        # ``member_surfaces`` exposes EVERY contributing surface's span
        # reference (bridge_key + surface + its own source-graph refs): the honesty guard
        # is "asserted span-count == cluster members, NO span dropped". ``merged_canonical_keys``
        # is unioned across members so the merged node exposes all folded canonical keys.
        if did_collapse:
            member_bkeys = sorted(members_of.get(bkey, [bkey]))
            member_surfaces = []
            merged_keys: list[str] = []
            for m in member_bkeys:
                mmeta = index.key_meta.get(m, {})
                member_surfaces.append({
                    "bridge_key": m,
                    "surface": mmeta.get("canonical_surface", m),
                    "entity_type": mmeta.get("entity_type", ""),
                    "source_graph_ids": sorted(member_refs.get(m, [])),
                })
                for ck in mmeta.get("merged_canonical_keys", []):
                    if ck not in merged_keys:
                        merged_keys.append(ck)
            node["member_bridge_keys"] = member_bkeys
            node["member_surfaces"] = member_surfaces
            if merged_keys:
                node["merged_canonical_keys"] = merged_keys
        nodes.append(node)

    # edges: relationships of the selected source-graphs. Endpoints map to the
    # bridge-key node id. A relationship's subject_id/object_id is in canonical-key
    # form (``COMPANY|nvidia``) → resolve via ckey_to_bkey; a pipeline that stores
    # entity_ids instead resolves via the entity row's bridge key. Either way the
    # endpoint lands on the SAME merged node a shared entity rendered once.
    eid_to_bkey = {
        eid: bridge_key(row.get("canonical_id"), (row.get("canonical_key") or "").strip())
        for eid, row in index.entities.items()
    }

    def _bridge_of(raw: str) -> str:
        """Resolve a raw endpoint to its PRE-cluster bridge key (no policy fold)."""
        raw = (raw or "").strip()
        if raw in eid_to_bkey:                 # an entity_id → its bridge key
            return eid_to_bkey[raw]
        return index.ckey_to_bkey.get(raw, raw)  # canonical key → bridge key (or itself)

    def _endpoint(raw: str) -> str:
        # Follow the policy clustering so an edge endpoint lands on the merged
        # node's representative (identity map → unchanged).
        bk = _bridge_of(raw)
        return cluster.get(bk, bk)

    # the set of rendered node ids — the guard for synthetic/unkeyed edges (an edge
    # whose endpoint is not a node in THIS view is dropped, never dangled).
    node_ids = {n["id"] for n in nodes}
    node_by_id = {n["id"]: n for n in nodes}
    # Evidence of an extracted edge whose endpoints fold into the SAME cluster
    # (frm == to only AFTER the policy collapse) would otherwise be dropped WITH its span,
    # violating the "no span dropped" rule for EDGE evidence. Accumulate that evidence
    # per merged node id so it surfaces on the node instead of vanishing. A GENUINE
    # self-loop (endpoints identical BEFORE clustering) is unchanged — dropped as before —
    # so the identity/None no-op path stays byte-identical (this dict stays empty there).
    intra_cluster_folds: dict[str, list[dict]] = {}

    def _edge_score(frm, to, pred, *, corroborators=(), extraction_confidence=None,
                    extraction_method=None):
        """Holistic relationship score for one edge.

        Hard weakest-link cap: ``rel ≤ min(endpoint scores)`` — the endpoints are the
        already-computed per-node holistic scores (compute-once; read here, never
        recomputed). An endpoint absent from this view (a derived/snap edge to a node
        outside the render) scores 0 for that endpoint → the edge is capped at 0, the
        conservative floor.
        """
        return score_relationship(
            endpoint_a_score=node_score.get(frm, 0.0),
            endpoint_b_score=node_score.get(to, 0.0),
            corroborators=corroborators,
            extraction_confidence=extraction_confidence,
            predicate=pred,
            extraction_method=extraction_method,
        )

    # extracted edges — AGGREGATE, don't drop. When N source-graph rows assert the
    # SAME triple (NVIDIA→offers→H100), keeping only the first row would lose the
    # other N−1 rows' evidence at the stitch. So we group rows by ``(frm, pred, to)`` into a ``dict[key→edge]`` and APPEND one evidence
    # entry per asserting ROW. Grouping is O(rows) via the dict — no n². The per-row
    # scalars live in each entry; the top-level scalars are reconciled below (never a
    # first-row pick).
    edges_by_key: dict[tuple, dict] = {}
    for sgid in selected:
        for rid in index.source_graphs[sgid].rel_ids:
            r = index.relationships.get(rid)
            if r is None:
                continue
            frm_bk = _bridge_of(r.get("subject_id", ""))
            to_bk = _bridge_of(r.get("object_id", ""))
            frm = cluster.get(frm_bk, frm_bk)
            to = cluster.get(to_bk, to_bk)
            # node-membership guard (mirrors the unkeyed :867 and snap :918 loops): an
            # extracted edge whose (re-pointed, post-cluster) endpoint is NOT a rendered
            # node of this view is DROPPED AT THE SOURCE — never emitted, then silently
            # client-dropped (worldgraph_core.js:391). ``frm``/``to`` are already resolved
            # through the cluster (entity_id/canonical-key → bridge key → cluster rep),
            # so a legitimately-collapsed endpoint that IS rendered still passes. This
            # makes the emitted edge set client-parity by construction (honest edge_count),
            # matching the two loops below.
            if frm not in node_ids or to not in node_ids:
                continue
            if frm == to:
                # Distinguish a CLUSTER-INDUCED fold (two distinct surfaces the
                # policy merged) from a genuine self-loop (endpoints identical at the
                # source). The former's evidence would be silently dropped; fold it onto
                # the merged node so no span is lost. A genuine self-loop (frm_bk == to_bk)
                # is dropped as before — the identity path is byte-identical.
                if frm_bk != to_bk and frm in node_ids:
                    intra_cluster_folds.setdefault(frm, []).append({
                        "source_graph_id": sgid,
                        "rel_id": rid,
                        "predicate": r.get("predicate", ""),
                        "from_bridge_key": frm_bk,
                        "to_bridge_key": to_bk,
                    })
                continue
            pred = r.get("predicate", "")
            # An UNDIRECTED row keys on its canonical (lo, hi) pair, so
            # the two proposal orders aggregate onto ONE edge (never a second edge). A
            # directed row (no ``direction``) keeps its order — byte-identical.
            undirected = is_undirected(r)
            if undirected:
                frm, to, _ = canonical_endpoints(r, frm, to)
            key = (frm, pred, to)
            # one evidence entry per asserting ROW. ``source_graph_id`` IS the document
            # identity (a source-graph atom == one document, assembly.py:3-6 — so M2: no
            # separate ``source_doc_id``). Spans stay LAZY: only ``rel_id`` is carried,
            # the caller fetches span text by-id via the existing path (no text embedded).
            edge = edges_by_key.get(key)
            entry = {
                "source_graph_id": sgid,
                "rel_id": rid,
                "extraction_class": r.get("extraction_class", "") or "",
                "confidence": r.get("confidence"),
            }
            if edge is None:
                edge = edges_by_key[key] = {
                    "from": frm, "to": to, "predicate": pred,
                    "domain": r.get("domain", ""),
                    "_evidence": [entry],
                }
            else:
                edge["_evidence"].append(entry)
            if undirected:
                edge["_undirected"] = True

    edges = []
    for (frm, pred, to), edge in edges_by_key.items():
        # APPEND-only, deterministic order — sort evidence by (source_graph_id, rel_id) (m2).
        ev = sorted(
            edge["_evidence"],
            key=lambda e: (e["source_graph_id"] or "", e["rel_id"] or ""),
        )
        # evidence_count is the ROW count; corroboration_count is the DOCUMENT count
        # (#distinct source_graph_id). One document asserting the triple in N sentences =
        # N rows but ONE corroboration. Consumers read corroboration_count for the
        # corroboration signal, NEVER evidence_count.
        distinct_sgids = {e["source_graph_id"] for e in ev if e["source_graph_id"]}
        # Born-authoritative iff ANY asserting row qualifies (order-independent
        # rank-max, mirroring the node fold _upgrade_born_status), so trust never depends
        # on iteration order. The denormalized status (min of endpoints) is unaffected
        # by aggregation; only the born-authoritative AUTHORITATIVE path is array-derived.
        born_authoritative = any(
            e["extraction_class"] in _EDGE_BORN_AUTHORITATIVE_CLASSES for e in ev
        )
        # Top-level per-row scalars become DETERMINISTIC representatives of the array (the
        # full per-row set lives in ``evidence``): ``source_graph_id`` = the lexicographically
        # smallest asserting graph (== ev[0] after the sort); ``confidence`` = rank-max (the
        # strongest asserting confidence, None-safe); ``extraction_class`` = a born-
        # authoritative class if any row qualifies, else the representative row's. Trust
        # (corroboration_status) derives from ``born_authoritative``, NOT these reps.
        confidences = [e["confidence"] for e in ev if e["confidence"] is not None]
        rep_xclass = next(
            (e["extraction_class"] for e in ev
             if e["extraction_class"] in _EDGE_BORN_AUTHORITATIVE_CLASSES),
            ev[0]["extraction_class"],
        )
        edge_conf = max(confidences) if confidences else None
        # holistic relationship score — one corroborator per asserting DOCUMENT,
        # independence-keyed so syndicated copies of one claim collapse to one
        # (noisy-OR over independent corroboration), capped at min(endpoint scores).
        rel_corroborators = [
            Corroborator(
                independence_key=independent_source_of(e["source_graph_id"], index.source_meta),
                p=(e["confidence"] if e["confidence"] is not None else DEFAULT_EXTRACTION_CONF),
                label=e["source_graph_id"],
            )
            for e in ev if e["source_graph_id"]
        ]
        rscore = _edge_score(
            frm, to, pred,
            corroborators=rel_corroborators,
            extraction_confidence=edge_conf,
            extraction_method=rep_xclass,
        )
        edges.append({
            "from": frm, "to": to, "predicate": pred,
            "domain": edge["domain"],
            "source_graph_id": ev[0]["source_graph_id"],
            "extraction_class": rep_xclass,
            "confidence": edge_conf,
            "confidence_score": rscore.confidence_score,
            "score_factors": rscore.factors,
            # honest edge provenance: a real extracted relationship from a source
            # document (vs a derived peer edge or a snap identity edge).
            "edge_kind": "extracted",
            # The FULL append-only evidence array: one entry per asserting ROW,
            # sorted by (source_graph_id, rel_id). Spans stay lazy (by-id), not embedded.
            "evidence": ev,
            "evidence_count": len(ev),            # ROW count (NOT corroboration)
            "corroboration_count": len(distinct_sgids),  # DOCUMENT count — THE signal
            # Denormalized projection: min(endpoints), never an
            # independent edge-trust claim.
            "corroboration_status": _edge_corroboration_status(
                node_status.get(frm), node_status.get(to),
                born_authoritative=born_authoritative,
            ),
        })
        if edge.get("_undirected"):
            edges[-1][DIRECTION_KEY] = UNDIRECTED

    # the extracted triple key-set already emitted — the derived/unkeyed (:686) and
    # snap/same_as (:724) loops below suppress any duplicate of an existing extracted
    # triple against it (the dict's key-set REPLACES the old shared
    # ``seen_edges``; cross-kind and intra-kind suppression preserved).
    seen_edges: set[tuple] = set(edges_by_key)

    # Edges with no ``source_doc_id`` belong to no
    # source-graph, so they are not in any ``rel_ids`` above — but we still RENDER them
    # when BOTH endpoints are nodes already in this view (they never formed a bridge or
    # an atom). Empty on the legacy row path, so behaviour there is unchanged.
    if index.unkeyed_relationships:
        for r in index.unkeyed_relationships.values():
            frm = _endpoint(r.get("subject_id", ""))
            to = _endpoint(r.get("object_id", ""))
            if frm not in node_ids or to not in node_ids or frm == to:
                continue
            pred = r.get("predicate", "")
            undirected = is_undirected(r)  # one edge on the canonical pair
            if undirected:
                frm, to, _ = canonical_endpoints(r, frm, to)
            key = (frm, pred, to)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            xclass = r.get("extraction_class", "") or ""
            # a derived (no-source-document) edge carries no corroborating document —
            # its score rests on the endpoint cap + the conservative extraction default.
            rscore = _edge_score(
                frm, to, pred,
                extraction_confidence=r.get("confidence"),
                extraction_method=xclass,
            )
            edges.append({
                "from": frm, "to": to, "predicate": pred,
                "domain": r.get("domain", ""), "source_graph_id": None,
                "extraction_class": xclass,
                "confidence": r.get("confidence"),
                "confidence_score": rscore.confidence_score,
                "score_factors": rscore.factors,
                # a DERIVED edge: no source document (the labeled industry_peer/SIC-peer
                # relationship a calling application emits). Its predicate says
                # exactly what it is; it carries NO source_doc_id and never posted to
                # by_canonical_key (no expansion-bridge, no corroboration inflation).
                # NEVER a fabricated business claim.
                "edge_kind": "derived",
                # A derived edge asserts NO source document: NO ``evidence`` array and
                # ``corroboration_count == 0``, so it can never inflate the corroboration
                # signal. 0 fabrication.
                "corroboration_count": 0,
                "corroboration_status": _edge_corroboration_status(
                    node_status.get(frm), node_status.get(to),
                    born_authoritative=xclass in _EDGE_BORN_AUTHORITATIVE_CLASSES,
                ),
            })
            if undirected:
                edges[-1][DIRECTION_KEY] = UNDIRECTED

    # Snap-edge: a surface that snapped to a master is JOINED to
    # that master with a ``same_as`` IDENTITY edge — so the authoritative master is
    # INSIDE the focus component, not a floating edge-less island. The snap
    # ``canonical_id`` IS the master ``entity_id`` (== its rendered node id), so the
    # edge ``to`` is that node directly (no remap). Guarded by the
    # both-endpoints-are-rendered-nodes check (mirrors unkeyed_relationships): a snap to
    # a master NOT in this view drops cleanly (no dangling edge). Identity, NOT a claim
    # — it never increments dedup_count/stitched_count (those count shared-entity NODES,
    # not edges) and carries no corroboration above min(endpoints).
    for bkey, snap in index.snapped_bridge_keys.items():
        master_id = (snap.get("canonical_id") or "").strip()
        if not master_id or bkey == master_id:
            continue
        if bkey not in node_ids or master_id not in node_ids:
            continue  # master not rendered here → no island to join, no dangling edge
        key = (bkey, "same_as", master_id)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        # an identity (same_as) edge asserts no claim — score it conservatively off the
        # endpoint cap (never a high-confidence fabricated relationship).
        rscore = _edge_score(bkey, master_id, "same_as", extraction_method="identity")
        edges.append({
            "from": bkey, "to": master_id, "predicate": "same_as",
            "domain": "", "source_graph_id": None,
            "extraction_class": "identity", "confidence": None,
            "confidence_score": rscore.confidence_score,
            "score_factors": rscore.factors,
            # identity, not an extracted/derived claim — the snap join.
            "edge_kind": "snap",
            # An identity edge asserts NO source document: NO ``evidence`` array and
            # ``corroboration_count == 0`` (it never inflates corroboration).
            "corroboration_count": 0,
            "corroboration_status": _edge_corroboration_status(
                node_status.get(bkey), node_status.get(master_id),
            ),
        })

    # Surface the folded intra-cluster edge evidence on its merged node so the
    # span survives (deterministic order). Only touches nodes that actually absorbed a
    # collapsed edge; empty under identity/None → node payload byte-identical there.
    intra_cluster_folded = 0
    for node_id, fold_ev in intra_cluster_folds.items():
        node = node_by_id.get(node_id)
        if node is None:
            continue
        ev = sorted(fold_ev, key=lambda e: (e["source_graph_id"] or "", e["rel_id"] or ""))
        node["intra_cluster_evidence"] = ev
        intra_cluster_folded += len(ev)

    # OPT-IN per-node membership
    # emission. Runs ONLY under ``include_membership=True`` so the default payload is
    # byte-identical even when the index holds membership data (the golden/parity
    # guard). Typing is generic (member vs orphan by rel-edge participation) — no
    # domain content. ``membership_only`` is computed over the WHOLE lake's
    # relationship rows (keyed + unkeyed), not just this view's edges: an entity
    # rel-linked in an unselected document is still a member, not an orphan.
    membership_only_count = 0
    if include_membership:
        rel_endpoint_bkeys: set[str] = set()
        for rels in (index.relationships, index.unkeyed_relationships):
            for r in rels.values():
                for raw in (r.get("subject_id", ""), r.get("object_id", "")):
                    raw = (raw or "").strip()
                    if raw:
                        rel_endpoint_bkeys.add(_bridge_of(raw))
        for node in nodes:
            members = members_of.get(node["id"], [node["id"]])
            docs: set[str] = set()
            for m in members:
                docs.update(index.membership_docs.get(m, ()))
            node["source_doc_ids"] = sorted(docs)
            node["membership_only"] = all(m not in rel_endpoint_bkeys for m in members)
            if node["membership_only"]:
                membership_only_count += 1

    edges.sort(key=lambda e: (e["from"], e["predicate"], e["to"]))
    stats = {
        "source_graph_count": len(selected),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "dedup_count": dedup_count,  # canonical entities shared by ≥2 source-graphs
        # honest cross-corpus stitch tally: how many nodes are shared
        # across ≥2 source documents (Sources>0 / stitched>0, by real count).
        "stitched_count": dedup_count,
        # how many nodes the multi-signal propagation corroborated (≥CORROBORATED).
        "corroborated_count": corroborated_count,
        "missing_source_graphs": sorted(set(source_graph_ids) - selected_set),
    }
    # The non-master normalized-exact rung's telemetry (the measurement gate +
    # the cluster-size tripwire). ONLY present when a real policy ran the rung; absent
    # under None/identity/STRICT so the no-op payload is byte-identical.
    if cluster_telemetry:
        stats["cluster_telemetry"] = cluster_telemetry
    # Honest count of extracted-edge spans folded onto a merged node (vs
    # silently dropped). Only present when a collapse actually folded an edge, so the
    # no-op/identity stats payload is byte-identical (mirrors cluster_telemetry).
    if intra_cluster_folded:
        stats["intra_cluster_edges_folded"] = intra_cluster_folded
    # Only present under the opt-in flag (byte-identical default).
    if include_membership:
        stats["membership_only_count"] = membership_only_count
    return {
        "nodes": nodes,
        "edges": edges,
        "stats": stats,
    }
