"""In-process graph-of-graphs engine surface over the typed ``GraphStore`` port.

**loom is an importable library, not an HTTP service.** This module is the engine's
public entry point — what a calling application imports and calls with a resolved
:class:`kgspin_interface.graph_store.GraphStore`. It owns no HTTP, no SSE, no route;
the calling application owns those and wraps :func:`iter_expansion_frames` (the pure expansion
*generator*) in its own ``text/event-stream`` response.

Three surfaces, all store-backed:

* :func:`build_world_graph` — the ``gog_start`` equivalent: assemble the index from
  one bulk ``store.query(GraphQuery())``, expand to the requested N×K, and return the
  resolved render view (nodes/edges/stats) plus the manifest.
* :func:`iter_expansion_frames` — the ``gog_stream`` equivalent: a generator that
  ``yield``\\s one plain-dict frame per expanded level (start → level… →
  done/paused). The caller formats these into SSE; loom never touches the wire.
* :func:`grow_live` — the live-grow path: register a known-but-unmaterialized bridge
  atom (``needs_fetch`` seam) and continue expansion so the new document stitches in
  on resume.

The bridge key is the ``entity_id`` and the source-graph atom is the source document
(``relationship.source_doc_id``) — see :meth:`AssemblyIndex.from_store`.
"""

from __future__ import annotations

import logging
from typing import Iterator

from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.cache import materialize_snapshot
from kgspin_loom.engine.config import GoGConfig
from kgspin_loom.engine.expansion import ExpansionEngine, LevelResult
from kgspin_loom.engine.lenses import ANY_ENTITY_BRIDGE, BridgeRule
from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.readtime import ReadTimeSnapper
from kgspin_loom.models.manifest import (
    STATUS_BOUNDED,
    STATUS_COMPLETE,
    Provenance,
    WorldGraphManifest,
)

logger = logging.getLogger("kgspin_loom.engine.service")


def assemble_index(store, *, include_membership: bool = True) -> AssemblyIndex:
    """Build the :class:`AssemblyIndex` from a ``GraphStore`` in one bulk read.

    Thin alias for :meth:`AssemblyIndex.from_store` so callers import a single
    engine-surface module rather than reaching into ``assembly``.
    ``include_membership`` passes through; the default ``True``
    keeps the shipped open/stream-path attribution unchanged.
    """
    return AssemblyIndex.from_store(store, include_membership=include_membership)


def make_engine(
    index: AssemblyIndex,
    *,
    config: GoGConfig | None = None,
    bridge_rule: BridgeRule | None = None,
    **engine_kwargs,
) -> ExpansionEngine:
    """Construct the :class:`ExpansionEngine` over an assembled index."""
    return ExpansionEngine(
        index,
        config=config or GoGConfig.from_env(),
        bridge_rule=bridge_rule or ANY_ENTITY_BRIDGE,
        **engine_kwargs,
    )


def snap_world(index: AssemblyIndex, snapper: ReadTimeSnapper, *, surface_types=None,
               skip=None) -> dict:
    """Read-time snap EVERY extracted node surface against the master index.

    The breadth fix: snapping must reach the WHOLE graph's surfaces, not just the
    focus entity. Every bridge key in the assembled index is snap-checked against the
    master ``search_terms``/alias index; a surface that matches a master alias
    (e.g. a company surface → its company master) records the
    snap on :attr:`AssemblyIndex.snapped_bridge_keys` — which becomes the master-snap
    corroboration signal AND lets the node inherit the master tier
    (``CORROBORATED``) + ``master_type`` in :func:`resolve_view`.

    Returns the **master↔extraction bridge**:
    ``canonical_id → {extraction source_graph_ids}`` — the source documents whose
    surfaces snapped to that master — so a master focus resolves to its rich
    extraction (the source-graph atoms), not the master-data stub. Snapping is pure
    in-memory over the already-built master index (no per-surface store call).
    """
    bridge: dict[str, set[str]] = {}
    for bkey, meta in index.key_meta.items():
        if bkey in index.snapped_bridge_keys:
            continue
        if skip is not None and skip(bkey, meta):
            continue
        surface = (meta.get("canonical_surface") or "").strip()
        if not surface:
            continue
        ntype = meta.get("entity_type", "") or ""
        if surface_types is not None and ntype not in surface_types:
            continue
        view = snapper.snap(surface, surface_type=ntype)
        if not view.snapped or not view.canonical_id:
            continue
        # A master self-snaps: its own name IS its exact identity key, so it
        # matches ITSELF. That is a self-referential signal — it carries no independent
        # corroboration, yet ``master_snapped=True`` would promote the master to
        # CORROBORATED (and apply the 0.99 same-node haircut to its holistic score). A
        # node whose snapped canonical_id equals its own bridge key contributes nothing;
        # skip recording it. The criterion is deliberately narrow (canonical_id == own
        # bridge key) — masters are born AUTHORITATIVE upstream, so no legitimate
        # corroboration is lost, and an extracted surface snapping to a DIFFERENT master
        # (its real signal) is untouched.
        if view.canonical_id == bkey:
            continue
        index.snapped_bridge_keys[bkey] = {
            "canonical_id": view.canonical_id,
            "master_type": view.canonical_master_type,
            "snap_method": view.snap_method,
            # carried for the holistic scorer's P_snap_chain (fuzzy hop = its
            # similarity).
            "snap_confidence": getattr(view, "snap_confidence", None),
        }
        bridge.setdefault(view.canonical_id, set()).update(
            index.by_canonical_key.get(bkey, frozenset())
        )
    return bridge


def build_world_graph(
    store,
    seed: str,
    lens: str = "",
    *,
    n: int | None = None,
    k: int | None = None,
    config: GoGConfig | None = None,
    bridge_rule: BridgeRule | None = None,
    manifest_store=None,
    salt: str = "",
    provenance: Provenance | None = None,
    snap: bool = True,
    snap_config: SnapConfig | None = None,
    type_policy=None,
    trust_policy=None,
    alias_map: dict[str, str] | None = None,
    source_meta: dict | None = None,
    merge_policy=None,
    include_membership: bool = False,
) -> dict:
    """Full build (``gog_start``): assemble → snap → expand → resolve. Returns a render view.

    Reads the whole graph from ``store`` once, **read-time snaps every extracted
    surface against the master index** (so any company that matches a master
    alias snaps → ``CORROBORATED``, reaching the whole graph not just the focus),
    expands the seed to the requested depth/breadth (clamped to the server ceilings),
    and resolves the manifest's source-graph references into the nodes/edges/stats
    payload the caller renders — each node carrying ``corroboration_status`` (a
    contract field of the render payload). A master focus resolves
    to its rich extraction via the master↔extraction bridge. When a ``manifest_store``
    is supplied the manifest is persisted and the as-generated snapshot is
    materialized into the cache (fast saved-graph open). The return shape::

        {"wg_id", "status", "source_graph_ids", "view": {nodes, edges, stats},
         "levels": [<level frame>, …], "manifest": WorldGraphManifest}

    ``source_meta`` (optional) supplies per-source-document provenance (corpus +
    syndication de-dup keys) for the RIS/CCA partition; absent docs derive it from the
    ``source_doc_id`` convention.

    ``merge_policy`` (optional) is the injected
    :class:`~kgspin_loom.engine.merge_policy.MergePolicy`, threaded into BOTH the
    persisted snapshot (``materialize_snapshot``) AND the returned render view
    (``resolve_view``) so a built graph never returns merged but persists un-merged.
    ``None`` → identity no-op; un-injected callers are byte-for-byte unchanged.

    ``include_membership`` is the
    caller's opt-in for document-membership surfacing, threaded end-to-end:

    * the bulk store read requests the per-node ``Entity.source_doc_ids`` SET, so a
      relationship-LESS (orphan) entity is attributed to its document(s) and
      survives into the graph rather than being dropped;
    * BOTH the returned render view AND the persisted snapshot
      (``materialize_snapshot``) emit the membership contract per node —
      ``source_doc_ids`` + the ``membership_only`` member/orphan typing — so a
      build never returns membership-surfaced but persists orphan-less.

    Default ``False`` — the light read (``GraphQuery()``), endpoint-only
    attribution, and a byte-identical serialized view/snapshot (the golden/parity
    guard). Surfacing is a per-deployment choice the caller makes explicitly.
    """
    from kgspin_interface.graph_store import GraphQuery

    # ONE bulk whole-graph read shared by assembly + the master index (no N+1).
    view = store.query(GraphQuery(include_membership=include_membership))
    index = AssemblyIndex.from_graph_view(view)
    if source_meta:
        index.source_meta = dict(source_meta)

    seed_extraction_graphs: set[str] = set()
    if snap:
        # ``alias_map``: the deployment's alias-kind →
        # exact-key-type table, threaded to candidate-gen so registry kinds stay
        # live exact keys on the read-time snap path without loom naming them.
        # Falls back to the injected MergePolicy's table (the documented seam).
        effective_alias_map = alias_map
        if effective_alias_map is None and merge_policy is not None:
            effective_alias_map = dict(merge_policy.alias_kind_to_key_type)
        snapper = ReadTimeSnapper.from_view(
            view, config=snap_config or SnapConfig(),
            type_policy=type_policy, trust_policy=trust_policy,
            alias_map=effective_alias_map,
        )
        bridge = snap_world(index, snapper)
        # master↔extraction bridge: if the seed surface itself snaps to a master, the
        # rich extraction is the source-graphs whose surfaces snapped to that master.
        seed_snap = snapper.snap(seed, surface_type="")
        if seed_snap.snapped and seed_snap.canonical_id:
            seed_extraction_graphs |= bridge.get(seed_snap.canonical_id, set())

    engine = make_engine(index, config=config, bridge_rule=bridge_rule)
    manifest = engine.start(seed, lens, n=n, k=k, salt=salt, provenance=provenance)
    # fold the master↔extraction bridge into the seed set so a master-data-stub focus
    # opens onto its rich extraction graphs (then expansion stitches outward).
    bridge_seeds = sorted(seed_extraction_graphs - set(manifest.source_graph_ids))
    if bridge_seeds:
        manifest.add_source_graphs(bridge_seeds)
        expanded: set[str] = set(manifest.frontier.expanded_keys)
        for sgid in bridge_seeds:
            for bkey in index.bridges_for(sgid, admits=engine.bridge_rule.admits, exclude=expanded):
                manifest.frontier.unexpanded_bridges.append(
                    engine._frontier_entry(bkey, 1, sgid)
                )
    levels = engine.expand(manifest)
    if manifest_store is not None:
        manifest_store.save(manifest)
        materialize_snapshot(
            index, manifest_store, manifest,
            merge_policy=merge_policy, include_membership=include_membership,
        )
    view_out = resolve_view(
        index, manifest.source_graph_ids,
        merge_policy=merge_policy, include_membership=include_membership,
    )
    return {
        "wg_id": manifest.wg_id,
        "status": manifest.status,
        "bounded": manifest.bounded,
        "bounded_reason": manifest.bounded_reason,
        "source_graph_ids": list(manifest.source_graph_ids),
        "view": view_out,
        "levels": [lr.to_event() for lr in levels],
        "manifest": manifest,
    }


def iter_expansion_frames(
    engine: ExpansionEngine,
    manifest: WorldGraphManifest,
    *,
    manifest_store=None,
    additional_levels: int | None = None,
) -> Iterator[dict]:
    """The expansion GENERATOR (``gog_stream``): yield one frame per level.

    Pure Python generator — **no SSE, no HTTP**. It yields plain
    dicts: a ``start`` frame, one :meth:`LevelResult.to_event` ``level`` frame per
    expanded level, and a terminal ``done`` or ``paused`` frame. The caller wraps
    this in ``text/event-stream``. When ``manifest_store`` is given, the (mutated)
    manifest is persisted after every level — that is the resumability contract:
    any worker resumes by re-loading the frontier.

    ``additional_levels`` drives "expand one more level" (N+1) by raising the target
    depth past the manifest's stored N.
    """
    target_n = engine.config.clamp_n(manifest.n)
    if additional_levels is not None:
        target_n = min(
            engine.config.max_n,
            manifest.frontier.depth_reached + int(additional_levels),
        )
    manifest.n = target_n

    yield {
        "type": "start",
        "wg_id": manifest.wg_id,
        "seed": manifest.seed,
        "lens": manifest.lens,
        "n": target_n,
        "k": manifest.k,
        "source_graph_ids": list(manifest.source_graph_ids),
        "depth_reached": manifest.frontier.depth_reached,
    }

    while not manifest.frontier.is_empty():
        next_level = min(b["depth"] for b in manifest.frontier.unexpanded_bridges)
        if next_level > target_n:
            break
        res: LevelResult = engine.expand_level(manifest)
        if manifest_store is not None:
            manifest_store.save(manifest)  # persist frontier → resumable
        yield res.to_event()
        if res.bounded:
            break
        if res.paused:
            yield {
                "type": "paused",
                "wg_id": manifest.wg_id,
                "depth_reached": manifest.frontier.depth_reached,
                "needs_fetch_count": len(res.needs_fetch),
                "needs_fetch": res.needs_fetch,
                "resumable": True,
            }
            return

    # Frontier drained / target depth reached within bounds → terminal complete
    # (mirrors ExpansionEngine.expand + the SSE stream; a bounded build keeps its
    # bounded status). A paused build returns above without stamping a terminal state.
    if manifest.status != STATUS_BOUNDED:
        manifest.status = STATUS_COMPLETE
    if manifest_store is not None:
        manifest_store.save(manifest)
    yield {
        "type": "done",
        "wg_id": manifest.wg_id,
        "status": manifest.status,
        "bounded": manifest.bounded,
        "bounded_reason": manifest.bounded_reason,
        "source_graph_ids": list(manifest.source_graph_ids),
        "source_graph_count": len(manifest.source_graph_ids),
        "depth_reached": manifest.frontier.depth_reached,
    }


def grow_live(
    engine: ExpansionEngine,
    manifest: WorldGraphManifest,
    *,
    source_graph_id: str,
    canonical_key: str,
    provenance: dict | None = None,
    entity_type: str = "",
    canonical_surface: str = "",
    manifest_store=None,
) -> LevelResult:
    """Live-grow: register a known-but-unmaterialized bridge atom, then expand one level.

    The ``needs_fetch`` seam: the catalog knows a bridge leads to
    a document not yet in the store. Registering it posts the bridge into the frontier
    so expansion surfaces a ``needs_fetch`` for it (loom never fetches).
    Once the caller fetches + persists that document and the index is
    re-assembled from the store, the same frontier resumes and stitches it.
    """
    engine.index.register_pending(
        source_graph_id,
        canonical_key,
        provenance=provenance,
        entity_type=entity_type,
        canonical_surface=canonical_surface,
    )
    # Re-seed the frontier for the newly opened bridge: any materialized source-graph
    # already in this manifest that holds ``canonical_key`` now has a frontier entry
    # pointing at the freshly registered gap, so the next ``expand_level`` surfaces the
    # ``needs_fetch`` for it. Without this re-seed a gap revealed AFTER ``start`` (the
    # whole point of live-grow) would never enter the queue.
    #
    # The frontier extends from the graph's OWN entities, not only pre-registered
    # bridges. A caller may select a high-degree entity ALREADY in the graph (incl. one
    # the initial build already expanded) and re-seeds grow against it. A freshly
    # registered pending atom is a genuinely NEW gap, so the key must be re-processed
    # even if previously expanded: we drop it from ``expanded`` so ``expand_level``
    # reprocesses + DEFERS it (the gap stays unexpanded until its atom materializes —
    # the no-loop contract holds; loom still never fetches, it only emits needs_fetch).
    expanded = set(manifest.frontier.expanded_keys)
    existing = {
        (b["canonical_key"], b["from_source_graph_id"])
        for b in manifest.frontier.unexpanded_bridges
    }
    depth = manifest.frontier.depth_reached + 1
    reseeded = False
    for sgid in manifest.source_graph_ids:
        sg = engine.index.source_graphs.get(sgid)
        if sg and canonical_key in sg.canonical_keys and (canonical_key, sgid) not in existing:
            manifest.frontier.unexpanded_bridges.append(
                engine._frontier_entry(canonical_key, depth, sgid)
            )
            reseeded = True
    if reseeded and canonical_key in expanded:
        expanded.discard(canonical_key)
        manifest.frontier.expanded_keys = sorted(expanded)
    result = engine.expand_level(manifest)
    if manifest_store is not None:
        manifest_store.save(manifest)
    return result
