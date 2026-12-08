"""Cached pinned-view resolution.

A world-graph manifest stores only references, so its *view* must be resolved
(:func:`kgspin_loom.engine.assembly.resolve_view`). The rule:
the "as-generated" view is **served from a materialized cached snapshot**, NEVER a
synchronous live re-resolution across N×K source-graphs (which would overload
the store under concurrency and miss the <2s open-latency bar).

* :func:`materialize_snapshot` — resolve once at generation time and write the
  snapshot cache (called when a build completes).
* :func:`open_pinned_view` — the saved-graph OPEN path: read the cache; on a miss
  (snapshot never materialized) resolve once and backfill, so a miss self-heals
  rather than re-resolving on every open.

"Live" re-resolution is an explicit, separate, user-initiated action
(:func:`resolve_live_view`) — it is not the default open path. Drift between the
pinned snapshot and live is computed by the async job in
:mod:`kgspin_loom.jobs.drift_checker`, never on the blocking read.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from kgspin_interface.grow_live import GraphCacheKey

from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.manifest_store import ManifestStore
from kgspin_loom.engine.merge_policy import policy_fingerprint
from kgspin_loom.models.manifest import WorldGraphManifest


@dataclass(frozen=True)
class GraphCachePresence:
    """The answer to a provenance-keyed source-graph existence query (loom API shape).

    Not a cross-repo wire shape (the SHARED contract — the cache KEY — is
    :class:`kgspin_interface.grow_live.GraphCacheKey`); this is loom's response to
    that lookup. ``exists`` is the hit/miss a client checks before fetching;
    ``source_graph_ids`` are the matched atoms, ``entity_count`` the matched rows.
    """

    exists: bool
    code_sha: str
    bundle_version: str
    pipeline_version: str
    source_graph_ids: tuple[str, ...] = ()
    entity_count: int = 0
    queried_locator: str | None = None

    def as_dict(self) -> dict:
        return {
            "exists": self.exists,
            "provenance": {
                "code_sha": self.code_sha,
                "bundle_version": self.bundle_version,
                "pipeline_version": self.pipeline_version,
            },
            "source_graph_ids": list(self.source_graph_ids),
            "entity_count": self.entity_count,
            "queried_locator": self.queried_locator,
        }


def graph_cache_presence(
    client,
    key: GraphCacheKey,
    *,
    source_graph_id: str | None = None,
    canonical_key: str | None = None,
) -> GraphCachePresence:
    """Provenance-keyed source-graph existence query.

    Answers "does a source-graph already exist in the lake for this artifact
    identity?" so a client can SKIP a redundant fetch + extraction. The match gates
    on the full identity triple — ``key`` is a
    :class:`kgspin_interface.grow_live.GraphCacheKey` (which IS the
    ``{code_sha, bundle_version, pipeline_version}`` triple, with its sentinel
    discipline) — AND a locator: a ``source_graph_id`` (the document atom) and/or a
    ``canonical_key`` (an entity the document must carry). At least one locator is
    required (the triple alone is not addressable). This is a pure READ over the
    persisted lake — loom performs no extraction here; the query
    confirms presence, it never produces a graph.

    ``client`` is any object exposing ``query(surql, binds) -> list[dict]`` (the
    real injected store client or a fake). Returns a
    :class:`GraphCachePresence` — ``exists`` is the hit/miss, ``source_graph_ids``
    the matched atoms, ``entity_count`` the matched rows (evidence it is non-empty).
    """
    if not (source_graph_id or canonical_key):
        raise ValueError(
            "graph_cache_presence needs a locator: source_graph_id and/or "
            "canonical_key (the provenance triple alone is not addressable)."
        )
    where = [
        "code_sha = $code_sha",
        "bundle_version = $bundle_version",
        "pipeline_version = $pipeline_version",
    ]
    binds = {
        "code_sha": key.code_sha,
        "bundle_version": key.bundle_version,
        "pipeline_version": key.pipeline_version,
    }
    locator: str | None = None
    if source_graph_id:
        where.append("source_id = $sgid")
        binds["sgid"] = source_graph_id
        locator = source_graph_id
    if canonical_key:
        where.append("canonical_key = $ckey")
        binds["ckey"] = canonical_key
        locator = locator or canonical_key

    sql = "SELECT source_id FROM entity WHERE " + " AND ".join(where) + ";"
    rows = client.query(sql, binds) or []
    sgids = sorted(
        {(r.get("source_id") or "").strip() for r in rows if (r.get("source_id") or "").strip()}
    )
    return GraphCachePresence(
        exists=bool(rows),
        code_sha=key.code_sha,
        bundle_version=key.bundle_version,
        pipeline_version=key.pipeline_version,
        source_graph_ids=tuple(sgids),
        entity_count=len(rows),
        queried_locator=locator,
    )


def _version(manifest: WorldGraphManifest) -> str:
    """The pin version for a manifest's snapshot (the generated-against version)."""
    return manifest.provenance.generated_against_version or ""


def materialize_snapshot(
    index: AssemblyIndex,
    store: ManifestStore,
    manifest: WorldGraphManifest,
    *,
    merge_policy=None,
    include_membership: bool = False,
) -> dict:
    """Resolve the manifest's view ONCE and write it to the snapshot cache.

    Called when a build completes (or is bounded) — the as-generated state is
    frozen here so future opens read the cache. Returns the resolved view.

    ``merge_policy`` is threaded into BOTH the resolution (so the
    persisted snapshot reflects the dialed merge, not an un-merged view) AND the
    snapshot cache key (so each tier caches independently). ``None`` → identity no-op
    + the pre-policy ``(wg_id, version)`` cache key (un-injected callers unchanged).

    ``include_membership`` → :func:`resolve_view`: the persisted
    snapshot carries the per-node membership contract (``source_doc_ids`` +
    ``membership_only``), so a membership-surfaced build persists COMPLETE — a
    membership-only entity survives the snapshot round-trip with its documents.
    Default ``False`` → byte-identical snapshot (the golden/parity guard). A
    build-time property of the as-generated snapshot (like the resolved snap
    state), not a snapshot-cache key: pass the same flag on open so a cache-miss
    backfill re-resolves consistently.
    """
    view = resolve_view(
        index, manifest.source_graph_ids,
        merge_policy=merge_policy, include_membership=include_membership,
    )
    store.save_snapshot(
        manifest.wg_id, _version(manifest), view,
        policy_fingerprint=policy_fingerprint(merge_policy),
    )
    return view


def open_pinned_view(
    index: AssemblyIndex,
    store: ManifestStore,
    manifest: WorldGraphManifest,
    *,
    merge_policy=None,
    include_membership: bool = False,
) -> dict:
    """The saved-graph OPEN path: read the cached as-generated view.

    Returns ``{"source": "cache"|"resolved", "latency_ms": …, "view": {…}}``. A
    cache hit is the fast path (<2s bar); a miss resolves once and backfills the
    cache (self-healing) so the next open is a hit. This function NEVER does a live
    re-resolution as the default — that is :func:`resolve_live_view`, an explicit
    user action.

    ``merge_policy`` selects the tier-specific snapshot on read AND is
    threaded into the cache-miss backfill, so reopening a graph under tier P2 never
    returns the tier-P1 snapshot. ``None`` → the pre-policy key + identity backfill.

    ``include_membership`` → the cache-miss backfill only (a cache
    HIT returns the as-generated snapshot verbatim, whatever flag built it). Pass
    the same flag the build used so a backfill re-resolves consistently.
    """
    started = time.perf_counter()
    cached = store.load_snapshot(
        manifest.wg_id, _version(manifest),
        policy_fingerprint=policy_fingerprint(merge_policy),
    )
    if cached is not None:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return {"source": "cache", "latency_ms": latency_ms, "view": cached.get("view", {})}
    # Cache miss → resolve once + backfill (not a live re-resolution loop).
    view = materialize_snapshot(
        index, store, manifest,
        merge_policy=merge_policy, include_membership=include_membership,
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    return {"source": "resolved", "latency_ms": latency_ms, "view": view}


def resolve_live_view(
    index: AssemblyIndex,
    manifest: WorldGraphManifest,
    *,
    merge_policy=None,
    include_membership: bool = False,
) -> dict:
    """Explicit, user-initiated LIVE re-resolution.

    Re-resolves the manifest's references against the *current* lake state — NOT
    the default open path. The UX exposes this behind a "view live" action and
    pairs it with the drift indicator. ``merge_policy`` → identity no-op
    when ``None``; ``include_membership`` → the same opt-in
    membership emission as the build path, so live-vs-pinned drift is computed
    like-for-like when the deployment surfaces membership.
    """
    return resolve_view(
        index, manifest.source_graph_ids,
        merge_policy=merge_policy, include_membership=include_membership,
    )
