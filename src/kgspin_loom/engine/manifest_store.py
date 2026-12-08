"""World-graph manifest persistence.

The storage seam between the engine and the ``world_graph`` /
``world_graph_snapshot`` SurrealDB tables. SurrealQL lives HERE (the storage
abstraction), so the engine core (``expansion`` / ``cache``) stays query-pure and
testable against a fake store.

Two responsibilities:

* **Manifest CRUD** — save/load/list :class:`WorldGraphManifest` records. The
  manifest grows incrementally (append ``source_graph_ids`` + advance the
  ``frontier``) so a build is resumable from the persisted state alone.
* **Snapshot CRUD** — store/read the materialized "as-generated" cached view
  so opening a saved world-graph reads the cache, never a
  synchronous live re-resolution.

Every write is idempotent (keyed by ``wg_id`` / ``snapshot_id``), reusing the
client's UPSERT contract; no per-row N+1 reads.
"""

from __future__ import annotations

import hashlib
from typing import Iterable

from kgspin_loom.models.manifest import (
    STATUS_BUILDING,
    WorldGraphManifest,
)


class SourceGraphSwapError(ValueError):
    """Raised when a manifest source-graph SWAP cannot be applied as requested.

    Carries the fail-fast contract for :meth:`ManifestStore.swap_source_graph`:
    an unknown world-graph, or an ``old_source_graph_id`` that is not referenced by
    the target manifest, raises this instead of silently no-op'ing.
    """


def snapshot_id_for(
    wg_id: str, generated_against_version: str, policy_fingerprint: str = ""
) -> str:
    """Stable id for a cached snapshot — re-pin = new row.

    Keyed on ``(wg_id, version)`` and, when supplied, a ``policy_fingerprint`` so a
    graph materialized under one merge tier and a graph materialized under another
    cache INDEPENDENTLY (the tier is a per-request dial; no stale cross-tier
    hit). An EMPTY fingerprint (the no-op / identity / un-injected path) is appended
    as nothing, so the id is byte-identical to the pre-policy ``(wg_id, version)`` key.
    """
    parts = [wg_id, generated_against_version or ""]
    if policy_fingerprint:
        parts.append(policy_fingerprint)
    raw = "|".join(parts)
    return "snap" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class ManifestStore:
    """CRUD over the ``world_graph`` + ``world_graph_snapshot`` tables.

    ``client`` is any object exposing the loom client surface
    (``query`` / ``upsert`` / ``get`` / ``scan``) — the real
    an injected store client or a fake in tests.
    """

    def __init__(self, client) -> None:
        self.client = client

    # -- manifest ----------------------------------------------------------
    def save(self, manifest: WorldGraphManifest) -> None:
        """Persist the manifest. Idempotent — keyed by ``wg_id``.

        Uses ``UPSERT … MERGE`` (not ``CONTENT``) so an UPDATE preserves the
        server-stamped ``created_at`` (a ``CONTENT`` replace would drop it and the
        non-null ``datetime`` DEFAULT is not re-applied on replace); ``updated_at``
        is refreshed server-side each save. The build grows incrementally — each
        save advances ``source_graph_ids`` + the frontier (the resumable contract).
        """
        self.client.query(
            "UPSERT type::record('world_graph', $id) MERGE $r; "
            "UPDATE type::record('world_graph', $id) SET updated_at = time::now();",
            {"id": manifest.wg_id, "r": manifest.to_row()},
        )

    def load(self, wg_id: str) -> WorldGraphManifest | None:
        """Load a manifest by id (None if absent)."""
        row = self.client.get("world_graph", wg_id, id_field="wg_id")
        return WorldGraphManifest.from_row(row) if row else None

    def list_by_status(self, status: str, *, limit: int = 200) -> list[WorldGraphManifest]:
        """All manifests in a lifecycle ``status`` (retention/cleanup uses this)."""
        rows = self.client.query(
            "SELECT * FROM world_graph WHERE status = $s ORDER BY wg_id LIMIT $lim;",
            {"s": status, "lim": int(limit)},
        )
        return [WorldGraphManifest.from_row(r) for r in rows]

    def list_seeds_and_saved(self, *, limit: int = 50) -> list[dict]:
        """The first-screen mix: saved (complete/bounded) world-graphs.

        Returns lean header rows (id, seed, lens, status, source-graph count) — the
        caller's search blends these with seed candidates. Never resolves the graph.
        """
        rows = self.client.query(
            "SELECT wg_id, seed, lens, status, n, k, bounded, "
            "array::len(source_graph_ids) AS source_count "
            "FROM world_graph WHERE status IN ['complete','bounded'] "
            "ORDER BY updated_at DESC LIMIT $lim;",
            {"lim": int(limit)},
        )
        return rows

    def archive(self, wg_ids: Iterable[str]) -> int:
        """Soft-delete: mark manifests ``archived`` (REVERSIBLE). Returns # archived.

        The retention job uses this instead of a hard DELETE — an
        archived graph is excluded from search/listing but recoverable; only an
        explicit operator :meth:`purge_archived` hard-deletes. Snapshots are left
        in place (recoverable with the manifest).
        """
        ids = list(wg_ids)
        if not ids:
            return 0
        self.client.query(
            "UPDATE world_graph SET status = 'archived', archived_at = time::now() "
            "WHERE wg_id IN $ids;",
            {"ids": ids},
        )
        return len(ids)

    def delete(self, wg_ids: Iterable[str]) -> int:
        """HARD-delete manifests (+ cached snapshots) by id — IRREVERSIBLE.

        Not used by the retention job (which soft-archives). Reserved for an
        explicit operator purge (:meth:`purge_archived`) / test isolation.
        """
        ids = list(wg_ids)
        if not ids:
            return 0
        self.client.query(
            "DELETE world_graph WHERE wg_id IN $ids;", {"ids": ids}
        )
        self.client.query(
            "DELETE world_graph_snapshot WHERE wg_id IN $ids;", {"ids": ids}
        )
        return len(ids)

    def purge_archived(self, *, older_than_seconds: int) -> int:
        """Operator-only HARD purge of long-archived graphs (explicit, irreversible).

        Separated from the retention job so the irreversible step is never on the
        automatic path. ``older_than_seconds`` is a server-side time filter on
        ``archived_at``.
        """
        rows = self.client.query(
            "SELECT wg_id FROM world_graph "
            "WHERE status = 'archived' AND archived_at < time::now() - $dur;",
            {"dur": f"{int(older_than_seconds)}s"},
        )
        return self.delete([r["wg_id"] for r in rows if r.get("wg_id")])

    def create(
        self, *, wg_id: str, seed: str, lens: str, n: int, k: int,
        provenance=None, status: str = STATUS_BUILDING,
    ) -> WorldGraphManifest:
        """Create + persist a fresh manifest (the build-start record)."""
        from kgspin_loom.models.manifest import Provenance

        manifest = WorldGraphManifest(
            wg_id=wg_id, seed=seed, lens=lens, n=n, k=k, status=status,
            provenance=provenance or Provenance(lens=lens, n=n, k=k),
        )
        self.save(manifest)
        return manifest

    # -- source-graph swap (pipeline re-extraction supersede) ---------------
    def swap_source_graph(
        self,
        wg_id: str,
        bridge_key: str,
        old_source_graph_id: str,
        new_source_graph_id: str,
    ) -> WorldGraphManifest:
        """Atomically supersede a bridge's source-graph atom in one manifest.

        The supersede op for live pipeline re-extraction. When a
        client re-extracts a bridge's document under a NEW provenance triple, it
        produces a NEW source-graph for a bridge that already has a materialized
        one (the old pipeline's). This op drops ``old_source_graph_id`` from THIS
        world-graph manifest's ``source_graph_ids`` and adds ``new_source_graph_id``,
        so :func:`~kgspin_loom.engine.assembly.resolve_view` over the updated
        manifest composes ONLY the new extraction — no duplicated nodes/edges in the
        view, and no orphan. The OLD source-graph is left in the lake untouched
        (immutable provenance); lake GC of superseded source-graphs is
        a separate, later concern. ``bridge_key`` is the opaque bridge identity the
        re-extraction targeted — carried for provenance/observability; this op
        attaches no domain semantics to it.

        **Atomic**: the full superseded id-list is computed
        in memory BEFORE any write, then persisted in a single row-level
        ``UPSERT … MERGE`` (see :meth:`save`). A failure before the write leaves the
        persisted manifest unchanged; the write itself is all-or-nothing — there is
        no two-step "remove then add" that could leave a torn manifest (old removed,
        new not added).

        **Fail-fast**: an unknown ``wg_id`` or an
        ``old_source_graph_id`` the manifest does not reference raises
        :class:`SourceGraphSwapError` — never a silent no-op.

        Returns the updated, persisted :class:`WorldGraphManifest`.
        """
        manifest = self.load(wg_id)
        if manifest is None:
            raise SourceGraphSwapError(
                f"swap_source_graph: world-graph {wg_id!r} not found"
            )
        if old_source_graph_id not in manifest.source_graph_ids:
            raise SourceGraphSwapError(
                f"swap_source_graph: old source-graph {old_source_graph_id!r} is not "
                f"referenced by world-graph {wg_id!r} (bridge {bridge_key!r}); "
                f"refusing to no-op"
            )
        # Build the COMPLETE superseded id-list before touching persistence: replace
        # old with new in place (order-stable), then de-dup so a new id that the
        # manifest already referenced does not double. This is the whole mutation —
        # the single save() below is the only write.
        seen: set[str] = set()
        new_ids: list[str] = []
        for sgid in manifest.source_graph_ids:
            candidate = new_source_graph_id if sgid == old_source_graph_id else sgid
            if candidate not in seen:
                seen.add(candidate)
                new_ids.append(candidate)
        manifest.source_graph_ids = new_ids
        self.save(manifest)  # single row-atomic UPSERT MERGE — no torn intermediate
        return manifest

    # -- cached snapshot (as-generated view) -------------------------------
    def save_snapshot(
        self,
        wg_id: str,
        generated_against_version: str,
        view: dict,
        *,
        policy_fingerprint: str = "",
    ) -> str:
        """Materialize the as-generated view into the snapshot cache. Idempotent.

        ``policy_fingerprint`` keys the merge tier into the snapshot id so
        distinct tiers cache independently; empty → the pre-policy ``(wg_id, version)``
        key (un-injected callers unchanged).
        """
        sid = snapshot_id_for(wg_id, generated_against_version, policy_fingerprint)
        row = {
            "snapshot_id": sid,
            "wg_id": wg_id,
            "generated_against_version": generated_against_version or "",
            "view": view,
            "node_count": len(view.get("nodes", []) or []),
            "edge_count": len(view.get("edges", []) or []),
        }
        self.client.query(
            "UPSERT type::record('world_graph_snapshot', $id) MERGE $r;",
            {"id": sid, "r": row},
        )
        return sid

    def load_snapshot(
        self,
        wg_id: str,
        generated_against_version: str,
        *,
        policy_fingerprint: str = "",
    ) -> dict | None:
        """Read the cached as-generated view (None on a cache miss).

        ``policy_fingerprint`` selects the tier-specific snapshot; empty →
        the pre-policy ``(wg_id, version)`` key.
        """
        sid = snapshot_id_for(wg_id, generated_against_version, policy_fingerprint)
        return self.client.get("world_graph_snapshot", sid, id_field="snapshot_id")

    def save_drift(self, snapshot_id: str, drift: dict) -> None:
        """Stamp the async drift job's last result onto a snapshot row."""
        self.client.query(
            "UPDATE world_graph_snapshot SET drift = $d, drift_checked_at = time::now() "
            "WHERE snapshot_id = $id;",
            {"d": drift, "id": snapshot_id},
        )

    def all_snapshots(self, *, limit: int = 500) -> list[dict]:
        """Lean snapshot headers (the drift job iterates these)."""
        return self.client.query(
            "SELECT snapshot_id, wg_id, generated_against_version, node_count, edge_count "
            "FROM world_graph_snapshot ORDER BY created_at DESC LIMIT $lim;",
            {"lim": int(limit)},
        )
