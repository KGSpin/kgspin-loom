"""Retention / cleanup job for world-graphs.

A manifest is cheap, so users spawn many exploratory ("scratch") graphs and some
builds are abandoned mid-stream when a client vanishes. This job prunes them so
the ``world_graph`` table doesn't accumulate dead records. It is conservative on
two axes:

* **Soft-delete, never hard-delete.** Eligible graphs are **archived** (status →
  ``archived``, reversible) — NOT ``DELETE``d. Archived graphs drop out of search
  / listings but are recoverable. The irreversible hard purge lives in an
  explicit operator path (:meth:`ManifestStore.purge_archived`), never here.
* **Staleness has a hard lower bound.** ``stale_building_seconds`` must be
  ≥ :data:`MIN_STALE_BUILDING_SECONDS` (1h) — a ``0`` override that would match
  *every* in-progress build is rejected (``ValueError``). Only ``status=building``
  graphs are time-pruned, and a live build advances ``updated_at`` on every saved
  level, so a genuinely-progressing or resumable build is never archived.
* **Dry-run by default.** ``run_cleanup`` defaults to ``dry_run=True`` (report
  what *would* be archived); an operator must pass ``dry_run=False`` to act.

Deployment: a triggered/scheduled LOCAL job; in production
it belongs on a dedicated worker/cron tier isolated from the API compute.
"""

from __future__ import annotations

from dataclasses import dataclass

from kgspin_loom.engine.manifest_store import ManifestStore
from kgspin_loom.models.manifest import (
    STATUS_ABANDONED,
    STATUS_BUILDING,
    STATUS_SCRATCH,
)

# Default: a `building` graph untouched for 24h is presumed abandoned. Named
# constant, overridable per call — never an inline literal in the query.
DEFAULT_STALE_BUILDING_SECONDS = 24 * 60 * 60
# Hard floor: never time-prune builds younger than 1h, so a `0` env
# override cannot scoop up every live in-progress build.
MIN_STALE_BUILDING_SECONDS = 60 * 60


@dataclass
class CleanupReport:
    scratch_archived: int
    abandoned_archived: int
    stale_building_archived: int
    dry_run: bool

    @property
    def total(self) -> int:
        return self.scratch_archived + self.abandoned_archived + self.stale_building_archived

    def as_dict(self) -> dict:
        return {
            "scratch_archived": self.scratch_archived,
            "abandoned_archived": self.abandoned_archived,
            "stale_building_archived": self.stale_building_archived,
            "total": self.total,
            "dry_run": self.dry_run,
            "soft_delete": True,
        }


def find_stale_building(store: ManifestStore, stale_seconds: int) -> list[str]:
    """wg_ids of `building` manifests not updated within ``stale_seconds``.

    Uses a server-side time filter (``updated_at < time::now() - <dur>``) so the
    staleness test runs in the DB, not by pulling every row into memory. A live
    build advances ``updated_at`` on each saved level, so only genuinely stalled
    builds match.
    """
    rows = store.client.query(
        "SELECT wg_id FROM world_graph "
        "WHERE status = $s AND updated_at < time::now() - $dur;",
        {"s": STATUS_BUILDING, "dur": f"{int(stale_seconds)}s"},
    )
    return [r["wg_id"] for r in rows if r.get("wg_id")]


def run_cleanup(
    store: ManifestStore,
    *,
    stale_building_seconds: int = DEFAULT_STALE_BUILDING_SECONDS,
    dry_run: bool = True,
) -> CleanupReport:
    """Archive (soft-delete) scratch / abandoned / stale-building world-graphs.

    ``dry_run`` (DEFAULT True) reports what *would* be archived without acting —
    the operator must pass ``dry_run=False`` to archive. Eligible graphs are moved
    to ``archived`` (reversible); never hard-deleted here. Saved graphs
    (``complete`` / ``bounded``) are never touched.

    Raises ``ValueError`` if ``stale_building_seconds`` < 1h.
    """
    if stale_building_seconds < MIN_STALE_BUILDING_SECONDS:
        raise ValueError(
            f"stale_building_seconds={stale_building_seconds} is below the hard floor "
            f"of {MIN_STALE_BUILDING_SECONDS}s (1h); refusing to risk archiving live builds."
        )

    scratch = [m.wg_id for m in store.list_by_status(STATUS_SCRATCH)]
    abandoned = [m.wg_id for m in store.list_by_status(STATUS_ABANDONED)]
    stale = find_stale_building(store, stale_building_seconds)

    if not dry_run:
        store.archive(scratch)
        store.archive(abandoned)
        store.archive(stale)

    return CleanupReport(
        scratch_archived=len(scratch),
        abandoned_archived=len(abandoned),
        stale_building_archived=len(stale),
        dry_run=dry_run,
    )
