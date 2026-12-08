"""Retention / cleanup job (soft-delete, floors, dry-run)."""

from __future__ import annotations

import pytest
from gog_fakes import InMemoryManifestStore

from kgspin_loom.jobs.cleanup import MIN_STALE_BUILDING_SECONDS, run_cleanup
from kgspin_loom.models.manifest import (
    STATUS_ABANDONED,
    STATUS_ARCHIVED,
    STATUS_BUILDING,
    STATUS_COMPLETE,
    STATUS_SCRATCH,
    WorldGraphManifest,
)


def _store_with(*statuses):
    store = InMemoryManifestStore()
    for i, st in enumerate(statuses):
        m = WorldGraphManifest(wg_id=f"wg{i}", seed="s", lens="l", status=st)
        store.save(m)
    return store


def test_cleanup_soft_archives_scratch_and_abandoned_only():
    store = _store_with(STATUS_SCRATCH, STATUS_ABANDONED, STATUS_COMPLETE, STATUS_BUILDING)
    report = run_cleanup(store, dry_run=False)  # building has no stale match in the fake
    assert report.scratch_archived == 1
    assert report.abandoned_archived == 1
    statuses = {r["status"] for r in store.manifests.values()}
    # soft-delete: scratch/abandoned become 'archived' (still present, reversible)
    assert STATUS_ARCHIVED in statuses
    assert STATUS_SCRATCH not in statuses
    assert STATUS_ABANDONED not in statuses
    # saved graphs are never touched; nothing was hard-deleted
    assert STATUS_COMPLETE in statuses
    assert len(store.manifests) == 4


def test_dry_run_is_the_default_and_does_not_act():
    store = _store_with(STATUS_SCRATCH, STATUS_SCRATCH, STATUS_COMPLETE)
    report = run_cleanup(store)  # default dry_run=True
    assert report.dry_run is True
    assert report.scratch_archived == 2
    # nothing changed — still scratch
    assert {r["status"] for r in store.manifests.values()} == {STATUS_SCRATCH, STATUS_COMPLETE}


def test_stale_floor_rejects_sub_hour_override():
    store = _store_with(STATUS_SCRATCH)
    with pytest.raises(ValueError):
        run_cleanup(store, stale_building_seconds=0, dry_run=False)
    with pytest.raises(ValueError):
        run_cleanup(store, stale_building_seconds=MIN_STALE_BUILDING_SECONDS - 1)


def test_cleanup_total_is_the_sum():
    store = _store_with(STATUS_SCRATCH, STATUS_ABANDONED)
    report = run_cleanup(store, dry_run=False)
    assert report.total == 2
    assert report.as_dict()["soft_delete"] is True
