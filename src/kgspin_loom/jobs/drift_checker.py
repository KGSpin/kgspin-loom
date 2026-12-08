"""Async drift checker.

Because a manifest stores only references, re-extraction / re-canonicalization
shifts a saved graph's *view*. The "as-generated" pinned snapshot and the "live"
re-resolution can therefore diverge. Drift is computed by **this asynchronous
background job**, not on a blocking read — the drift indicator the UX shows is
this job's last result, stamped onto the snapshot row.

Deployment: this runs as a triggered/scheduled LOCAL job;
in production it belongs on a dedicated worker tier isolated from the API
compute. It never mutates the lake — it only computes the diff and records it.
"""

from __future__ import annotations

from dataclasses import dataclass

from kgspin_loom.engine.assembly import AssemblyIndex
from kgspin_loom.engine.cache import resolve_live_view
from kgspin_loom.engine.manifest_store import ManifestStore


@dataclass
class DriftReport:
    """The diff between a pinned snapshot and the live re-resolution."""

    wg_id: str
    snapshot_id: str
    pinned_nodes: int
    live_nodes: int
    pinned_edges: int
    live_edges: int
    added_nodes: list[str]
    removed_nodes: list[str]
    added_edges: int
    removed_edges: int
    drifted: bool

    def as_dict(self) -> dict:
        return {
            "wg_id": self.wg_id,
            "snapshot_id": self.snapshot_id,
            "pinned_nodes": self.pinned_nodes,
            "live_nodes": self.live_nodes,
            "pinned_edges": self.pinned_edges,
            "live_edges": self.live_edges,
            "added_nodes": self.added_nodes,
            "removed_nodes": self.removed_nodes,
            "added_edges": self.added_edges,
            "removed_edges": self.removed_edges,
            "drifted": self.drifted,
        }


def _edge_key(e: dict) -> tuple:
    return (e.get("from", ""), e.get("predicate", ""), e.get("to", ""))


def compute_drift(
    index: AssemblyIndex, store: ManifestStore, wg_id: str
) -> DriftReport | None:
    """Compute drift for one saved world-graph (pinned snapshot vs live).

    Returns None when the manifest or its snapshot is absent (nothing to diff).
    """
    manifest = store.load(wg_id)
    if manifest is None:
        return None
    version = manifest.provenance.generated_against_version or ""
    snap = store.load_snapshot(wg_id, version)
    if snap is None:
        return None
    pinned = snap.get("view", {}) or {}
    live = resolve_live_view(index, manifest)

    pinned_node_ids = {n["id"] for n in pinned.get("nodes", [])}
    live_node_ids = {n["id"] for n in live.get("nodes", [])}
    added_nodes = sorted(live_node_ids - pinned_node_ids)
    removed_nodes = sorted(pinned_node_ids - live_node_ids)

    pinned_edges = {_edge_key(e) for e in pinned.get("edges", [])}
    live_edges = {_edge_key(e) for e in live.get("edges", [])}
    added_edges = len(live_edges - pinned_edges)
    removed_edges = len(pinned_edges - live_edges)

    drifted = bool(added_nodes or removed_nodes or added_edges or removed_edges)
    from kgspin_loom.engine.manifest_store import snapshot_id_for

    return DriftReport(
        wg_id=wg_id,
        snapshot_id=snapshot_id_for(wg_id, version),
        pinned_nodes=len(pinned_node_ids),
        live_nodes=len(live_node_ids),
        pinned_edges=len(pinned_edges),
        live_edges=len(live_edges),
        added_nodes=added_nodes,
        removed_nodes=removed_nodes,
        added_edges=added_edges,
        removed_edges=removed_edges,
        drifted=drifted,
    )


def run_drift_job(
    index: AssemblyIndex, store: ManifestStore, *, limit: int = 500
) -> dict:
    """Sweep all snapshots, compute drift, and stamp each result (async job).

    Returns a summary ``{checked, drifted, reports}``. The per-snapshot drift is
    persisted via :meth:`ManifestStore.save_drift` so the UX drift indicator reads
    the last computed value, never triggering a live re-resolution itself.
    """
    summary = {"checked": 0, "drifted": 0, "reports": []}
    seen_wg: set[str] = set()
    for snap in store.all_snapshots(limit=limit):
        wg_id = snap.get("wg_id", "")
        if not wg_id or wg_id in seen_wg:
            continue
        seen_wg.add(wg_id)
        report = compute_drift(index, store, wg_id)
        if report is None:
            continue
        summary["checked"] += 1
        if report.drifted:
            summary["drifted"] += 1
        store.save_drift(report.snapshot_id, report.as_dict())
        summary["reports"].append(report.as_dict())
    return summary
