"""Feed cross-type master ids into the bridge/dedup seam.

The GoG assembly index already bridges and dedups on
:func:`kgspin_loom.engine.assembly.bridge_key`, which PREFERS the master
``canonical_id`` over the ``TYPE|surface`` ``canonical_key``. So the seam was always ready for cross-type masters — what was missing is
anything that ASSIGNS one shared ``canonical_id`` to surfaces that disagree on
TYPE. That is what the cross-type snapper produces; this module is the thin glue
that stamps those snapped ids onto the lake entity rows so the seam consumes them,
and the reverse stamp that the HITL undo replays.

``apply_snaps`` is a propose/measure transform over in-memory rows (pure, testable
offline) PLUS the SurrealQL the gated live write would issue — it does not itself open
a connection. A gated caller drives the actual write.
"""

from __future__ import annotations

from typing import Iterable

# Re-export the seam so callers import the cross-type entry point from one place;
# the bridge key itself is unchanged (already master-id-first).
from kgspin_loom.engine.assembly import bridge_key  # noqa: F401
from kgspin_loom.stitch.er.snapper import CrossTypeSnap

__all__ = ["bridge_key", "apply_snaps", "revert_snaps",
           "snap_update_statements", "snap_revert_statements"]


def _index_snaps(snaps: Iterable[CrossTypeSnap]) -> dict[tuple[str, str], CrossTypeSnap]:
    """Index snaps by (surface, normalized surface_type) for O(1) row matching."""
    return {(s.surface, s.surface_type.strip().upper()): s for s in snaps}


def apply_snaps(rows: list[dict], snaps: Iterable[CrossTypeSnap]) -> list[dict]:
    """Return ``rows`` with the snapped ``canonical_id`` stamped on matching rows.

    Pure: produces NEW row dicts (does not mutate inputs). A row matches a snap by
    its ``(canonical_surface|key-suffix, entity_type)`` pair. After this, every
    surface of a cross-type merge carries the SAME ``canonical_id`` → ``bridge_key``
    collapses them to one node, so a corpus that only knew the ``RESEARCH_LAB``
    surface bridges into the org master's graph.
    """
    by_key = _index_snaps(snaps)
    out: list[dict] = []
    for r in rows:
        surface = (r.get("canonical_surface") or "").strip() or (
            r.get("canonical_key") or ""
        ).split("|", 1)[-1]
        key = (surface, (r.get("entity_type") or "").strip().upper())
        snap = by_key.get(key)
        if snap is not None and not (r.get("canonical_id") or "").strip():
            nr = dict(r)
            nr["canonical_id"] = snap.canonical_id
            # reversible breadcrumb in the merge_lineage field (mirrors the
            # live write) — its own canonical_key marks the row as cross-type-folded.
            nr["merge_lineage"] = [(r.get("canonical_key") or "").strip()
                                   or snap.lineage.restored_bridge_key]
            nr["_cross_type_snapped"] = True  # provenance marker (reversible)
            out.append(nr)
        else:
            out.append(dict(r))
    return out


def revert_snaps(rows: list[dict], snaps: Iterable[CrossTypeSnap]) -> list[dict]:
    """Inverse of :func:`apply_snaps` — restore each snap's ORIGINAL canonical_id.

    Uses each snap's reversible :class:`MergeLineage`, so a flagged false merge
    leaves the row in its exact pre-snap state (``canonical_id`` cleared to ``None``
    when the surface had never resolved → it becomes its own distinct node again).
    """
    by_key = _index_snaps(snaps)
    out: list[dict] = []
    for r in rows:
        surface = (r.get("canonical_surface") or "").strip() or (
            r.get("canonical_key") or ""
        ).split("|", 1)[-1]
        key = (surface, (r.get("entity_type") or "").strip().upper())
        snap = by_key.get(key)
        if snap is not None and r.get("_cross_type_snapped"):
            nr = dict(r)
            nr["canonical_id"] = snap.lineage.restored_canonical_id
            nr["merge_lineage"] = []
            nr.pop("_cross_type_snapped", None)
            out.append(nr)
        else:
            out.append(dict(r))
    return out


def _snap_ckey(s: CrossTypeSnap) -> str:
    """The lake ``canonical_key`` (``TYPE|surface``) a snap's rows are keyed by."""
    return (f"{s.surface_type.strip().upper()}|"
            f"{s.lineage.restored_bridge_key.split('|', 1)[-1]}")


def snap_update_statements(snaps: Iterable[CrossTypeSnap]) -> list[tuple[str, dict]]:
    """The SurrealQL UPDATE statements a gated write would issue (one per snap).

    Stamps the master ``canonical_id`` AND the reversible breadcrumb into the
    existing ``merge_lineage`` field (``array<string>``). Idempotent: the
    ``canonical_id IS NONE`` guard means re-runs are no-ops. Returned, not executed —
    the caller owns the actual mutation (and its dry-run gate).
    """
    stmts: list[tuple[str, dict]] = []
    for s in snaps:
        ckey = _snap_ckey(s)
        stmts.append((
            "UPDATE entity SET canonical_id = $cid, merge_lineage = $ml "
            "WHERE canonical_key = $ckey AND (canonical_id IS NONE OR canonical_id = '');",
            {"cid": s.canonical_id, "ml": [ckey], "ckey": ckey},
        ))
    return stmts


def snap_revert_statements(snaps: Iterable[CrossTypeSnap]) -> list[tuple[str, dict]]:
    """Symmetric live-revert SurrealQL — the exact inverse of the apply.

    Restores each snap's rows to their pre-snap state (clears ``canonical_id`` and
    empties the ``merge_lineage`` breadcrumb). Targeted by ``canonical_key`` AND the
    breadcrumb so it only touches rows THIS snap set — never a legitimately-populated
    ``merge_lineage`` row.
    """
    stmts: list[tuple[str, dict]] = []
    for s in snaps:
        ckey = _snap_ckey(s)
        stmts.append((
            "UPDATE entity SET canonical_id = NONE, merge_lineage = [] "
            "WHERE canonical_key = $ckey AND merge_lineage = $ml;",
            {"ckey": ckey, "ml": [ckey]},
        ))
    return stmts
