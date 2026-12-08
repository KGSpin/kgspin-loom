"""Self-healing unmerge endpoint.

When a human (or the HITL audit queue) flags a bad merge, :func:`unmerge` does two
things atomically-in-intent:

  1. **Reverses the alias** — restores the entity to its pre-snap identity, with no
     residue: ``canonical_id`` is cleared back to its original (the surface becomes
     its own distinct node again, keyed by ``canonical_key``), the reversible
     ``merge_lineage`` breadcrumb is emptied, and the ``merge_receipt`` is dropped.
     This mirrors ``kgspin_loom.stitch.er.bridge.revert_snaps`` (the same reversible
     contract) but operates on a single live entity row by id.

  2. **Writes the conflicting pair into the negative-master registry** — so the
     system NEVER re-makes this merge. The pair is the master it was wrongly merged
     onto and the entity's own identity, tagged ``manual_correction``. The
     next snap that would re-merge them fails the O(1) anti-alias pre-check.

This is the self-healing loop: a correction is not just undone, it is REMEMBERED.
The function returns a round-trip report (the unmerge signal capture).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kgspin_loom.registries.anti_alias import AntiAliasRegistry


class UnmergeError(ValueError):
    """Raised when an entity cannot be unmerged (not found / not currently merged)."""


@dataclass
class UnmergeResult:
    """The round-trip report :func:`unmerge` returns."""

    entity_id: str
    restored_canonical_id: str | None
    restored_bridge_key: str
    from_canonical_id: str
    anti_alias_row: dict[str, Any] = field(default_factory=dict)
    # Demotion: the incident edges re-derived through the gate after the
    # re-resolve (rel_id, old, new) — empty when no re-deriver was wired / nothing drifted.
    rederived_edges: list[tuple[str, str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "restored_canonical_id": self.restored_canonical_id,
            "restored_bridge_key": self.restored_bridge_key,
            "from_canonical_id": self.from_canonical_id,
            "anti_alias_row": self.anti_alias_row,
            "rederived_edges": [list(c) for c in self.rederived_edges],
        }


def unmerge(
    client,
    entity_id: str,
    *,
    anti_alias: AntiAliasRegistry | None = None,
    reason: str = "human unmerge (false merge)",
    rederive_incident=None,
) -> UnmergeResult:
    """Reverse the merge on ``entity_id`` and record the conflicting pair.

    Restores the entity's pre-snap identity and writes the
    (master ``canonical_id``, entity ``canonical_key``) pair into the anti-alias
    registry as a ``manual_correction``. ``original_canonical_id`` (the id the
    surface carried BEFORE the bad merge, if any) is honoured from the row's
    ``metadata.original_canonical_id`` when present; otherwise the surface restores
    to its own distinct node (``canonical_id = None``), the common false-merge case.

    ``rederive_incident`` is the demotion seam: an
    optional ``Callable[[entity_id], list[(rel_id, old, new)]]`` (wire it to
    :func:`kgspin_loom.gate.projection.rederive_incident_edges`) that re-derives the
    unmerged entity's incident-edge corroboration THROUGH THE GATE — no silent drift.
    The result is recorded on :attr:`UnmergeResult.rederived_edges`.
    """
    row = client.get("entity", entity_id, id_field="entity_id")
    if row is None:
        raise UnmergeError(f"entity {entity_id!r} not found")

    from_cid = (row.get("canonical_id") or "").strip()
    ckey = (row.get("canonical_key") or "").strip()
    if not from_cid:
        raise UnmergeError(
            f"entity {entity_id!r} is not currently merged (no canonical_id to reverse)"
        )
    if from_cid == ckey:
        raise UnmergeError(
            f"entity {entity_id!r} is its own canonical node — nothing to unmerge"
        )

    # the pre-snap identity to restore (own node unless an original id was recorded)
    original = (row.get("metadata") or {}).get("original_canonical_id") or None
    restored_bridge_key = original or ckey

    # 1. reverse the alias — clear the merge, no residue.
    registry = anti_alias if anti_alias is not None else AntiAliasRegistry(client)
    client.query(
        "UPDATE entity SET canonical_id = $cid, merge_lineage = [], merge_receipt = NONE "
        "WHERE entity_id = $eid;",
        {"cid": original, "eid": entity_id},
    )

    # 2. remember the conflict — write the negative-master row (manual_correction).
    aa_row = registry.block(
        from_cid, ckey, reason=reason, source_entity_id=entity_id
    )

    # 3. Demotion: re-derive the entity's incident-edge corroboration through the
    #    gate so the projection cannot silently drift after the re-resolve.
    rederived = list(rederive_incident(entity_id)) if rederive_incident is not None else []

    return UnmergeResult(
        entity_id=entity_id,
        restored_canonical_id=original,
        restored_bridge_key=restored_bridge_key,
        from_canonical_id=from_cid,
        anti_alias_row=aa_row,
        rederived_edges=rederived,
    )
