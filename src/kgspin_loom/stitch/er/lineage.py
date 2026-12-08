"""Reversible merge lineage for cross-type snaps.

A cross-type snap is a destructive-looking act: ``RESEARCH_LAB|nvidia`` stops being
its own node and is absorbed into the ``NVDA`` org master. The
false-merge risk requires every such snap to be REVERSIBLE — if a human auditor or
the HITL queue later flags it as a false merge, the system must restore the two
original, distinct ``canonical_id``s with no residue.

This module records that trace. A :class:`MergeLineage` captures *exactly* the
information needed to undo one snap: the surface, its pre-snap identity
(``original_canonical_id`` — the distinct ``TYPE|surface`` key it carried before),
and the master it was merged onto. :meth:`MergeLineage.reverse` yields the
restoration mapping; :class:`MergeLineageLog` accumulates the traces and replays
the undo. Reversal is pure data — dropping the lineage payload and writing the
original ``canonical_id`` back is all it takes (the test asserts byte-for-byte
restoration of the distinct keys).

Lineage is the trace, not the writer: applying/undoing the actual lake rows is the
caller's gated write (see ``kgspin_loom.stitch.er.bridge.apply_snaps`` /
``revert_snaps``), so this stays storage-agnostic and unit-testable offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from kgspin_loom.snapping.normalize import normalize_for_match


def canonical_key_for(surface_type: str, surface: str) -> str:
    """The distinct ``TYPE|surface`` bridge key a surface carries pre-snap.

    Mirrors the lake's ``canonical_key`` shape (uppercased type, normalized
    surface) so a reversed snap restores the SAME key the assembly index buckets
    on (``RESEARCH_LAB|nvidia``).
    """
    return f"{(surface_type or '').strip().upper()}|{normalize_for_match(surface)}"


@dataclass(frozen=True)
class MergeLineage:
    """A reversible record of one cross-type snap (surface → master).

    ``original_canonical_id`` is what the surface resolved to BEFORE the snap —
    ``None`` if it was unresolved, in which case reversal restores its own
    ``canonical_key`` (its distinct identity). ``merged_canonical_id`` is the master
    it now points at. Everything needed to undo is here; nothing else is consulted.
    """

    surface: str
    surface_type: str
    merged_canonical_id: str
    master_type: str
    snap_method: str
    snap_confidence: float
    original_canonical_id: str | None = None
    shared_class: str | None = None
    cross_type: bool = True
    reason: str = ""
    snapped_at: str = ""

    def __post_init__(self) -> None:
        if not self.snapped_at:
            object.__setattr__(
                self, "snapped_at", datetime.now(timezone.utc).isoformat()
            )

    # -- the reversibility contract ----------------------------------------
    @property
    def restored_canonical_id(self) -> str | None:
        """The ``canonical_id`` to write back on undo.

        ``None`` here means "clear the field" — the surface becomes its own
        distinct node again (keyed by ``canonical_key``), which is the pre-snap
        state for a surface that had never resolved.
        """
        return self.original_canonical_id

    @property
    def restored_bridge_key(self) -> str:
        """The bridge key the surface buckets on AFTER reversal (its distinct id)."""
        return self.original_canonical_id or canonical_key_for(
            self.surface_type, self.surface
        )

    def reverse(self) -> dict[str, Any]:
        """The restoration instruction for this snap (drop merge → distinct id)."""
        return {
            "surface": self.surface,
            "surface_type": self.surface_type,
            "from_canonical_id": self.merged_canonical_id,
            "restore_canonical_id": self.restored_canonical_id,
            "restored_bridge_key": self.restored_bridge_key,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "surface_type": self.surface_type,
            "merged_canonical_id": self.merged_canonical_id,
            "master_type": self.master_type,
            "original_canonical_id": self.original_canonical_id,
            "snap_method": self.snap_method,
            "snap_confidence": self.snap_confidence,
            "shared_class": self.shared_class,
            "cross_type": self.cross_type,
            "reason": self.reason,
            "snapped_at": self.snapped_at,
        }


@dataclass
class MergeLineageLog:
    """An append-only log of cross-type merges, replayable for HITL undo.

    The log IS the audit trail: every merged surface is recoverable, so a flagged
    false merge is undone by dropping its lineage and writing back the restored id.
    """

    entries: list[MergeLineage] = field(default_factory=list)

    def record(self, lineage: MergeLineage) -> MergeLineage:
        self.entries.append(lineage)
        return lineage

    def __len__(self) -> int:
        return len(self.entries)

    def for_master(self, canonical_id: str) -> list[MergeLineage]:
        """Every surface merged onto ``canonical_id`` (the master's absorbed set)."""
        return [e for e in self.entries if e.merged_canonical_id == canonical_id]

    def undo(self, surface: str, surface_type: str) -> dict[str, Any] | None:
        """Remove and reverse the merge for one surface (False-merge HITL undo).

        Returns the restoration instruction, or ``None`` if no such merge is logged.
        Idempotent: a second undo of the same surface is a no-op (returns ``None``).
        """
        st = (surface_type or "").strip().upper()
        for i, e in enumerate(self.entries):
            if e.surface == surface and e.surface_type.strip().upper() == st:
                self.entries.pop(i)
                return e.reverse()
        return None

    def reverse_all(self) -> list[dict[str, Any]]:
        """Reverse every logged merge (full rollback); empties the log."""
        out = [e.reverse() for e in self.entries]
        self.entries.clear()
        return out

    def as_dicts(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.entries]
