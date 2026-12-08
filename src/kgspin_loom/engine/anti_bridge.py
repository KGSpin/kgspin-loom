"""Anti-bridge memory (in-memory only).

The persisted-ledger-with-decay version of this primitive is not implemented;
THIS module ships only an in-memory,
non-persistent registry of dead-end bridge gaps for the lifetime of one process.
No ``resolved_empty`` table, no decay schedule.

The registry keys a dead gap by ``(component_pair, target, lens)`` — a gap between
two components, over a specific target entity, is a dead end only under the LENS
that tried and failed to resolve it; a different lens (a different matching
strategy) is always free to retry (a different-lens retry is allowed).
:meth:`AssemblyIndex.register_pending` (``engine/assembly.py``) accepts this
registry as an optional gate — with none injected, behaviour is unchanged.
"""

from __future__ import annotations


class DeadGapError(ValueError):
    """Raised when a gap is a known dead end under the SAME lens (refuse to re-open)."""


def _normalize_pair(component_pair: tuple[int, int]) -> tuple[int, int]:
    a, b = component_pair
    return (a, b) if a <= b else (b, a)


class AntiBridgeRegistry:
    """In-memory, non-persistent ledger of ``(component_pair, target, lens)`` dead ends.

    Process-lifetime only — construct a fresh instance per build/session;
    nothing here is written to the lake or the manifest.
    """

    def __init__(self) -> None:
        self._resolved_empty: set[tuple[tuple[int, int], str, str]] = set()

    @staticmethod
    def _key(component_pair: tuple[int, int], target: str, lens: str) -> tuple:
        return (_normalize_pair(component_pair), target, lens)

    def mark_resolved_empty(self, component_pair: tuple[int, int], target: str, lens: str) -> None:
        """Record that ``target`` was tried, under ``lens``, and yielded no bridge."""
        self._resolved_empty.add(self._key(component_pair, target, lens))

    def is_dead(self, component_pair: tuple[int, int], target: str, lens: str) -> bool:
        """True iff this exact (component_pair, target, lens) is a known dead end."""
        return self._key(component_pair, target, lens) in self._resolved_empty

    def __len__(self) -> int:
        return len(self._resolved_empty)
