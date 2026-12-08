"""Streaming progress events for the lazy-load path.

The requirement: a document id that isn't cached yet is fetched +
extracted + loaded ON DEMAND, and the lazy-load **emits streaming progress** so
a client can render a bar/spinner. This module is the event model + its lifecycle
guarantees:

  * **SSE-friendly, no buffering.** :class:`ProgressEvent` serializes to one SSE
    frame (:meth:`ProgressEvent.to_sse`). The producer is a GENERATOR that yields
    one event per phase — nothing accumulates the whole response before the first
    byte, so a proxy that flushes per-yield streams it straight through.

  * **Ordered phases with counts.** ``fetching → extracting → loading → done`` (or
    a terminal ``error``). Each event carries a ``counts`` dict (spans / entities
    / relationships discovered so far) so the bar shows real progress, not a fake
    spinner.

  * **Clean cancellation, never a zombie.** When the consumer stops iterating and
    calls ``.close()`` on the generator (an HTTP client disconnecting mid-stream),
    Python raises :class:`GeneratorExit` at the paused ``yield``. A producer that
    wraps its body in :class:`CleanupScope` (or a plain ``try/finally``) therefore
    runs its teardown — closing handles, marking the unit cancelled — so an
    in-flight extraction is reaped, not orphaned.

  * **Extended read timeout.** Network reads on the streaming path use
    :data:`STREAM_READ_TIMEOUT` (minutes, not the default 30s) because extraction
    can run long; a short timeout would sever a healthy stream.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger("kgspin_loom.progress")

# Ordered lifecycle phases (the UI advances a bar across these).
FETCHING = "fetching"
EXTRACTING = "extracting"
LOADING = "loading"
DONE = "done"
ERROR = "error"

PHASE_ORDER = (FETCHING, EXTRACTING, LOADING, DONE)

# Extraction can take minutes; the streaming path carries
# an extended read timeout so a slow-but-healthy fetch is not severed at 30/60s.
STREAM_READ_TIMEOUT = 300.0  # seconds


@dataclass
class ProgressEvent:
    """One ordered status event in a lazy-load stream."""

    phase: str
    status: str
    counts: dict = field(default_factory=dict)
    detail: str = ""
    ok: bool = True  # the terminal ``error`` event sets this False

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "status": self.status,
            "counts": dict(self.counts),
            "detail": self.detail,
            "ok": self.ok,
        }

    def to_sse(self) -> str:
        """Render as a Server-Sent-Events frame (``event:`` + ``data:`` + blank)."""
        return f"event: {self.phase}\ndata: {json.dumps(self.to_dict())}\n\n"


# ── phase constructors (keep producers terse + consistent) ────────────────────
def fetching(status: str, **counts) -> ProgressEvent:
    return ProgressEvent(FETCHING, status, counts)


def extracting(status: str, **counts) -> ProgressEvent:
    return ProgressEvent(EXTRACTING, status, counts)


def loading(status: str, **counts) -> ProgressEvent:
    return ProgressEvent(LOADING, status, counts)


def done(status: str, **counts) -> ProgressEvent:
    return ProgressEvent(DONE, status, counts)


def error(status: str, *, detail: str = "", **counts) -> ProgressEvent:
    return ProgressEvent(ERROR, status, counts, detail=detail, ok=False)


# ── cancellation-safe cleanup ─────────────────────────────────────────────────
class CleanupScope:
    """Collects teardown callbacks that MUST run even on mid-stream cancellation.

    A streaming generator registers anything that would otherwise zombie (a temp
    handle, an "in flight" checkpoint marker) and wraps its body::

        scope = CleanupScope("expand:<key>")
        try:
            ... yield events ...
        finally:
            scope.close()

    ``close()`` runs every callback exactly once, swallowing teardown errors (a
    failing cleanup must not mask the original outcome) and logging them. On
    :class:`GeneratorExit` the ``finally`` still fires, so a client disconnect
    reaps the in-flight work instead of leaving it orphaned.
    """

    def __init__(self, label: str = "") -> None:
        self.label = label
        self._callbacks: list[Callable[[], None]] = []
        self._closed = False
        self.cancelled = False

    def on_cleanup(self, fn: Callable[[], None]) -> None:
        self._callbacks.append(fn)

    def mark_cancelled(self) -> None:
        self.cancelled = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fn in reversed(self._callbacks):
            try:
                fn()
            except Exception:  # teardown must never mask the real outcome
                logger.exception("cleanup callback failed in scope %s", self.label or "<anon>")
