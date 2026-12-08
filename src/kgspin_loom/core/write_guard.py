"""Defense-in-depth live-graph write guard.

Shadow mode runs the resolver cascade's judge over ingest traffic to MEASURE it —
it must never mutate the live ``world`` graph or stamp a ``canonical_id``. The
PRIMARY defense is structural (:class:`kgspin_loom.core.read_only_client.ReadOnlyGraphClient`
has no write method at all). This module is the SECONDARY tripwire: a
runtime guard that fails the process LOUDLY the instant a live mutation is
attempted while shadow mode is active.

Two operational rules shape it:

  * **Activated by an immutable env var, never a DB feature flag.** Shadow mode is
    switched on by ``KGSPIN_LOOM_MODE=SHADOW`` in the process environment — there is
    no config-sync / DB-flag path that could silently flip a *live* writer into
    shadow scope (or vice-versa) mid-run. The :func:`shadow_guard` context manager
    is the in-process equivalent the harness wraps its own run in (and tests use);
    EITHER being active arms the guard.

  * **A trip emits a structured CRITICAL log.** A blocked write while in shadow mode
    is a *near-miss for data corruption* — the single most dangerous failure this
    module guards against — so :func:`guard_live_write` logs a structured CRITICAL
    record (machine-parseable for the deferred prod P1 alert) and then raises
    :class:`LiveWriteBlocked`, a fatal exception that crashes the run.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

logger = logging.getLogger("kgspin_loom.write_guard")

#: Environment variable that arms shadow mode (env var, not a DB flag).
SHADOW_MODE_ENV = "KGSPIN_LOOM_MODE"
#: The one value of :data:`SHADOW_MODE_ENV` that means "shadow mode is active".
SHADOW_MODE_VALUE = "SHADOW"

# In-process activation depth. The harness arms the guard for the duration of its
# own run via :func:`shadow_guard` (so the guard is armed even if the operator
# forgot the env var); nesting is reference-counted so an inner context never
# disarms an outer one.
_guard_depth = 0


class LiveWriteBlocked(RuntimeError):
    """Fatal: a live-graph mutation was attempted while shadow mode was active.

    Carries the structured :attr:`payload` (the same dict emitted to the CRITICAL
    log) so a caller catching it for a test assertion can inspect the near-miss.
    """

    def __init__(self, message: str, payload: dict[str, Any]) -> None:
        super().__init__(message)
        self.payload = payload


def shadow_mode_active() -> bool:
    """True iff shadow mode is armed — by the env var OR a :func:`shadow_guard`.

    Reads the env var live each call: the value is treated as immutable for the
    life of the process (set it before launch), but we never cache it, so a test
    that sets/clears it with ``monkeypatch`` sees the change.
    """
    if _guard_depth > 0:
        return True
    return (os.environ.get(SHADOW_MODE_ENV) or "").strip().upper() == SHADOW_MODE_VALUE


@contextmanager
def shadow_guard() -> Iterator[None]:
    """Arm the write guard for the duration of the block (reference-counted).

    The shadow-mode harness wraps its whole run in this so the guard is armed
    regardless of the env var, and tests use it to exercise the tripwire without
    mutating the process environment.
    """
    global _guard_depth
    _guard_depth += 1
    try:
        yield
    finally:
        _guard_depth -= 1


def guard_live_write(operation: str, **context: Any) -> None:
    """Trip the guard if shadow mode is active: log CRITICAL, then raise.

    Call this at every would-be live-graph mutation seam (the read-only client's
    blocked-write hooks call it). A no-op when shadow mode is NOT active, so the
    same code path is safe in a normal live run.

    Raises :class:`LiveWriteBlocked` (fatal) when shadow mode is active.
    """
    if not shadow_mode_active():
        return
    payload = {
        "event": "LIVE_WRITE_BLOCKED",
        "severity": "CRITICAL",
        "operation": operation,
        "reason": "near-miss for data corruption: live-graph mutation attempted in "
        "shadow mode",
        "shadow_mode": True,
        **context,
    }
    # structured so the deferred prod P1 alert can parse it directly.
    logger.critical("LIVE_WRITE_BLOCKED %s", json.dumps(payload, default=str, sort_keys=True))
    raise LiveWriteBlocked(
        f"live-graph write blocked in shadow mode: {operation!r} "
        f"(KGSPIN_LOOM_MODE=SHADOW). This is a near-miss for data corruption.",
        payload,
    )
