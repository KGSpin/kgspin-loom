"""Loom safety-core primitives — the defense-in-depth layer for shadow mode.

This package holds the two structural guarantees the shadow-mode eval harness
leans on:

  * :mod:`kgspin_loom.core.write_guard` — the SECONDARY tripwire (rev D): a
    runtime guard that crashes the process with a structured CRITICAL near-miss
    log if a live-graph mutation is attempted while shadow mode is active.
  * :mod:`kgspin_loom.core.read_only_client` — the PRIMARY defense (rev D): a
    :class:`ReadOnlyGraphClient` that structurally lacks every merge /
    ``canonical_id``-write / mutation method, so a live write is *physically
    impossible*, not merely intercepted.
"""

from __future__ import annotations

from kgspin_loom.core.read_only_client import ReadOnlyGraphClient
from kgspin_loom.core.write_guard import (
    LiveWriteBlocked,
    SHADOW_MODE_ENV,
    SHADOW_MODE_VALUE,
    guard_live_write,
    shadow_guard,
    shadow_mode_active,
)

__all__ = [
    "ReadOnlyGraphClient",
    "LiveWriteBlocked",
    "SHADOW_MODE_ENV",
    "SHADOW_MODE_VALUE",
    "guard_live_write",
    "shadow_guard",
    "shadow_mode_active",
]
