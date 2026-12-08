"""Self-healing registries.

  * :mod:`~kgspin_loom.registries.anti_alias` — the deterministic negative-master /
    "NEVER merge" store with O(1) pre-checks. Every row is a hard, human-asserted
    constraint tagged ``manual_correction``.
"""

from __future__ import annotations

from kgspin_loom.registries.anti_alias import (
    AntiAliasRegistry,
    MANUAL_CORRECTION,
    anti_alias_pair_key,
    normalize_member,
)

__all__ = [
    "AntiAliasRegistry",
    "anti_alias_pair_key",
    "normalize_member",
    "MANUAL_CORRECTION",
]
