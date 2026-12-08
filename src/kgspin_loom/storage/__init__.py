"""Loom storage layer — the master-entity persistence + dedupe-on-read substrate.

This package is the foundation of entity mastering:
how a mastered entity is SHAPED (``models``) and how the read path collapses
aliases onto one canonical node (``views``). It is a pure persistence/read service:
loom stores and reads opaque shapes core hands it; loom never
orchestrates core's cascade and never embeds domain semantics.

  * :mod:`~kgspin_loom.storage.models` — the GENERIC composite-key primitive
    (``parent_canonical_id::child_surface_normalized``) and the canonical
    entity-row builder (``canonical_id`` + ``merge_lineage`` + forensic receipt).
  * :mod:`~kgspin_loom.storage.views` — the INDEX-BACKED dedupe-on-read
    (``CanonicalIndex.resolve_view`` collapsed default + ``raw_members`` audit mode).
"""

from __future__ import annotations

from kgspin_loom.storage.models import (
    CompositeKeyError,
    canonical_entity_row,
    composite_key,
    parse_composite_key,
)
from kgspin_loom.storage.views import CanonicalIndex

__all__ = [
    "composite_key",
    "parse_composite_key",
    "CompositeKeyError",
    "canonical_entity_row",
    "CanonicalIndex",
]
