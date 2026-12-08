"""Master-entity storage shapes.

Two concerns:

  * The GENERIC composite-key primitive. loom must stay DOMAIN-AGNOSTIC. The composite key is NOT a
    ``[Company]::[Product]`` key — it is an opaque ``parent_canonical_id::child_surface``
    shape. **Core** decides which entity is the parent and constructs the key; loom
    only stores and reads the shape. There is deliberately no Company / Product /
    ticker logic here — the only thing loom knows is "a child surface, normalized,
    hangs off a parent canonical id, joined by ``::``".

  * The canonical entity-row builder — stamps ``canonical_id`` (the master snap
    target), the reversible ``merge_lineage`` breadcrumb, and the opaque
    forensic ``merge_receipt`` onto a write row, with the flattened indexed
    ``search_terms`` array the rest of loom already uses. This is the row shape the
    ingest seam (:mod:`kgspin_loom.api.ingestion`) persists.

Reuses the storage layer's existing normalization (``normalize_surface``) so a
composite key minted here compares equal to one minted anywhere else in loom.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from kgspin_loom.schemas.contracts import flatten_search_terms
from kgspin_loom.stitch.naive_join import normalize_surface

# The join token between the parent canonical id and the normalized child surface.
# A double-colon so a single-colon SurrealDB record id (``edgar10q:NVDA``) inside a
# parent canonical id never collides with the separator.
COMPOSITE_SEP = "::"


class CompositeKeyError(ValueError):
    """Raised when a composite key cannot be built or parsed (malformed input)."""


def composite_key(parent_canonical_id: str, child_surface: str) -> str:
    """Build the GENERIC ``parent_canonical_id::child_surface_normalized`` key.

    Domain-agnostic by construction: ``parent_canonical_id`` is whatever
    opaque master id core supplies (it has ALREADY decided which entity is the
    parent); ``child_surface`` is normalized with loom's standard surface
    normalizer so two raw casings of the same child collapse to one key. Neither
    side may be empty — an empty parent or child is a caller bug, not a silent
    half-key.

    >>> composite_key("NVDA", "DGX Spark")
    'NVDA::dgx spark'
    """
    parent = (parent_canonical_id or "").strip()
    if not parent:
        raise CompositeKeyError("composite_key requires a non-empty parent_canonical_id")
    child_norm = normalize_surface(child_surface or "")
    if not child_norm:
        raise CompositeKeyError(
            f"composite_key requires a non-empty child surface (got {child_surface!r})"
        )
    return f"{parent}{COMPOSITE_SEP}{child_norm}"


def parse_composite_key(key: str) -> tuple[str, str]:
    """Split a composite key back into ``(parent_canonical_id, child_surface_norm)``.

    The parent id may itself contain single colons (a SurrealDB record id); the
    split is on the LAST ``::`` so the parent is reconstructed intact. Raises if the
    key carries no separator (it is not a composite key).
    """
    key = (key or "").strip()
    if COMPOSITE_SEP not in key:
        raise CompositeKeyError(f"{key!r} is not a composite key (no {COMPOSITE_SEP!r})")
    parent, _, child = key.rpartition(COMPOSITE_SEP)
    if not parent or not child:
        raise CompositeKeyError(f"{key!r} is a malformed composite key (empty half)")
    return parent, child


def canonical_entity_row(
    *,
    entity_id: str,
    canonical_key: str,
    entity_type: str,
    canonical_surface: str,
    source_id: str,
    domain: str = "",
    canonical_id: str | None = None,
    merge_lineage: list[str] | None = None,
    merge_receipt: dict[str, Any] | None = None,
    composite_key_value: str | None = None,
    confidence: float | None = None,
    extraction_method: str = "",
    extraction_class: str = "",
    corroboration_status: str | None = None,
    metadata: dict[str, Any] | None = None,
    extra_search_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Build a write-ready ``entity`` row carrying its mastering fields.

    The single place the mastering fields (``canonical_id`` / ``merge_lineage`` /
    ``merge_receipt`` / ``composite_key``) are stamped onto a row consistently with
    the rest of loom's column contract (first-class indexed columns + the flattened
    ``search_terms`` array). ``merge_receipt`` is stored opaquely — loom never reads
    its internals; a client's why-merged panel does.
    """
    md = dict(metadata or {})
    extra: list[Any] = [canonical_surface]
    if extra_search_terms:
        extra.extend(extra_search_terms)
    row: dict[str, Any] = {
        "entity_id": entity_id,
        "canonical_key": canonical_key,
        "entity_type": (entity_type or "").strip().upper(),
        "canonical_surface": canonical_surface,
        "canonical_id": (canonical_id or None),
        "merge_lineage": list(merge_lineage or []),
        "merge_receipt": merge_receipt,
        "composite_key": composite_key_value,
        "domain": domain,
        "confidence": confidence,
        "extraction_method": extraction_method,
        "extraction_class": extraction_class,
        "corroboration_status": corroboration_status,
        "source_id": source_id,
        "metadata": md,
        "search_terms": flatten_search_terms(md, extra=extra),
        "ingestion_time": datetime.now(timezone.utc),
    }
    return row
