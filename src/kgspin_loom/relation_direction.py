"""A relationship is directed or undirected BY DEFINITION (loom reads).

Loom is a CONSUMER of the edge ``direction`` core stamps: an edge
record / relationship row carrying ``direction: undirected`` is ONE fact on its
canonical (lo, hi) endpoint pair — stored once, traversable from either endpoint,
never materialised a second time when the reverse order arrives. A record with no
``direction`` (every artifact before schema 6.3.27, and every directed predicate)
is ``directed``: loom's behaviour on it is byte-identical to before this module.

THE ORDER is the one shared helper core publishes
(``kgspin_core.relation_direction.canonical_pair``) — "a strict, platform-
independent byte-wise lexicographic sort of the resolved identity id (UTF-8
bytes), then of the surface (NFC-normalised UTF-8 bytes)". Loom does not depend on
core, so :func:`endpoint_sort_key` / :func:`canonical_pair` are VENDORED verbatim
(core marks them "pure functions, no core imports, safe to vendor").

Loom names no predicate: which edges are undirected is the record's own
``direction`` field, never a predicate list in code (engine purity).
"""

from __future__ import annotations

import unicodedata
from typing import Any, Mapping, Optional, Tuple

__all__ = [
    "DIRECTION_KEY",
    "DIRECTED",
    "UNDIRECTED",
    "VALUES",
    "DIRECTION_RULE_VERSION",
    "DirectionDefect",
    "edge_direction",
    "is_undirected",
    "endpoint_sort_key",
    "canonical_pair",
    "canonical_endpoints",
    "carry_direction",
]

DIRECTION_KEY = "direction"
DIRECTED = "directed"
UNDIRECTED = "undirected"
VALUES = (DIRECTED, UNDIRECTED)

#: The version of loom's direction READ RULE, folded into the join-spec content
#: hash (``kgspin_loom.provenance.stitch_provenance``): a world stitched under one
#: reading of ``direction`` is not comparable to one stitched under another.
#: ``adr099-r2`` = absent ⇒ directed; undirected ⇒ one edge on the §6 canonical pair.
DIRECTION_RULE_VERSION = "adr099-r2"


class DirectionDefect(ValueError):
    """An edge ``direction`` value outside ``directed | undirected``."""


def edge_direction(record: Any) -> str:
    """The direction of one edge record (a mapping or an attribute-bearing object).

    Absent / ``None`` ⇒ :data:`DIRECTED` (today's reading). A value outside the
    enum is REFUSED, never coerced: an undirected edge is stored once on its
    canonical pair, so a guessed value changes which edges exist.
    """
    if isinstance(record, Mapping):
        value = record.get(DIRECTION_KEY)
    else:
        value = getattr(record, DIRECTION_KEY, None)
    if value is None:
        return DIRECTED
    if not (isinstance(value, str) and value in VALUES):
        raise DirectionDefect(
            f"edge `{DIRECTION_KEY}` is {value!r}; the allowed values are exactly {list(VALUES)}"
        )
    return value


def is_undirected(record: Any) -> bool:
    return edge_direction(record) == UNDIRECTED


def endpoint_sort_key(identity_id: Any, surface: Optional[str] = None) -> Tuple[bytes, bytes]:
    """The canonical sort key of one endpoint: ``(id UTF-8 bytes, NFC surface UTF-8 bytes)``.

    Vendored verbatim from ``kgspin_core.relation_direction.endpoint_sort_key``.
    """
    return (str(identity_id).encode("utf-8"),
            unicodedata.normalize("NFC", str(surface or "")).encode("utf-8"))


def canonical_pair(a: Tuple[Any, Optional[str]], b: Tuple[Any, Optional[str]]
                   ) -> Tuple[Tuple[Any, Optional[str]], Tuple[Any, Optional[str]], bool]:
    """Place two ``(identity_id, surface)`` endpoints in canonical order.

    Vendored verbatim from ``kgspin_core.relation_direction.canonical_pair``.
    Returns ``(first, second, swapped)``; equal keys keep the given order.
    """
    if endpoint_sort_key(*b) < endpoint_sort_key(*a):
        return b, a, True
    return a, b, False


def canonical_endpoints(record: Any, frm: str, to: str,
                        frm_surface: Optional[str] = None,
                        to_surface: Optional[str] = None) -> Tuple[str, str, bool]:
    """``(frm, to, swapped)`` for one edge: unchanged for a directed record; the
    §6 canonical order of the two ids (surface tie-break) for an undirected one."""
    if not is_undirected(record):
        return frm, to, False
    (lo, _), (hi, _), swapped = canonical_pair((frm, frm_surface), (to, to_surface))
    return lo, hi, swapped


def carry_direction(out: dict, record: Mapping) -> dict:
    """Copy an explicit ``direction`` from ``record`` onto ``out`` (validated).

    Absent / ``None`` leaves ``out`` untouched, so a directed-only input produces
    byte-identical dicts — the reader that rebuilds an edge from a row or a corpus
    record keeps exactly the keys it had before direction was read.
    """
    if record.get(DIRECTION_KEY) is not None:
        out[DIRECTION_KEY] = edge_direction(record)
    return out
