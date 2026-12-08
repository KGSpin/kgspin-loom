"""Mention-incidence gate + handlers.

*The document is the hidden entity.* An extracted surface that fails zero-orphan
survives — as an **incidence, not a node** — iff it resolves to a canonical
identity against the **caller-injected** resolution universe (masters +
offering-aliases), by the exact alias-within-type law (exact-first, never fuzzy).
Resolved ⇒ an incidence keyed ``(doc_id, canonical_id)``; unresolved ⇒ dropped.

This package is loom-side and **domain-agnostic**: the universes are injected
(they arrive as data on the snapper the caller builds), never loom-resident. It
holds:

- :func:`resolve_incidences` (the resolution gate) and
  :func:`fingerprint_universe` (a mechanical, domain-agnostic universe-version
  stamp helper);
- :func:`incidence_widened_entities` (handler 2, the bridge/grow
  planning superset);
- :func:`stitch_score` and its payload (handler 3, ``stitch-score/1``).

The incidence collection itself (the write/read surface behind the interface
Protocol) is the adapter's; this package produces the DTOs and consumes the
sanctioned read accessors.
"""

from __future__ import annotations

from kgspin_loom.incidence.gate import fingerprint_universe, resolve_incidences
from kgspin_loom.incidence.planning import (
    documents_for_growth,
    incidence_widened_entities,
)
from kgspin_loom.incidence.stitch_score import (
    GraphRef,
    RankedCandidate,
    rank_candidates,
    stitch_score,
)

__all__ = [
    "fingerprint_universe",
    "resolve_incidences",
    "incidence_widened_entities",
    "documents_for_growth",
    "stitch_score",
    "rank_candidates",
    "GraphRef",
    "RankedCandidate",
]
