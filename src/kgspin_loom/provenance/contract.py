"""Cross-package relationship-provenance contract.

> **Architecture: IDs are the comms layer; the DB is
> the source of truth.** The bulk graph payload carries only entity / relationship
> / source-graph **IDs** — NOT the heavy provenance block. The flow is
> ``click → rel id → application evidence-by-id → store lookup → {span, sentence, doc} → render``.
> kgspin-core PERSISTS the evidence onto the relationship row at extraction; loom
> SERVES it by id (the adapter exposes a by-id relationship-evidence lookup; loom's job ends at this pure projection contract).

This module is the single, leaf-level home for the contract's *shape and rules* —
the field names (locked, used verbatim by every producer and consumer), the value-range
validation, and the projection that turns a stored relationship row into the
exact ``{provenance, trusted}`` envelope the by-id lookup returns. It deliberately
has no DB or serialization dependency so both the storage layer (the lookup) and
any future consumer can import it without a layering cycle.

Phasing:
  * **Phase A (LOCKED NOW):** ``source_span`` (offsets only) + ``source_sentence``
    (verbatim, never a synthesized ``{subj}{pred}{obj}``) + ``source_doc_id``.
    This is what the by-id lookup returns today; a client can render the real
    sentence on click.
  * **Phase B (RESERVED):** ``confidence`` ∈ [0,1] + ``verification_status`` ∈ the
    protocol enum. Semantics are pending a gold-set protocol, so loom does
    NOT return them yet — but it DOES validate them here WHEN populated, so a
    malformed value can never reach a consumer once Phase B turns them on.
"""

from __future__ import annotations

from typing import Any

# ── Phase A: the three locked fields the by-id lookup returns ──────────────────
PROVENANCE_PHASE_A_FIELDS: tuple[str, ...] = (
    "source_span",
    "source_sentence",
    "source_doc_id",
)

# ── Phase B: reserved — validated when populated, NOT returned this phase ───────
#
# DISAMBIGUATION (DO NOT rename or remap this).
# This ``verification_status`` is the RESERVED edge-CLAIM truth axis — *did this
# relationship claim turn out true?* — with the uppercase outcome enum below. It is
# a DIFFERENT axis from the entity/edge identity-corroboration tier
# (``corroboration_status``, the ordered CorroborationStatus ladder)
# that an earlier migration renamed elsewhere in loom. The two stay
# distinct: the corroboration vocab moved to ``corroboration_status``; THIS reserved
# claim field stays byte-unchanged (enum values + validate_provenance() behaviour).
PROVENANCE_PHASE_B_FIELDS: tuple[str, ...] = ("confidence", "verification_status")
VERIFICATION_STATUS_ENUM: frozenset[str] = frozenset(
    {"UNVERIFIED", "VERIFIED_SUPPORTED", "VERIFIED_INCORRECT"}
)

__all__ = [
    "PROVENANCE_PHASE_A_FIELDS",
    "PROVENANCE_PHASE_B_FIELDS",
    "VERIFICATION_STATUS_ENUM",
    "is_grounded",
    "project_provenance",
    "project_source_span",
    "validate_provenance",
]


def project_source_span(span: Any) -> dict[str, int] | None:
    """Normalize a ``source_span`` to exactly ``{char_start, char_end}`` (or None).

    The contract locks the span to nothing but the two integer offsets. A null
    span is a valid (ungrounded-by-offset) edge — returned as ``None``. A present
    span must be structurally correct: both offsets integer-valued, non-negative,
    and ``char_start <= char_end``. A backwards / non-int / negative span is
    malformed and rejected HERE (at the storage boundary) rather than handed to
    a client as a broken highlight.
    """
    if span is None:
        return None
    if not isinstance(span, dict):
        raise ValueError(
            f"source_span must be an object with char_start/char_end, got {type(span).__name__}"
        )
    cs, ce = span.get("char_start"), span.get("char_end")
    for name, val in (("char_start", cs), ("char_end", ce)):
        # bool is an int subclass but is never a valid offset
        if not isinstance(val, int) or isinstance(val, bool):
            raise ValueError(f"source_span.{name} must be an int, got {val!r}")
    if cs < 0 or ce < 0:
        raise ValueError(f"source_span offsets must be non-negative, got ({cs}, {ce})")
    if cs > ce:
        raise ValueError(f"source_span.char_start ({cs}) must not exceed char_end ({ce})")
    return {"char_start": cs, "char_end": ce}


def validate_provenance(provenance: dict | None) -> None:
    """Enforce the contract's Phase-B value ranges at the storage boundary.

    Guards the fields the contract reserves: ``confidence`` ∈ [0,1] and
    ``verification_status`` ∈ :data:`VERIFICATION_STATUS_ENUM` — but ONLY when a
    value is actually populated. An absent (Phase-A-only) row passes, so loom does
    not require Phase B data to serve provenance; a malformed Phase B value raises
    ``ValueError`` so it can never reach a consumer once Phase B turns on.
    """
    if not provenance:
        return
    conf = provenance.get("confidence")
    if conf is not None:
        if isinstance(conf, bool) or not isinstance(conf, (int, float)):
            raise ValueError(f"provenance.confidence must be a number in [0,1], got {conf!r}")
        if not (0.0 <= float(conf) <= 1.0):
            raise ValueError(f"provenance.confidence must be in [0,1], got {conf}")
    status = provenance.get("verification_status")
    if status is not None and status not in VERIFICATION_STATUS_ENUM:
        raise ValueError(
            f"provenance.verification_status must be one of "
            f"{sorted(VERIFICATION_STATUS_ENUM)}, got {status!r}"
        )


def is_grounded(block: dict | None) -> bool:
    """True if a projected Phase-A block carries real renderable evidence.

    The Phase-A signal is "a real source sentence renders on click", so an
    edge is *grounded* when it carries a verbatim ``source_sentence``. The span is
    the highlight refinement on top of that sentence; doc id alone is not evidence.
    """
    return bool(block and (block.get("source_sentence") or "").strip())


def project_provenance(source: dict | None) -> dict[str, Any] | None:
    """Project a stored relationship row's evidence into the Phase-A block, or None.

    ``source`` is the evidence as persisted by kgspin-core on the relationship row
    (the first-class ``source_span``/``source_sentence``/``source_doc_id`` columns,
    or the same keys in the row's ``metadata`` bag — see the lookup). Any populated
    Phase-B fields are validated (:func:`validate_provenance`) but never returned.

    Returns the locked three-field block when the row is grounded, else ``None`` —
    matching the contract's ``provenance: {...} | null`` envelope (an ungrounded
    edge is an honest ``null``, not a block of nulls a client would mistake for a
    highlight).
    """
    if not source:
        return None
    validate_provenance(source)
    block = {
        "source_span": project_source_span(source.get("source_span")),
        "source_sentence": source.get("source_sentence"),
        "source_doc_id": source.get("source_doc_id"),
    }
    return block if is_grounded(block) else None
