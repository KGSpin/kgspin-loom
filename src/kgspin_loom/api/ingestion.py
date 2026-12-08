"""Ingest entry-point — loom as a PURE persistence service.

loom does not call core's cascade: that would invert the dependency (loom → core →
loom is circular). The correct direction is **core orchestrates; core calls loom**. So this module is NOT
an orchestrator — it is the thin write seam core invokes AFTER its cascade has
decided ``canonical_id`` + ``merge_lineage`` + the forensic ``merge_receipt``. loom
validates the payload's shape and persists it. loom never imports core, never runs
a model (no model calls), and never decides a merge.

The contract:

  * :func:`persist` accepts a batch of already-resolved entity payloads — each
    carrying its master ``canonical_id`` (or ``None`` for an unresolved row), the
    reversible ``merge_lineage`` breadcrumb, and the opaque ``merge_receipt`` core
    produced. It builds the canonical row shape (:func:`canonical_entity_row`),
    validates the receipt's binding, refuses a write that violates a
    hard negative-master constraint (the anti-alias registry, defence in depth), and
    UPSERTs. It returns a small receipt of what landed.

  * The composite product-key (``parent_canonical_id::child_surface``) is GENERIC:
    core hands loom a ``parent_canonical_id`` + ``child_surface`` and loom
    constructs the opaque key — loom attaches no Company/Product semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kgspin_loom.corroboration import to_corroboration_wire
from kgspin_loom.registries.anti_alias import AntiAliasRegistry
from kgspin_loom.schemas.lineage import MergeReceipt
from kgspin_loom.storage.models import canonical_entity_row, composite_key


class IngestRejection(ValueError):
    """Raised when an ingest payload is malformed or violates a hard constraint."""


@dataclass
class IngestResult:
    """The receipt :func:`persist` returns — what landed, what was refused."""

    persisted: int = 0
    rejected: list[dict[str, Any]] = field(default_factory=list)
    entity_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "persisted": self.persisted,
            "rejected": self.rejected,
            "entity_ids": self.entity_ids,
        }


def _require(payload: dict, field_name: str) -> Any:
    if field_name not in payload or payload[field_name] in (None, ""):
        raise IngestRejection(f"ingest payload missing required field {field_name!r}")
    return payload[field_name]


def build_row(payload: dict[str, Any]) -> dict[str, Any]:
    """Build (and validate) ONE canonical entity row from a core write payload.

    Required: ``entity_id``, ``canonical_key``, ``entity_type``, ``canonical_surface``,
    ``source_id``. Optional mastering fields: ``canonical_id``, ``merge_lineage``,
    ``merge_receipt`` (validated via :class:`MergeReceipt`), and the GENERIC
    composite key — supplied either pre-built as ``composite_key`` or as a
    ``parent_canonical_id`` + ``child_surface`` pair loom joins.
    """
    entity_id = _require(payload, "entity_id")
    canonical_key = _require(payload, "canonical_key")
    entity_type = _require(payload, "entity_type")
    canonical_surface = _require(payload, "canonical_surface")
    source_id = _require(payload, "source_id")

    # validate the forensic receipt's confidence↔context binding before write.
    receipt_in = payload.get("merge_receipt")
    receipt_dict: dict | None = None
    if receipt_in is not None:
        receipt = (
            receipt_in
            if isinstance(receipt_in, MergeReceipt)
            else MergeReceipt.from_dict(receipt_in)
        )
        receipt_dict = receipt.to_dict() if receipt else None

    # composite key: accept a pre-built one, or construct the generic shape from the
    # parent/child pair core supplies (loom adds no domain semantics).
    composite = payload.get("composite_key")
    if composite is None and payload.get("parent_canonical_id") and payload.get("child_surface"):
        composite = composite_key(payload["parent_canonical_id"], payload["child_surface"])

    return canonical_entity_row(
        entity_id=entity_id,
        canonical_key=canonical_key,
        entity_type=entity_type,
        canonical_surface=canonical_surface,
        source_id=source_id,
        domain=payload.get("domain", ""),
        canonical_id=payload.get("canonical_id"),
        merge_lineage=payload.get("merge_lineage"),
        merge_receipt=receipt_dict,
        composite_key_value=composite,
        confidence=payload.get("confidence"),
        extraction_method=payload.get("extraction_method", ""),
        extraction_class=payload.get("extraction_class", ""),
        # Accept BOTH the new corroboration_status key
        # and the deprecated verification_status key transitionally (until upstream
        # core sends the new one), normalizing any legacy wire value onto the ladder.
        corroboration_status=to_corroboration_wire(
            payload.get("corroboration_status", payload.get("verification_status"))
        ),
        metadata=payload.get("metadata"),
        extra_search_terms=payload.get("extra_search_terms"),
    )


def persist(
    client,
    payloads: list[dict[str, Any]],
    *,
    anti_alias: AntiAliasRegistry | None = None,
) -> IngestResult:
    """Persist a batch of core-resolved entity payloads (the core→loom write seam).

    loom does NOT orchestrate: this assumes core has already run its cascade and is
    handing loom the FINAL ``{canonical_id, merge_lineage, merge_receipt}`` rows to
    store. Each payload is validated and built; a row whose merge would
    violate a hard negative-master constraint (``anti_alias``) is REFUSED (defence in
    depth — core should not have proposed it, and loom will not silently store it).
    Valid rows are UPSERTed idempotently. Returns an :class:`IngestResult`.
    """
    registry = anti_alias
    rows: list[dict[str, Any]] = []
    result = IngestResult()
    for p in payloads:
        try:
            row = build_row(p)
        except IngestRejection as exc:
            result.rejected.append({"payload": p, "reason": str(exc)})
            continue
        # defence in depth: refuse a snap that a hard negative-master forbids.
        cid = (row.get("canonical_id") or "").strip()
        ckey = (row.get("canonical_key") or "").strip()
        if registry is not None and cid and ckey and registry.is_blocked(cid, ckey):
            result.rejected.append(
                {"entity_id": row["entity_id"],
                 "reason": f"anti_alias: merge {ckey!r}→{cid!r} is a forbidden pair"}
            )
            continue
        rows.append(row)

    if rows:
        client.upsert_entities(rows)
        result.persisted = len(rows)
        result.entity_ids = [r["entity_id"] for r in rows]
    return result
