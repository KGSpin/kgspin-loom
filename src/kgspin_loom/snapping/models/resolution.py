"""Snapping data models — the candidate, the proposed resolution, the audit verdict.

A snap (a) sets ``canonical_id`` to a master's, (b) inherits the
master's authoritative VARIANT, (c) stamps ``snap_method`` + ``snap_confidence`` +
provenance. The engine runs in **propose/measure mode** — a :class:`Resolution`
is the *proposed* mutation, never written to the live graph (the
write is gated behind the Dry-Run Blast-Radius gate).

The load-bearing invariant: **snapping must not launder
``corroboration_status``** (renamed from verification_status). In
propose/measure mode a snapped surface KEEPS its original status (an
``uncorroborated`` private-company master stays ``uncorroborated`` on the *Resolution* even though
it now points at an authoritative master + inherits its VARIANT). The eventual
identity promotion (``uncorroborated → corroborated`` on snap) is a READ-TIME render on the bridged view, deliberately NOT applied
to the Resolution here. This invariant is enforced by the :class:`Resolution`
constructor — not by the pipeline remembering to copy a field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


# ── audit verdict (human-in-the-loop precision audit) ─────────────────────────
class AuditResult(str, Enum):
    """A human auditor's verdict on a *proposed* snap, graded against SOURCE TEXT.

    Precision is computed from these (Agreed vs Disagreed), NEVER against the gold
    sample (gold-data-sampling-principle). ``AMBIGUOUS`` is excluded
    from the precision denominator.
    """

    AGREED = "Agreed"
    DISAGREED = "Disagreed"
    AMBIGUOUS = "Ambiguous"


@dataclass(frozen=True)
class MasterCandidate:
    """A master record retrieved as a snap candidate (Stage-1 candidate-gen output).

    ``exact_keys`` are the Tier-0 EXACT identity keys (ticker / CIK / NCT /
    canonical name / authoritative strong alias) the matcher may snap on, each
    tagged with its key TYPE so the snap is auditable. ``soft_terms`` (LLM-derived
    aliases, titles) are visible to FUZZY only. ``search_terms`` is the full
    flattened index bag used for candidate generation + the "seen" accounting that
    proves a generic term was *actively rejected*, not merely never retrieved.
    """

    canonical_id: str
    master_type: str
    canonical_surface: str
    # exact identity keys: list of (term, key_type) where key_type ∈
    # {ticker, cik, nct, name, strong_alias}
    exact_keys: list[tuple[str, str]] = field(default_factory=list)
    soft_terms: list[str] = field(default_factory=list)
    search_terms: list[str] = field(default_factory=list)
    # the authoritative VARIANT inherited on a successful snap
    variant: dict[str, Any] = field(default_factory=dict)
    # the master's IMMUTABLE birth-label (port ``Entity.extraction_method`` —
    # "edgar", "llm_derived:<model>", or None/unlabeled). Today it is a STRICT-is-None
    # fallback for AXIS B (trust): consulted only when the master carries no
    # corroboration_status. It does NOT govern AXIS A (identity /
    # which master to snap to) — an `llm_derived` master is a live EXACT snap target
    # all the same.
    extraction_method: str | None = None
    # the master's MUTABLE identity-corroboration tier (port
    # ``Entity.corroboration_status``). This is the AUTHORITATIVE AXIS-B
    # signal: on a snap it travels into the bridged view, where
    # :mod:`kgspin_loom.snapping.trust` renders each inherited field `fact`
    # (rank ≥ CORROBORATED) vs `unverified` (UNCORROBORATED / None — fail-safe).
    # A present UNCORROBORATED is never overridden by the extraction_method fallback.
    corroboration_status: object | None = None


@dataclass
class Resolution:
    """A PROPOSED snap decision for one surface (propose/measure mode — never written).

    ``canonical_id is None`` ⇔ no-snap (the surface did not resolve to a master).
    The constructor ENFORCES the non-laundering invariant: ``corroboration_status``
    is forced equal to ``original_corroboration_status`` and any attempt to set it
    to a different value raises.
    """

    surface: str
    surface_type: str
    original_corroboration_status: str
    # outcome
    canonical_id: str | None = None
    canonical_master_type: str | None = None
    canonical_surface: str | None = None
    snap_method: str = "none"
    snap_confidence: float = 0.0
    similarity: float | None = None
    inherited_variant: dict[str, Any] = field(default_factory=dict)
    # the master's birth-label, carried so the bridged view can render the
    # inherited_variant's authority (AXIS B trust, FALLBACK only) — see the field on
    # :class:`MasterCandidate`.
    canonical_extraction_method: str | None = None
    # the master's MUTABLE corroboration tier — the AUTHORITATIVE AXIS-B signal the
    # bridged view renders the inherited fields off. None ⇒ consult
    # the extraction_method fallback ⇒ default `unverified` (fail-safe).
    canonical_corroboration_status: object | None = None
    reason: str = ""
    candidates_seen: int = 0
    # the enforced status (must equal original_corroboration_status); None lets the
    # constructor fill it from the original — a caller passing a different value is
    # a laundering bug and raises.
    corroboration_status: str | None = None
    # Human audit (filled by the human-in-the-loop audit, not the engine)
    audit_result: AuditResult | None = None
    audit_timestamp: datetime | None = None

    def __post_init__(self) -> None:
        # --- non-laundering invariant ------------------------------------
        if self.corroboration_status is None:
            self.corroboration_status = self.original_corroboration_status
        elif self.corroboration_status != self.original_corroboration_status:
            raise ValueError(
                "snapping must not launder corroboration_status: a snap proposal "
                f"may not change {self.original_corroboration_status!r} → "
                f"{self.corroboration_status!r} (propose/measure mode preserves the "
                "original tier; the identity corroborated-flip is a read-time render "
                "on the bridged view)"
            )
        if isinstance(self.audit_result, str):
            self.audit_result = AuditResult(self.audit_result)

    # -- derived -----------------------------------------------------------
    @property
    def snapped(self) -> bool:
        """True iff this proposal resolves the surface to a master."""
        return self.canonical_id is not None

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable view (for ``proposed_snaps.json`` / metrics)."""
        return {
            "surface": self.surface,
            "surface_type": self.surface_type,
            "snapped": self.snapped,
            "canonical_id": self.canonical_id,
            "canonical_master_type": self.canonical_master_type,
            "canonical_surface": self.canonical_surface,
            "snap_method": self.snap_method,
            "snap_confidence": self.snap_confidence,
            "similarity": self.similarity,
            "canonical_extraction_method": self.canonical_extraction_method,
            "canonical_corroboration_status": (
                str(self.canonical_corroboration_status)
                if self.canonical_corroboration_status is not None else None
            ),
            "original_corroboration_status": self.original_corroboration_status,
            "corroboration_status": self.corroboration_status,
            "inherited_variant": self.inherited_variant,
            "candidates_seen": self.candidates_seen,
            "reason": self.reason,
            "audit_result": self.audit_result.value if self.audit_result else None,
            "audit_timestamp": (
                self.audit_timestamp.isoformat() if self.audit_timestamp else None
            ),
        }


def no_snap(
    surface: str,
    surface_type: str,
    original_corroboration_status: str,
    *,
    reason: str,
    candidates_seen: int = 0,
) -> Resolution:
    """A no-snap resolution (canonical_id stays null) — the rejection case."""
    return Resolution(
        surface=surface,
        surface_type=surface_type,
        original_corroboration_status=original_corroboration_status,
        snap_method="none",
        reason=reason,
        candidates_seen=candidates_seen,
    )
