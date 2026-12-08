"""Gated corroboration_status transitions — constructor-enforced, evidence-required.

Uses the ``corroboration_status`` ladder (the edge field is the denormalized
endpoint projection). The :class:`~kgspin_loom.snapping.models.resolution.Resolution`
constructor forbids *laundering* status in propose/measure mode. This module owns
the commit-time advance — and
it is just as strict:

  * A status may only follow a LEGAL edge in :data:`ALLOWED_TRANSITIONS`. The only
    evidence-gated advance is ``uncorroborated → corroborated``; an idempotent
    same-status no-op is permitted; everything else (e.g. ``authoritative →
    corroborated``, an arbitrary overwrite, a downgrade) raises.
  * Advancing to ``corroborated`` REQUIRES recorded corroborating evidence — the
    :class:`EdgeTransition` constructor refuses a corroboration with empty evidence.
    There is no code path that flips the column without evidence on the object.
  * Provenance is VALIDATED, not trusted: :func:`validated_transition` runs the
    triple through the known-bundle registry (:mod:`kgspin_loom.gate.registry`) and
    fails closed on unhashed / unknown / mismatched provenance.

This is the monotone EVIDENCE-GATED promotion path. The separate *denormalized
re-derivation* of the edge projection (reconciliation + the unmerge demotion, which
may also LOWER a value when an endpoint loses corroboration) lives in
:mod:`kgspin_loom.gate.projection`; it writes through the same single
``set_edge_status`` writer but is not bound by this monotone advance ladder.

This module is DOMAIN-PURE: it knows nothing about SurrealQL or any storage engine.
It validates the *intent*; the executor + repository perform the
write through the established storage abstraction.
"""

from __future__ import annotations

from dataclasses import dataclass

from kgspin_interface.graph_store import CorroborationStatus

from kgspin_loom.gate.registry import (
    BundleRecord,
    BundleRegistry,
    validate_provenance,
)
from kgspin_loom.ingest.batch_runner import Provenance

# corroboration tiers (the ladder; renamed from the old verification vocab:
# unverified→UNCORROBORATED, verified→AUTHORITATIVE, corroborated unchanged).
UNCORROBORATED = str(CorroborationStatus.UNCORROBORATED)
AUTHORITATIVE = str(CorroborationStatus.AUTHORITATIVE)
CORROBORATED = str(CorroborationStatus.CORROBORATED)

# The legal transition graph. Same-tier is an idempotent no-op (allowed); the only
# advance this gate performs is the gated uncorroborated → corroborated flip. ``authoritative``
# is born-authoritative / source-backed and terminal here — NOT a launch pad for a
# corroboration advance.
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    UNCORROBORATED: frozenset({UNCORROBORATED, CORROBORATED}),
    CORROBORATED: frozenset({CORROBORATED}),
    AUTHORITATIVE: frozenset({AUTHORITATIVE}),
}


class TransitionError(ValueError):
    """An illegal or unaccompanied corroboration_status transition (fail-closed)."""


@dataclass(frozen=True)
class EdgeTransition:
    """A single edge's intended status change — structurally enforced at construction.

    ``rel_id`` is the stable edge id (never raw PII). ``evidence`` is the recorded
    corroborating evidence (e.g. the canonical master id + snap_method the snap
    produced); it MUST be non-empty when advancing to ``corroborated``. The
    constructor rejects illegal transitions and unaccompanied corroborations — so a
    caller cannot fabricate a corroboration by setting a field.
    """

    rel_id: str
    from_status: str
    to_status: str
    provenance: Provenance
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.rel_id:
            raise TransitionError("transition requires a rel_id")
        legal = ALLOWED_TRANSITIONS.get(self.from_status)
        if legal is None or self.to_status not in legal:
            raise TransitionError(
                f"illegal corroboration_status transition {self.from_status!r} → "
                f"{self.to_status!r} for edge {self.rel_id} "
                f"(allowed from {self.from_status!r}: "
                f"{sorted(legal) if legal else '[]'})"
            )
        if self.to_status == CORROBORATED and self.from_status != CORROBORATED:
            if not self.evidence:
                raise TransitionError(
                    f"edge {self.rel_id}: corroboration requires recorded "
                    "corroborating evidence (empty evidence rejected)"
                )
            # cheap structural spoof guard before the registry round-trip: a
            # synthesized triple with no bundle / the unhashed sentinel never advances.
            if not self.provenance.bundle_version or not self.provenance.code_sha:
                raise TransitionError(
                    f"edge {self.rel_id}: corroboration requires a complete "
                    "provenance triple (code_sha + bundle_version)"
                )

    @property
    def is_advance(self) -> bool:
        """True iff this transition actually advances the tier (not a no-op)."""
        return self.from_status != self.to_status

    @property
    def is_corroboration(self) -> bool:
        return self.is_advance and self.to_status == CORROBORATED


@dataclass(frozen=True)
class ValidatedTransition:
    """An :class:`EdgeTransition` whose provenance cleared the registry (fail-closed).

    Carrying the matched :class:`BundleRecord` proves the bundle was authoritative;
    the executor writes only ValidatedTransitions.
    """

    transition: EdgeTransition
    bundle: BundleRecord


def validated_transition(
    transition: EdgeTransition,
    registry: BundleRegistry,
    *,
    claimed_content_hash: str | None = None,
) -> ValidatedTransition:
    """Validate a corroborating transition's provenance against the registry.

    A no-op (same-status) transition needs no provenance validation — there is no
    advance to gate. A real advance is fail-closed: a
    :class:`~kgspin_loom.gate.registry.ProvenanceValidationError` propagates if the
    provenance is unhashed / unknown / mismatched, and the transition does not occur.
    """
    if not transition.is_advance:
        return ValidatedTransition(
            transition,
            BundleRecord(bundle_version=transition.provenance.bundle_version or "", content_hash=""),
        )
    record = validate_provenance(
        transition.provenance, registry, claimed_content_hash=claimed_content_hash
    )
    return ValidatedTransition(transition, record)
