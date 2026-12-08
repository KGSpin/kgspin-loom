"""Read-time bridged view — the snap stamped on loom's OWN shape.

Canonicalization is **read-time, reversible, non-destructive**: a snap
does NOT mutate the mastered identity and does NOT write the store. It stamps the
resolved ``canonical_id`` + ``snap_method`` / ``snap_confidence`` onto loom's own
assembled/bridged view (NEVER the port ``Entity`` — it is ``frozen`` /
``extra=forbid`` with no ``canonical_id`` / ``snap_*`` field), and renders
each inherited field's AXIS-B trust via the positive allowlist
(:mod:`kgspin_loom.snapping.trust`).

Two things travel on the bridged view, deliberately distinct:

  * ``snap_method`` is carried VISIBLY so a name/alias identity bridge
    is recognizable as a *weaker identity claim* than a ticker/cik bridge —
    independent of the metadata trust label (a wrong name-merge mis-folds EDGES,
    which the ``unverified`` METADATA label does not bound; the method label is how
    a consumer sees that risk).
  * Each inherited field carries its ``fact`` / ``unverified`` authority — keyed off
    the MASTER's ``corroboration_status`` — so an ``UNCORROBORATED``
    private company's valuation is exposed AND labeled ``unverified``, never laundered into an
    authoritative plain field.

The surface's own identity tier is READ-TIME PROMOTED on snap (``corroboration_status``
rises to at least ``CORROBORATED`` because the snap corroborated the identity),
while the *inherited metadata* trust stays keyed off the MASTER's
label (so a snapped private company reads ``corroborated`` identity AND ``unverified``
metadata). The :class:`Resolution` constructor still forbids laundering
its own status; the promotion lives HERE, on the read-time view, and the bridge is
reversible: :meth:`BridgedEntityView.restore` returns the exact pre-snap state
(preserving the ORIGINAL corroboration tier).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgspin_interface.graph_store import CorroborationStatus

from kgspin_loom.corroboration import coerce_corroboration_status
from kgspin_loom.engine.assembly import bridge_key
from kgspin_loom.snapping.models.resolution import Resolution
from kgspin_loom.snapping.trust import (
    TrustedField,
    TrustPolicy,
    authority_of,
    render_inherited_fields,
)


def _promote_identity_on_snap(original: object | None) -> str:
    """Read-time identity promotion: a snap corroborates the surface's identity.

    The surface's ``corroboration_status`` rises to at least ``CORROBORATED`` on a
    snap (loom promotes an ``UNCORROBORATED`` node to ``CORROBORATED``
    on snap); an already-``AUTHORITATIVE`` surface is not demoted. This is the identity
    axis ONLY — it does NOT touch the inherited-metadata trust (that stays keyed off
    the master's own label). Returns the NEW ladder wire value.
    """
    cs = coerce_corroboration_status(original)
    floor = CorroborationStatus.CORROBORATED
    if cs is None or cs.rank < floor.rank:
        return str(floor)
    return str(cs)


@dataclass(frozen=True)
class BridgedEntityView:
    """One surface's read-time bridged view after a snap (loom's own shape).

    ``snapped is False`` ⇒ the surface did not resolve; ``canonical_id`` is None and
    no fields are inherited (the no-snap case is still a legitimate view).
    """

    surface: str
    surface_type: str
    snapped: bool
    canonical_id: str | None
    canonical_master_type: str | None
    canonical_surface: str | None
    snap_method: str
    snap_confidence: float
    # the surface's identity tier — READ-TIME PROMOTED to at least CORROBORATED on a
    # snap; equals the original on a no-snap view.
    corroboration_status: str
    # the pre-snap identity tier, retained so restore() is reversible (restore
    # preserves the ORIGINAL, it does not hard-force UNCORROBORATED).
    original_corroboration_status: str
    # the master's birth-label — the strict-is-None FALLBACK for inherited-field trust
    canonical_extraction_method: str | None
    # the master's corroboration tier — the AUTHORITATIVE signal inherited fields render off
    canonical_corroboration_status: str | None = None
    # every inherited field, tagged with its fact/unverified authority
    inherited_fields: dict[str, TrustedField] = field(default_factory=dict)
    reason: str = ""

    @property
    def bridge_key(self) -> str:
        """The node id this view folds onto — the master ``canonical_id`` when
        snapped (so two surfaces of one master collapse to one node), else the
        surface's own ``TYPE|surface`` key. Reuses
        :func:`kgspin_loom.engine.assembly.bridge_key` (the read-time
        stamp already exists; do not reimplement)."""
        own_key = f"{(self.surface_type or '').strip().upper()}|{self.surface.strip().lower()}"
        return bridge_key(self.canonical_id, own_key)

    @property
    def has_unverified_inheritance(self) -> bool:
        """True iff any inherited field is rendered ``unverified`` (the laundering
        tripwire — a snap to an ``llm_derived`` master must light this up)."""
        return any(f.unverified for f in self.inherited_fields.values())

    def field(self, name: str) -> TrustedField | None:
        return self.inherited_fields.get(name)

    def restore(self) -> "BridgedEntityView":
        """The exact pre-snap state — reversible, non-destructive canonicalization.

        Clears ``canonical_id`` and the inherited fields; the surface becomes its own
        node again, with its ORIGINAL (pre-snap) ``corroboration_status`` restored —
        the read-time promotion is undone (restore *preserves the original*,
        it does not hard-force UNCORROBORATED).
        """
        return BridgedEntityView(
            surface=self.surface,
            surface_type=self.surface_type,
            snapped=False,
            canonical_id=None,
            canonical_master_type=None,
            canonical_surface=None,
            snap_method="none",
            snap_confidence=0.0,
            corroboration_status=self.original_corroboration_status,
            original_corroboration_status=self.original_corroboration_status,
            canonical_extraction_method=None,
            canonical_corroboration_status=None,
            inherited_fields={},
            reason="reverted",
        )

    def to_dict(self) -> dict:
        return {
            "surface": self.surface,
            "surface_type": self.surface_type,
            "snapped": self.snapped,
            "canonical_id": self.canonical_id,
            "canonical_master_type": self.canonical_master_type,
            "canonical_surface": self.canonical_surface,
            "snap_method": self.snap_method,
            "snap_confidence": self.snap_confidence,
            "corroboration_status": self.corroboration_status,
            "original_corroboration_status": self.original_corroboration_status,
            "canonical_extraction_method": self.canonical_extraction_method,
            "canonical_corroboration_status": self.canonical_corroboration_status,
            "bridge_key": self.bridge_key,
            "inherited_fields": {k: v.to_dict() for k, v in self.inherited_fields.items()},
            "has_unverified_inheritance": self.has_unverified_inheritance,
            "reason": self.reason,
        }


def bridge_resolution(
    resolution: Resolution, *, trust_policy: TrustPolicy | None = None
) -> BridgedEntityView:
    """Render a :class:`Resolution` as a read-time :class:`BridgedEntityView`.

    Identity (AXIS A) is taken verbatim from the resolution (the matcher already
    decided it). Trust (AXIS B) is applied HERE: every inherited variant field is
    stamped ``fact`` / ``unverified`` by the master's ``extraction_method`` via the
    positive allowlist. A no-snap resolution renders a no-snap view.
    """
    original = resolution.corroboration_status
    if not resolution.snapped:
        return BridgedEntityView(
            surface=resolution.surface,
            surface_type=resolution.surface_type,
            snapped=False,
            canonical_id=None,
            canonical_master_type=None,
            canonical_surface=None,
            snap_method="none",
            snap_confidence=0.0,
            corroboration_status=original,
            original_corroboration_status=original,
            canonical_extraction_method=None,
            canonical_corroboration_status=None,
            inherited_fields={},
            reason=resolution.reason,
        )
    method = resolution.canonical_extraction_method
    master_cs = resolution.canonical_corroboration_status
    master_cs_wire = str(master_cs) if master_cs is not None else None
    return BridgedEntityView(
        surface=resolution.surface,
        surface_type=resolution.surface_type,
        snapped=True,
        canonical_id=resolution.canonical_id,
        canonical_master_type=resolution.canonical_master_type,
        canonical_surface=resolution.canonical_surface,
        snap_method=resolution.snap_method,
        snap_confidence=resolution.snap_confidence,
        # AXIS A — identity is read-time promoted by the snap.
        corroboration_status=_promote_identity_on_snap(original),
        original_corroboration_status=original,
        canonical_extraction_method=method,
        canonical_corroboration_status=master_cs_wire,
        # AXIS B — inherited-metadata trust keyed off the MASTER's corroboration tier
        # (extraction_method only as the strict-is-None fallback) — NOT off the
        # promoted surface tier (the laundering-proof invariant).
        inherited_fields=render_inherited_fields(
            resolution.inherited_variant, master_cs, method, policy=trust_policy
        ),
        reason=resolution.reason,
    )


def authority_for_method(
    corroboration_status: object | None,
    extraction_method: str | None = None,
    *,
    trust_policy: TrustPolicy | None = None,
) -> str:
    """Convenience re-export: the ``fact`` / ``unverified`` authority of a master.

    ``corroboration_status`` is authoritative; ``extraction_method`` is the
    strict-is-None fallback (see :func:`kgspin_loom.snapping.trust.authority_of`).
    """
    return authority_of(corroboration_status, extraction_method, policy=trust_policy)
