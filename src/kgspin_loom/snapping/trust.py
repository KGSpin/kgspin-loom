"""Trust rendering — AXIS-B authority off the master's ``corroboration_status``.

Snap resolution splits two orthogonal axes:

  * **Axis A — identity.** *Which* master a surface bridges to. Governed by match
    precision (the EXACT matcher). An ``llm_derived`` master is a live snap target
    like any other master — the trust label does NOT block the bridge.
  * **Axis B — trust.** *Is the bridged metadata fact?* Governed HERE, by the
    **master's MUTABLE ``corroboration_status``**, which
    travels into the bridged view. A master at ``AUTHORITATIVE`` or ``CORROBORATED``
    (rank ≥ CORROBORATED) renders its inherited fields as ``fact``; a master at
    ``UNCORROBORATED`` / ``None`` renders ``unverified`` (fail-safe).

**``corroboration_status`` is consulted FIRST and authoritatively.** This retires
an earlier interim ``extraction_method`` gate: a present ``corroboration_status`` —
including a present ``UNCORROBORATED`` — is NEVER overridden by ``extraction_method``.
The birth-label is consulted ONLY as a **strict ``is None`` fallback** (when the
master carries no ``corroboration_status`` yet — a transitional state that retires
once population stamps it).

Both the corroboration check and the fallback are a **POSITIVE ALLOWLIST**, never a
``LIKE`` denylist: authority is granted only by an explicit rank-≥-CORROBORATED tier
or an allowlisted birth-label; everything else — ``UNCORROBORATED``, an
``llm_derived:%`` method, an unknown label, the empty string, ``None`` — is
``unverified``. A denylist is forbidden because it FAIL-OPENS on null.

The trust label is keyed off the **METADATA's OWN source label** (the master that
authored the inherited fields), NOT off the surface's promoted identity tier — the
invariant that protects against laundering under refactors: a
surface whose IDENTITY is read-time-promoted to ``CORROBORATED`` on snap still shows
its inherited llm-fabricated metadata as ``unverified``.

The product narrative: unverified data is surfaced AND labeled — never laundered
into fact, never suppressed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgspin_interface.graph_store import CorroborationStatus

from kgspin_loom.corroboration import coerce_corroboration_status

# The positive allowlist of AUTHORITATIVE birth-labels — the STRICT-is-None fallback
# for a master that carries no corroboration_status yet. WHICH extraction labels are
# registry-grade is DOMAIN knowledge, so loom ships an EMPTY allowlist: with no injection, an unstamped master is always ``unverified``
# (fail-safe). The deployment injects its authorities via
# ``TrustPolicy(authoritative_methods=...)``.
# A label is authoritative IFF it is a member of the injected frozenset (exact,
# case-sensitive — the port emits the bare wire value). Widening it is a
# deliberate, reviewed act, not a regex that drifts open.
AUTHORITATIVE_METHODS: frozenset[str] = frozenset()

# The two rendered authority labels.
FACT = "fact"
UNVERIFIED = "unverified"


@dataclass(frozen=True)
class TrustPolicy:
    """The injectable trust allowlist (the risk dial for AXIS B).

    Pure data so a Dry-Run sweep / a later widening can swap the allowlist without
    touching code. The default allowlist is EMPTY (loom names no authority; the
    deployment injects its registry-grade labels); the
    primary signal is the master's ``corroboration_status`` ladder.
    """

    authoritative_methods: frozenset[str] = field(default_factory=lambda: AUTHORITATIVE_METHODS)

    def authority_of(
        self,
        corroboration_status: object | None,
        extraction_method: str | None = None,
    ) -> str:
        """Render a master's authority as ``fact`` or ``unverified`` (AXIS B).

        ``corroboration_status`` is consulted FIRST and authoritatively: a present
        tier of rank ≥ ``CORROBORATED`` → ``fact``; a present ``UNCORROBORATED`` →
        ``unverified`` (NEVER overridden by the fallback). Only when it is ``None``
        (no tier stamped yet — coerced, so an unknown wire value is also ``None``) is
        ``extraction_method`` consulted via the injected allowlist. Fail-safe by
        construction: ``None`` corroboration + a non-allowlisted/absent method →
        ``unverified``. There is no path by which an unlabeled field becomes ``fact``.
        """
        cs = coerce_corroboration_status(corroboration_status)
        if cs is not None:
            return FACT if cs.rank >= CorroborationStatus.CORROBORATED.rank else UNVERIFIED
        # strict-is-None fallback: the interim birth-label allowlist
        method = (extraction_method or "").strip()
        return FACT if method in self.authoritative_methods else UNVERIFIED

    def is_authoritative(
        self,
        corroboration_status: object | None,
        extraction_method: str | None = None,
    ) -> bool:
        return self.authority_of(corroboration_status, extraction_method) == FACT


_DEFAULT_POLICY = TrustPolicy()


def default_trust_policy() -> TrustPolicy:
    """The process-wide default trust policy (corroboration ladder; EMPTY
    birth-label allowlist — the deployment injects its authorities)."""
    return _DEFAULT_POLICY


def authority_of(
    corroboration_status: object | None,
    extraction_method: str | None = None,
    *,
    policy: TrustPolicy | None = None,
) -> str:
    """``fact`` if the master's corroboration tier (or fallback method) is authoritative."""
    return (policy or _DEFAULT_POLICY).authority_of(corroboration_status, extraction_method)


@dataclass(frozen=True)
class TrustedField:
    """One inherited field, tagged with its rendered authority.

    The authority/``unverified`` flag propagates to EVERY inherited field — not just
    ``canonical_id`` — so a consumer can never read an ``llm_derived`` master's
    valuation without also reading that it is ``unverified``.
    """

    value: object
    authority: str  # FACT | UNVERIFIED

    @property
    def is_fact(self) -> bool:
        return self.authority == FACT

    @property
    def unverified(self) -> bool:
        return self.authority == UNVERIFIED

    def to_dict(self) -> dict:
        return {"value": self.value, "authority": self.authority}


def render_inherited_fields(
    variant: dict,
    corroboration_status: object | None,
    extraction_method: str | None = None,
    *,
    policy: TrustPolicy | None = None,
) -> dict[str, TrustedField]:
    """Stamp EVERY field of an inherited ``variant`` with the MASTER's authority.

    The whole variant inherits ONE authority (the master's corroboration tier governs
    the record), so a ``CORROBORATED``/``AUTHORITATIVE`` master's fields are all
    ``fact`` and an ``UNCORROBORATED`` master's fields (e.g. its valuation) are all
    ``unverified``. Keyed off the master's OWN labels (``corroboration_status`` first,
    ``extraction_method`` as the strict-is-None fallback) — NEVER off the snapped
    surface's promoted identity tier. Returns a NEW mapping
    field→:class:`TrustedField`; the input is not mutated (read-time, reversible).
    """
    authority = authority_of(corroboration_status, extraction_method, policy=policy)
    return {k: TrustedField(value=v, authority=authority) for k, v in (variant or {}).items()}
