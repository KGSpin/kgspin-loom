"""Corroboration-vocabulary migration helpers.

loom splits the historically conflated ``verification_status`` into two
ORTHOGONAL trust axes:

  * the **entity-grain identity-corroboration tier** — *how corroborated is this
    node's identity?* — the real, queryable trust field. It is renamed here from the
    old ``verification_status`` vocabulary onto the interface's ordered
    :class:`~kgspin_interface.graph_store.CorroborationStatus` ladder
    (``corroboration_status`` on entities; a denormalized ``corroboration_status``
    projection on edges), and

  * the **reserved edge-CLAIM** ``verification_status`` — *did this claim turn out
    true?* — an entirely separate axis that lives in
    :mod:`kgspin_loom.provenance.contract` and is LEFT UNTOUCHED by this migration
    (uppercase enum ``UNVERIFIED`` / ``VERIFIED_SUPPORTED`` / ``VERIFIED_INCORRECT``).

This module is the single home for the rename's value mapping. It reuses the
interface ``CorroborationStatus`` enum + its shared :attr:`rank` (the one ordering
source of truth — never an alphabetical wire-string sort) and pins the
migration mapping from the old conflated vocabulary::

    unverified   -> UNCORROBORATED
    corroborated -> CORROBORATED
    verified     -> AUTHORITATIVE

DB-agnostic: no storage / surrealdb import. Pure value translation.

----

**Independence-deduplication.**

The holistic confidence scorer combines corroborating signals with a **noisy-OR**
(``1 − ∏(1−pᵢ)``). Noisy-OR is only sound over **independent** evidence — counting
the SAME wire story republished by twenty outlets as twenty independent confirmations
is false-positive reinforcement (a relationship-copy guard, in probability
form). So before the noisy-OR the corroborators are **collapsed by independence key**:
non-independent copies (same source-doc cluster / publisher / extraction path,
same-span repeats) count **once**, contributing ``max(pᵢ)`` — the strongest single
copy, never the inflated product. :func:`dedupe_independent` is that collapse;
:func:`noisy_or` is the combiner over the surviving INDEPENDENT set. Pure arithmetic,
no storage import.
"""

from __future__ import annotations

from dataclasses import dataclass

from kgspin_interface.graph_store import CorroborationStatus

# The canonical column / metadata key (entities + the edge projection).
CORROBORATION_KEY = "corroboration_status"
# The deprecated key kept as a TRANSITIONAL wire ALIAS for existing readers
# until they migrate to CORROBORATION_KEY. NOT the
# reserved edge-claim of the same spelling (that one is provenance.contract's enum).
LEGACY_CORROBORATION_KEY = "verification_status"

# Migration mapping: the OLD conflated vocabulary → the ladder.
_LEGACY_TO_LADDER: dict[str, CorroborationStatus] = {
    "unverified": CorroborationStatus.UNCORROBORATED,
    "corroborated": CorroborationStatus.CORROBORATED,
    "verified": CorroborationStatus.AUTHORITATIVE,
}

# The inverse (ladder → OLD wire string) for the transitional serialize alias.
_LADDER_TO_LEGACY: dict[CorroborationStatus, str] = {
    CorroborationStatus.UNCORROBORATED: "unverified",
    CorroborationStatus.CORROBORATED: "corroborated",
    CorroborationStatus.AUTHORITATIVE: "verified",
}


def coerce_corroboration_status(value: object) -> CorroborationStatus | None:
    """Coerce any inbound corroboration value to a :class:`CorroborationStatus`.

    Accepts an already-typed enum member, a NEW ladder wire value
    (``"uncorroborated"`` / ``"corroborated"`` / ``"authoritative"``), or a LEGACY
    value (``"unverified"`` / ``"corroborated"`` / ``"verified"``). ``None`` /
    ``""`` / an unknown label return ``None`` — the fail-safe sentinel that the
    consumers treat as ``UNCORROBORATED`` (below any floor; never silently
    authoritative).
    """
    if value is None:
        return None
    if isinstance(value, CorroborationStatus):
        return value
    s = str(value).strip().lower()
    if not s:
        return None
    if s in _LEGACY_TO_LADDER:
        return _LEGACY_TO_LADDER[s]
    try:
        return CorroborationStatus(s)
    except ValueError:
        return None  # unknown label → None ≡ UNCORROBORATED (fail-safe)


def to_corroboration_wire(value: object) -> str | None:
    """The NEW ladder wire string for any inbound value (or ``None``)."""
    cs = coerce_corroboration_status(value)
    return str(cs) if cs is not None else None


def to_legacy_wire(value: object) -> str | None:
    """The DEPRECATED (old) wire string for any inbound value (or ``None``).

    Used ONLY for the transitional serialize alias: a NEW
    ``corroboration_status`` is mirrored onto the deprecated ``verification_status``
    key with its OLD wire value so byte-for-byte-stable existing readers keep working
    until they migrate. A value that does not map (unknown / None) returns ``None``.
    """
    cs = coerce_corroboration_status(value)
    return _LADDER_TO_LEGACY[cs] if cs is not None else None


# ---------------------------------------------------------------------------
# Independence-deduplication + noisy-OR
# ---------------------------------------------------------------------------


def clamp01(p: object) -> float:
    """Coerce any value into ``[0.0, 1.0]``; ``None``/non-numeric → ``0.0`` (fail-safe).

    The probability rail: a missing / malformed factor reads as zero contribution
    (never a silent ``1.0`` — the conservative floor the scorer leans on).
    """
    if p is None:
        return 0.0
    try:
        v = float(p)
    except (TypeError, ValueError):
        return 0.0
    if v != v:  # NaN
        return 0.0
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


@dataclass(frozen=True)
class Corroborator:
    """One corroborating signal: a probability ``p`` carried with its INDEPENDENCE key.

    Two corroborators that share an ``independence_key`` are NOT independent (the same
    source-doc cluster / publisher / extraction path / span) — they collapse to one in
    :func:`dedupe_independent`. ``label`` is an optional human/trace tag (e.g. the
    ``source_graph_id``) carried into ``score_factors`` so the breakdown is auditable.
    """

    independence_key: str
    p: float
    label: str | None = None


def dedupe_independent(corroborators) -> list[Corroborator]:
    """Collapse non-independent corroborators to ONE per key, keeping ``max(pᵢ)``.

    The noisy-OR foundation: syndicated / copied / same-span repeats share an
    ``independence_key`` and count ONCE, contributing the strongest single copy's
    probability (``max``), never the inflated product of the copies. Returns the
    surviving INDEPENDENT set, deterministically ordered by ``independence_key``.
    """
    best: dict[str, Corroborator] = {}
    for c in corroborators:
        cur = best.get(c.independence_key)
        if cur is None or clamp01(c.p) > clamp01(cur.p):
            best[c.independence_key] = c
    return [best[k] for k in sorted(best)]


def noisy_or(probs) -> float:
    """``1 − ∏(1−pᵢ)`` over INDEPENDENT probabilities (the corroboration combiner).

    Each independent signal can only RAISE the combined probability; an empty set →
    ``0.0`` (no evidence). Inputs are clamped to ``[0,1]`` (the fail-safe rail). Sound
    ONLY over an independence-deduped set — call :func:`dedupe_independent` first.
    """
    product = 1.0
    for p in probs:
        product *= 1.0 - clamp01(p)
    return 1.0 - product
