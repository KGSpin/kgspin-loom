"""Holistic confidence scorer — compute-once at ``resolve_view``.

ONE holistic confidence score per **entity** and per **relationship**, computed
**once at the render-once seam** (:func:`kgspin_loom.engine.assembly.resolve_view`)
as a deterministic function of recorded factors, carried with its full factor
breakdown. This is **Layer A** — the deterministic composition — plus the **calibration
hook** (Layer B), a pass-through identity map reserved for a future calibration map.

Composition (the governed model):

  * **Entity** — ``P_entity = P_exists × P_snap_chain`` where
    ``P_exists = noisyOR over INDEPENDENT sources`` (``1 − ∏(1−pᵢ)``;
    independence-deduped first — :mod:`kgspin_loom.corroboration`) and
    ``P_snap_chain`` is the snap-chain's compounded confidence
    (:meth:`kgspin_loom.snapping.snap_chain.SnapChain.compounded_confidence`,
    PRODUCT mode; an alias/exact hop is ``≈0.99`` not ``1.0`` — a borrow across an
    ER bridge; a fuzzy hop is its similarity). No snap → ``1.0`` (the node owns its
    identity directly).
  * **Relationship** — ``P_rel = min(P_endpoints, P_rel_corrob) × P_rel_ext`` with
    ``P_endpoints = P_entity(A) × P_entity(B)``, a **hard weakest-link cap**: a
    relationship can never be more certain than its least-certain endpoint. The
    invariant ``rel_score ≤ min(endpoint scores)`` is enforced explicitly here (and
    tested) — guaranteed by construction, but clamped defensively so no future
    calibration can break it.

**Identity axis ONLY**: the inputs are snap / corroboration /
extraction / authority. ``verification_status`` (the edge-CLAIM did-it-turn-out-true
axis) is NOT a parameter and is NEVER merged in.

**Rails** (fail-safe): a NULL / missing factor reads as conservative —
a single uncorroborated source sits at the neutral :data:`DEFAULT_SOURCE_PRIOR`,
never ``1.0``. :func:`recompute_score` re-derives the stored score from the stored
factors so a reconciliation sweep can prove ``stored_score == scorer(stored_factors)``.

Pure data + arithmetic — no I/O, no store, no model backend ($0). DB-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgspin_loom.corroboration import (
    Corroborator,
    clamp01,
    coerce_corroboration_status,
    dedupe_independent,
    noisy_or,
)

# NOTE: ``kgspin_loom.snapping.snap_chain`` is imported LAZILY inside
# :func:`snap_chain_confidence` — the ``snapping`` package ``__init__`` pulls in
# ``bridged_view`` which imports ``engine.assembly``, so a top-level import here would
# form an assembly → holistic_scorer → snapping → assembly import cycle. The snap_chain
# module itself is pure-arithmetic and cheap to import on first score.

# The scorer's identity stamp — carried on every score so a stored value is
# reproducible against the exact composition that produced it (and a re-score with a
# newer version is detectable). Bump on ANY change to the composition.
SCORER_VERSION = "holistic-layerA-v1"

# The pipeline generation stamp carried in the calibration key (phase-2 maps key on it).
PIPELINE_VERSION = "phase1"

# Conservative per-source existence prior: a single, uncorroborated source asserting an
# entity sits at this NEUTRAL floor — never 1.0 (the NULL/missing rail). Noisy-OR over
# additional INDEPENDENT sources raises it (2 → 0.75, 3 → 0.875). Phase-2 calibration
# replaces this flat prior with a learned per-method prior.
DEFAULT_SOURCE_PRIOR = 0.5

# Conservative extraction-confidence default when a relationship row records none —
# never 1.0 (the rail). Phase-2 calibration tunes this per extraction_method.
DEFAULT_EXTRACTION_CONF = 0.5

# The per-hop snap confidence of an EXACT / alias IDENTITY snap — ``≈0.99 not 1.0``:
# even an exact identity match is a borrow across an ER bridge, so it
# is never fully certain. A fuzzy hop uses its recorded similarity instead.
ALIAS_SNAP_CONFIDENCE = 0.99

# Phase-1 snap-boundary decay. Held at 1.0 so a single alias hop contributes EXACTLY
# ALIAS_SNAP_CONFIDENCE ("alias hop ≈0.99 not 1.0"); an
# additional per-boundary decay (< 1.0) is a phase-2 calibration knob.
SNAP_PER_HOP_DECAY = 1.0

# Reconciliation tolerance — float composition is exact to well within this; a drift
# above it means the stored score was NOT produced by this scorer over its factors.
RECONCILE_EPSILON = 1e-9


# ---------------------------------------------------------------------------
# Calibration hook (Layer B) — pass-through identity map until phase 2
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CalibrationMap:
    """The Layer-B calibration hook — maps a raw Layer-A score to a calibrated one.

    Keyed by ``{extraction_method, pipeline_version, predicate}`` (the strata a future
    calibration would use). Phase 1 ships the **identity** map: ``apply``
    returns the raw score unchanged (pass-through), so the wiring + the stored
    calibration-key breadcrumb exist now and phase 2 only fills ``table``.
    """

    table: dict = field(default_factory=dict)

    def apply(self, raw: float, key: dict) -> float:
        """Calibrated score for ``raw`` under ``key`` — identity until ``table`` is filled."""
        entry = self.table.get(_calibration_key_tuple(key))
        if entry is None:
            return clamp01(raw)  # pass-through (phase 1)
        # phase-2 shape: a linear (slope, intercept) per stratum. Defensive, unused now.
        slope = float(entry.get("slope", 1.0))
        intercept = float(entry.get("intercept", 0.0))
        return clamp01(slope * raw + intercept)


# The phase-1 default — a shared pass-through instance (no per-call allocation).
IDENTITY_CALIBRATION = CalibrationMap()


def _calibration_key_tuple(key: dict) -> tuple:
    return (
        key.get("extraction_method"),
        key.get("pipeline_version"),
        key.get("predicate"),
    )


def calibration_key(
    *, extraction_method=None, predicate=None, pipeline_version: str = PIPELINE_VERSION
) -> dict:
    """The Layer-B stratum key carried in ``score_factors`` (phase-2 calibrates on it)."""
    return {
        "extraction_method": extraction_method,
        "pipeline_version": pipeline_version,
        "predicate": predicate,
    }


# ---------------------------------------------------------------------------
# Score value objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Score:
    """One holistic score: the calibrated ``confidence_score`` + its traceable factors.

    ``confidence_score`` is the served value (calibrated; == ``raw_score`` in phase 1).
    ``raw_score`` is the Layer-A composition. ``factors`` is the full breakdown
    (:meth:`recompute_score` re-derives the score from it — the reconciliation contract).
    """

    confidence_score: float
    raw_score: float
    factors: dict


# ---------------------------------------------------------------------------
# Snap-chain factor (P_snap_chain)
# ---------------------------------------------------------------------------
def _snap_hop_confidence(snap_method, snap_confidence) -> float | None:
    """The per-hop snap confidence for a single identity snap (``None`` ⇒ no snap).

    A fuzzy hop contributes its recorded similarity; an exact / alias hop contributes
    :data:`ALIAS_SNAP_CONFIDENCE` (``≈0.99``, never 1.0). ``snap_method`` of
    ``None`` / ``""`` / ``"none"`` means the node owns its identity directly (no hop).
    """
    method = (snap_method or "none").strip().lower()
    if method in ("", "none"):
        return None
    if method.startswith("fuzzy"):
        # fuzzy hop = its similarity (the recorded match score); conservative if absent.
        return clamp01(snap_confidence if snap_confidence is not None else DEFAULT_EXTRACTION_CONF)
    # exact / alias identity hop — capped at ALIAS_SNAP_CONFIDENCE (≈0.99 not 1.0).
    if snap_confidence is None:
        return ALIAS_SNAP_CONFIDENCE
    return min(ALIAS_SNAP_CONFIDENCE, clamp01(snap_confidence))


def snap_chain_confidence(snap_method=None, snap_confidence=None) -> tuple[float, dict]:
    """``P_snap_chain`` for a node's identity + the factor breakdown.

    Builds a single-hop :class:`SnapChain` when the node snapped and compounds it via
    :meth:`SnapChain.compounded_confidence` (PRODUCT mode), so the snap-chain decay
    model is the one source of truth. No snap → ``1.0`` (an empty
    chain — the node owns its identity directly).
    """
    from kgspin_loom.snapping.snap_chain import (
        COMPOUND_PRODUCT,
        SnapChain,
        SnapEdge,
        SnapEvidence,
    )

    hop_p = _snap_hop_confidence(snap_method, snap_confidence)
    if hop_p is None:
        return 1.0, {"hops": 0, "per_hop": [], "snap_method": None, "mode": COMPOUND_PRODUCT}
    chain = SnapChain(
        edges=(
            SnapEdge(
                source_entity="",
                master_entity="",
                generation=0,
                match_evidence=SnapEvidence(
                    snap_method=str(snap_method or ""), matched_surface="", master_id=""
                ),
                snap_confidence=hop_p,
            ),
        )
    )
    p = chain.compounded_confidence(mode=COMPOUND_PRODUCT, per_hop_decay=SNAP_PER_HOP_DECAY)
    return p, {
        "hops": chain.hops,
        "per_hop": [hop_p],
        "snap_method": snap_method,
        "mode": COMPOUND_PRODUCT,
        "per_hop_decay": SNAP_PER_HOP_DECAY,
    }


# ---------------------------------------------------------------------------
# Entity scorer  (P_entity = P_exists × P_snap_chain)
# ---------------------------------------------------------------------------
def score_entity(
    *,
    corroborators,
    snap_method=None,
    snap_confidence=None,
    born_status=None,
    extraction_method=None,
    calibration: CalibrationMap = IDENTITY_CALIBRATION,
) -> Score:
    """The holistic confidence of ONE entity (identity-axis only).

    ``corroborators`` is the per-source existence evidence — each a
    :class:`~kgspin_loom.corroboration.Corroborator` ``(independence_key, p)``. They
    are independence-deduped (syndicated copies → one, ``max(p)``) then combined with
    noisy-OR into ``P_exists``; the snap chain contributes ``P_snap_chain``. With NO
    corroborator the entity sits at the conservative :data:`DEFAULT_SOURCE_PRIOR`
    (never 1.0). ``born_status`` is recorded as the **authority** factor (carried, not
    composed — the AUTHORITATIVE floor lives on the discrete tier). ``verification_status``
    is intentionally absent (never merged).
    """
    independent = dedupe_independent(corroborators)
    p_exists = noisy_or([c.p for c in independent]) if independent else DEFAULT_SOURCE_PRIOR
    p_snap, snap_factors = snap_chain_confidence(snap_method, snap_confidence)
    raw = p_exists * p_snap

    cal_key = calibration_key(extraction_method=extraction_method)
    confidence = calibration.apply(raw, cal_key)
    authority = coerce_corroboration_status(born_status)
    factors = {
        "kind": "entity",
        "scorer_version": SCORER_VERSION,
        "p_exists": p_exists,
        "p_snap_chain": p_snap,
        "snap_chain": snap_factors,
        "independent_corroborators": [
            {"independence_key": c.independence_key, "p": clamp01(c.p), "label": c.label}
            for c in independent
        ],
        "independent_corroborator_count": len(independent),
        "extraction_method": extraction_method,
        "authority": str(authority) if authority is not None else None,
        "calibration": {"key": cal_key, "applied": "identity"},
    }
    return Score(confidence_score=confidence, raw_score=raw, factors=factors)


# ---------------------------------------------------------------------------
# Relationship scorer  (P_rel = min(P_endpoints, P_rel_corrob) × P_rel_ext)
# ---------------------------------------------------------------------------
def score_relationship(
    *,
    endpoint_a_score: float,
    endpoint_b_score: float,
    corroborators=(),
    extraction_confidence=None,
    predicate=None,
    extraction_method=None,
    calibration: CalibrationMap = IDENTITY_CALIBRATION,
) -> Score:
    """The holistic confidence of ONE relationship — a hard weakest-link cap.

    ``P_endpoints = P_entity(A) × P_entity(B)``; ``P_rel_corrob`` is the noisy-OR over
    the edge's INDEPENDENT corroborating documents (independence-deduped); ``P_rel_ext``
    is the edge's own extraction confidence (conservative default when absent).
    ``P_rel = min(P_endpoints, P_rel_corrob) × P_rel_ext`` — and the result is clamped
    to ``min(endpoint scores)`` so the invariant **rel ≤ min(endpoint)** holds
    unconditionally (guaranteed by construction; the explicit clamp is the defensive
    rail no future calibration can defeat).
    """
    p_a = clamp01(endpoint_a_score)
    p_b = clamp01(endpoint_b_score)
    p_endpoints = p_a * p_b
    endpoint_cap = min(p_a, p_b)

    independent = dedupe_independent(corroborators)
    if independent:
        p_rel_corrob = noisy_or([c.p for c in independent])
    else:
        # no INDEPENDENT corroborating document → fall back to the edge's own
        # extraction confidence (conservative default when that too is absent).
        p_rel_corrob = clamp01(
            extraction_confidence if extraction_confidence is not None else DEFAULT_EXTRACTION_CONF
        )
    p_rel_ext = clamp01(
        extraction_confidence if extraction_confidence is not None else DEFAULT_EXTRACTION_CONF
    )

    raw = min(p_endpoints, p_rel_corrob) * p_rel_ext
    # HARD weakest-link cap (the invariant) — applied LAST so it dominates everything.
    raw = min(raw, endpoint_cap)

    cal_key = calibration_key(extraction_method=extraction_method, predicate=predicate)
    confidence = min(calibration.apply(raw, cal_key), endpoint_cap)  # invariant survives calibration
    factors = {
        "kind": "relationship",
        "scorer_version": SCORER_VERSION,
        "p_endpoints": p_endpoints,
        "p_endpoint_a": p_a,
        "p_endpoint_b": p_b,
        "endpoint_cap": endpoint_cap,
        "p_rel_corrob": p_rel_corrob,
        "p_rel_ext": p_rel_ext,
        "independent_corroborators": [
            {"independence_key": c.independence_key, "p": clamp01(c.p), "label": c.label}
            for c in independent
        ],
        "independent_corroborator_count": len(independent),
        "extraction_method": extraction_method,
        "predicate": predicate,
        "calibration": {"key": cal_key, "applied": "identity"},
    }
    return Score(confidence_score=confidence, raw_score=raw, factors=factors)


# ---------------------------------------------------------------------------
# Reconciliation — recompute the stored score from its stored factors
# ---------------------------------------------------------------------------
def recompute_score(factors: dict, *, calibration: CalibrationMap = IDENTITY_CALIBRATION) -> float:
    """Re-derive the served score from a stored ``score_factors`` breakdown.

    The reconciliation contract: ``stored_score == recompute_score(stored_factors)``.
    A drift means the stored value was NOT produced by this scorer over those factors
    (a bug, a tampered store, or a stale ``scorer_version``). Pure function of the
    recorded composition inputs — no graph access.
    """
    kind = factors.get("kind")
    if kind == "entity":
        raw = clamp01(factors.get("p_exists")) * clamp01(factors.get("p_snap_chain"))
        cal_key = (factors.get("calibration") or {}).get("key") or {}
        return calibration.apply(raw, cal_key)
    if kind == "relationship":
        p_endpoints = clamp01(factors.get("p_endpoints"))
        p_rel_corrob = clamp01(factors.get("p_rel_corrob"))
        p_rel_ext = clamp01(factors.get("p_rel_ext"))
        endpoint_cap = clamp01(factors.get("endpoint_cap"))
        raw = min(min(p_endpoints, p_rel_corrob) * p_rel_ext, endpoint_cap)
        cal_key = (factors.get("calibration") or {}).get("key") or {}
        return min(calibration.apply(raw, cal_key), endpoint_cap)
    raise ValueError(f"unknown score_factors kind: {kind!r}")


def reconcile_view(
    view: dict,
    *,
    audit_sink=None,
    run_id: str = "",
    epsilon: float = RECONCILE_EPSILON,
) -> dict:
    """Sweep a scored ``resolve_view`` payload: ``stored_score == scorer(stored_factors)``.

    Recomputes every node's and edge's ``confidence_score`` from its stored
    ``score_factors`` and counts drifts (``|stored − recomputed| > epsilon``). When an
    ``audit_sink`` is given, each drift is appended as an immutable forensic record
    (the audit trail). Returns
    ``{checked, drift_count, drifts:[…]}``.
    """
    drifts: list[dict] = []
    checked = 0
    for kind, items, id_key in (
        ("entity", view.get("nodes", []), "id"),
        ("relationship", view.get("edges", []), None),
    ):
        for item in items:
            factors = item.get("score_factors")
            if not factors:
                continue
            checked += 1
            stored = item.get("confidence_score")
            recomputed = recompute_score(factors)
            if stored is None or abs(float(stored) - recomputed) > epsilon:
                ident = (
                    item.get(id_key)
                    if id_key
                    else f"{item.get('from')}|{item.get('predicate')}|{item.get('to')}"
                )
                drift = {
                    "kind": kind,
                    "id": ident,
                    "stored_score": stored,
                    "recomputed_score": recomputed,
                    "scorer_version": factors.get("scorer_version"),
                }
                drifts.append(drift)
                if audit_sink is not None:
                    audit_sink.append({
                        "kind": "score_drift",
                        "run_id": run_id,
                        "item_kind": drift["kind"],
                        "id": drift["id"],
                        "stored_score": drift["stored_score"],
                        "recomputed_score": drift["recomputed_score"],
                        "scorer_version": drift["scorer_version"],
                    })
    return {"checked": checked, "drift_count": len(drifts), "drifts": drifts}
