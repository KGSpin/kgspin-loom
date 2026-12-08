"""Snap-precision audit protocol — precision vs SOURCE TEXT, 95% CI.

Precision must be DEFINED and must NOT be computed against
the gold sample (gold-data-sampling-principle — gold is for recall/coverage, never
for grading the system's own proposals). The audit protocol:

  1. Take a RANDOM sample of size ``n`` from the "propose" (snapped) decisions
     (:func:`sample_for_audit`, seeded → reproducible).
  2. A human auditor grades each against the **source text** that produced the
     surface — Agreed (the snap is correct), Disagreed (false bridge), or Ambiguous
     (the source is genuinely unclear). Verdicts land on
     ``Resolution.audit_result`` / ``audit_timestamp``.
  3. Precision = Agreed / (Agreed + Disagreed) — Ambiguous is EXCLUDED from the
     denominator — reported with a 95% Wilson confidence interval
     (:func:`precision_from_audit`).

Recall is a separate, gold-density-gated claim (:func:`recall_readout`): a recall
number is only reported when the gold slice for a predicate is dense enough; a
sparse slice is **Inconclusive**, never a confirmed null.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from kgspin_loom.snapping.models.resolution import AuditResult, Resolution

AUDIT_PROTOCOL = (
    "Random sample n of SNAPPED (propose) decisions, graded by a human against the "
    "SOURCE TEXT (NOT the gold sample). Precision = Agreed / (Agreed + Disagreed), "
    "Ambiguous excluded from the denominator, reported with a 95% Wilson CI. Recall "
    "is gold-density-gated: a sparse predicate slice is Inconclusive, not a null."
)

# Minimum gold rows for a predicate before a recall number is reportable (else
# Inconclusive). Conservative default; a deployment sets the final value per predicate.
MIN_GOLD_DENSITY = 30


def sample_for_audit(
    resolutions: list[Resolution], n: int, *, seed: int = 13
) -> list[Resolution]:
    """A reproducible random sample of the SNAPPED decisions, for human audit.

    Samples only proposals that actually snapped (precision is about the snaps we
    propose). Deterministic for a given ``seed`` so an audit is reproducible.
    """
    snapped = [r for r in resolutions if r.snapped]
    if n >= len(snapped):
        return list(snapped)
    rng = random.Random(seed)
    return rng.sample(snapped, n)


def wilson_interval(successes: int, total: int, *, z: float = 1.96) -> tuple[float, float]:
    """95% (z=1.96) Wilson score interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1 + z2 / total
    centre = (p + z2 / (2 * total)) / denom
    margin = (z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total))) / denom
    return (round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4))


@dataclass
class PrecisionReadout:
    n_audited: int
    agreed: int
    disagreed: int
    ambiguous: int
    precision: float | None       # None when denominator (agreed+disagreed) is 0
    ci_low: float | None
    ci_high: float | None
    note: str = ""


def precision_from_audit(audited: list[Resolution]) -> PrecisionReadout:
    """Precision + 95% Wilson CI from audited proposals (Ambiguous excluded)."""
    agreed = sum(1 for r in audited if r.audit_result is AuditResult.AGREED)
    disagreed = sum(1 for r in audited if r.audit_result is AuditResult.DISAGREED)
    ambiguous = sum(1 for r in audited if r.audit_result is AuditResult.AMBIGUOUS)
    denom = agreed + disagreed
    if denom == 0:
        return PrecisionReadout(
            n_audited=len(audited), agreed=agreed, disagreed=disagreed,
            ambiguous=ambiguous, precision=None, ci_low=None, ci_high=None,
            note="no graded (Agreed/Disagreed) verdicts yet — run the human audit",
        )
    lo, hi = wilson_interval(agreed, denom)
    return PrecisionReadout(
        n_audited=len(audited), agreed=agreed, disagreed=disagreed,
        ambiguous=ambiguous, precision=round(agreed / denom, 4),
        ci_low=lo, ci_high=hi,
        note="precision graded vs SOURCE TEXT; gold NOT used (gold-data-sampling-principle)",
    )


# ── dry-run blast-radius (emitted before any live snap) ──────────────────────
def blast_radius(resolutions: list[Resolution]) -> dict:
    """The dry-run blast-radius over a propose pass — counts, NOT a live write.

    Emitted before any snap lands so the impact is visible up front:
    how many surfaces were evaluated, how many SNAPPED, how many were rejected as
    ``ambiguous`` (an identity-key collision — a false bridge avoided), and how many
    simply found no master. ``by_method`` breaks the snaps down by snap_method so the
    live-EXACT vs gated-FUZZY split is auditable at a glance.
    """
    snapped = [r for r in resolutions if r.snapped]
    ambiguous = [
        r for r in resolutions
        if not r.snapped and r.reason == "ambiguous_identity_collision"
    ]
    no_snap = [
        r for r in resolutions
        if not r.snapped and r.reason != "ambiguous_identity_collision"
    ]
    by_method: dict[str, int] = {}
    for r in snapped:
        by_method[r.snap_method] = by_method.get(r.snap_method, 0) + 1
    return {
        "candidates": len(resolutions),
        "snaps": len(snapped),
        "ambiguous": len(ambiguous),
        "no_snap": len(no_snap),
        "by_method": by_method,
        # surfaces that saw ≥1 candidate but did not snap (active rejection)
        "rejected_with_candidates_seen": sum(
            1 for r in no_snap if r.candidates_seen > 0
        ),
    }


# ── precision STRATIFIED by snap_method ───────────────────────────────────────
def stratified_precision(audited: list[Resolution]) -> dict[str, PrecisionReadout]:
    """Per-snap_method precision + 95% CI — transparency + the fuzzy-promotion gate.

    Report precision per stratum (``exact:ticker`` / ``exact:cik`` /
    ``exact:strong_alias`` / ``exact:name`` / ``fuzzy:name``), each with its OWN n +
    95% Wilson CI. The live EXACT sub-tiers land live regardless (the trust label
    bounds the harm of an identity miss to clearly-``unverified`` data); the stratified
    readout surfaces where exact-NAME precision is weak (the name tripwire —
    if the name/alias stratum falls below the precision bar it flips back to gated) and is
    the gate FUZZY must clear before it ships. Reuses :func:`precision_from_audit`
    per stratum — does not reinvent the calibrated matcher.
    """
    by_method: dict[str, list[Resolution]] = {}
    for r in audited:
        by_method.setdefault(r.snap_method, []).append(r)
    return {method: precision_from_audit(rs) for method, rs in by_method.items()}


def recall_readout(predicate: str, gold_rows: int, recovered: int) -> dict:
    """Gold-density-gated recall: Inconclusive when the gold slice is too sparse."""
    if gold_rows < MIN_GOLD_DENSITY:
        return {
            "predicate": predicate, "gold_density": gold_rows,
            "recall": None, "status": "Inconclusive",
            "note": f"gold density {gold_rows} < {MIN_GOLD_DENSITY}; sparse slice is "
                    "Inconclusive, not a confirmed null",
        }
    return {
        "predicate": predicate, "gold_density": gold_rows,
        "recall": round(recovered / gold_rows, 4), "status": "Reported",
    }
