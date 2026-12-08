"""Wilson lower-bound measurement module.

Computes the 95% Wilson score-interval lower bound on a success proportion. It is
the conservative readout for "what is the WORST-CASE precision consistent with this
graded sample" — the number the eval reports rather than the optimistic point
estimate.

The load-bearing rule is about WHAT goes into
``successes`` / ``n``:

    The bound is computed from a DIRECT SOURCE-TEXT AUDIT of a graded sample —
    ``n`` graded items and the count of human-confirmed TRUE POSITIVES among them.
    It is NEVER computed from "prediction matches the gold corpus."

Gold is a *sample*, not a census (the gold-data-sampling principle): an off-gold
shadow prediction is NOT automatically a false positive — it may be a correct
prediction about an entity the gold set simply never covered. Scoring against gold
overlap would systematically understate precision. So the shadow harness PRODUCES
the audit worklist (a stratified sample of predictions — see
:mod:`kgspin_loom.export.shadow_export`); a human grades each item against the
SOURCE TEXT; and THIS module computes the bound on those human verdicts.

Sanity check: 100 successes / 100 graded → LB ≈ 0.963.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist


def z_for_confidence(confidence: float = 0.95) -> float:
    """The two-sided z critical value for ``confidence`` (e.g. 0.95 → ≈1.95996)."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    return NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)


def wilson_lower_bound(successes: int, n: int, *, confidence: float = 0.95) -> float:
    """The Wilson score-interval LOWER bound for ``successes`` out of ``n``.

    ``successes`` is the count of HUMAN-AUDITED true positives; ``n`` is the
    graded sample size. Returns 0.0 for an empty sample (no evidence → no floor).

    The Wilson interval is well-behaved at the extremes (unlike the normal-
    approximation/Wald interval): for 100/100 it returns ≈0.963, not 1.0.
    """
    if n < 0 or successes < 0:
        raise ValueError("successes and n must be non-negative")
    if successes > n:
        raise ValueError(f"successes ({successes}) cannot exceed n ({n})")
    if n == 0:
        return 0.0
    z = z_for_confidence(confidence)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * ((p * (1.0 - p) / n + z2 / (4.0 * n * n)) ** 0.5)
    return (center - margin) / denom


@dataclass(frozen=True)
class GradedSample:
    """A human-audited graded sample and its Wilson lower bound.

    ``audited_true_positives`` is the count of predictions a human CONFIRMED correct
    by reading the source text — NOT the count that happened to overlap the gold
    corpus. ``graded_n`` is how many were graded.
    """

    audited_true_positives: int
    graded_n: int
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if self.audited_true_positives > self.graded_n:
            raise ValueError("audited_true_positives cannot exceed graded_n")
        if self.audited_true_positives < 0 or self.graded_n < 0:
            raise ValueError("counts must be non-negative")

    @property
    def point_estimate(self) -> float:
        """The (optimistic) observed precision — reported alongside, never instead."""
        return self.audited_true_positives / self.graded_n if self.graded_n else 0.0

    @property
    def lower_bound(self) -> float:
        """The conservative 95% Wilson lower bound — the headline precision number."""
        return wilson_lower_bound(
            self.audited_true_positives, self.graded_n, confidence=self.confidence
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "audited_true_positives": self.audited_true_positives,
            "graded_n": self.graded_n,
            "confidence": self.confidence,
            "point_estimate": round(self.point_estimate, 6),
            "wilson_lower_bound": round(self.lower_bound, 6),
            # explicit provenance of the inputs: never gold-overlap.
            "basis": "human-audited source-text true positives (NOT gold-overlap)",
        }
