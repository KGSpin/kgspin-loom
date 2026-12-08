"""Champion-challenger divergence logger.

Audits the baseline (champion — e.g. the fastText predictor) against the SLM judge
(challenger) on every shadow prediction, for A/B signal analysis.

The load-bearing rule: **do NOT log only the
divergences.** Discarding the agreement set destroys the denominator — without it
you cannot compute system-level precision/recall or the base rate, and the A/B
signal becomes uninterpretable. So this logger RETAINS the agreement set:

  * always as rigorous **aggregate counts** (``n_agree`` / ``n_diverge`` /
    ``n_total``), and
  * optionally as **sampled instances** (up to ``agreement_sample_size``), so an
    auditor can inspect agreements, not just divergences.

Divergences are still kept in full (they are the rare, interesting class). Records
are de-duplicated on ``prediction_id`` so a resumed replay never double-counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


def _norm(master_id: Optional[str]) -> Optional[str]:
    """Normalize a master id for comparison (empty string ≡ abstention ≡ None)."""
    if master_id is None:
        return None
    s = str(master_id).strip()
    return s or None


@dataclass(frozen=True)
class ComparisonRecord:
    """One champion-vs-challenger comparison (divergent or agreeing)."""

    surface: str
    champion_master_id: Optional[str]
    challenger_master_id: Optional[str]
    agreed: bool
    challenger_confidence: float = 0.0
    prediction_id: str = ""
    entity_type: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "champion_master_id": self.champion_master_id,
            "challenger_master_id": self.challenger_master_id,
            "agreed": self.agreed,
            "challenger_confidence": self.challenger_confidence,
            "prediction_id": self.prediction_id,
            "entity_type": self.entity_type,
        }


@dataclass
class DivergenceLogger:
    """Records champion-vs-challenger comparisons, retaining the agreement set.

    ``agreement_sample_size`` caps how many agreeing INSTANCES are retained for
    inspection (0 = aggregate counts only — the denominator is preserved either
    way). Divergences are always retained in full.
    """

    agreement_sample_size: int = 50
    n_total: int = 0
    n_agree: int = 0
    n_diverge: int = 0
    _divergences: dict[str, ComparisonRecord] = field(default_factory=dict)
    _agreement_sample: dict[str, ComparisonRecord] = field(default_factory=dict)
    _seen: set[str] = field(default_factory=set)

    def record(
        self,
        *,
        surface: str,
        champion_master_id: Optional[str],
        challenger_master_id: Optional[str],
        challenger_confidence: float = 0.0,
        prediction_id: str = "",
        entity_type: str = "",
    ) -> ComparisonRecord:
        """Record one comparison. Idempotent on ``prediction_id`` (when supplied)."""
        agreed = _norm(champion_master_id) == _norm(challenger_master_id)
        rec = ComparisonRecord(
            surface=surface,
            champion_master_id=champion_master_id,
            challenger_master_id=challenger_master_id,
            agreed=agreed,
            challenger_confidence=float(challenger_confidence or 0.0),
            prediction_id=prediction_id,
            entity_type=entity_type,
        )
        # idempotency: a resumed replay re-recording the same id is a no-op.
        if prediction_id:
            if prediction_id in self._seen:
                return rec
            self._seen.add(prediction_id)

        self.n_total += 1
        if agreed:
            self.n_agree += 1  # preserve the denominator — count EVERY agreement
            if len(self._agreement_sample) < self.agreement_sample_size:
                key = prediction_id or f"agree:{self.n_total}"
                self._agreement_sample[key] = rec
        else:
            self.n_diverge += 1
            key = prediction_id or f"diverge:{self.n_total}"
            self._divergences[key] = rec
        return rec

    # -- reads -------------------------------------------------------------
    def divergences(self) -> list[ComparisonRecord]:
        """Every divergent comparison (the rare, interesting class)."""
        return list(self._divergences.values())

    def agreement_sample(self) -> list[ComparisonRecord]:
        """A bounded sample of AGREEING comparisons (not discarded)."""
        return list(self._agreement_sample.values())

    @property
    def agreement_rate(self) -> float:
        return self.n_agree / self.n_total if self.n_total else 0.0

    @property
    def divergence_rate(self) -> float:
        return self.n_diverge / self.n_total if self.n_total else 0.0

    def summary(self) -> dict[str, Any]:
        """The A/B readout: aggregate counts (the denominator) + retained instances."""
        return {
            "n_total": self.n_total,
            "n_agree": self.n_agree,  # the AGREEMENT denominator
            "n_diverge": self.n_diverge,
            "agreement_rate": round(self.agreement_rate, 4),
            "divergence_rate": round(self.divergence_rate, 4),
            "divergences": [r.to_dict() for r in self.divergences()],
            "agreement_sample": [r.to_dict() for r in self.agreement_sample()],
            "agreement_sample_size_cap": self.agreement_sample_size,
        }
