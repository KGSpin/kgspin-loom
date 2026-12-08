"""Forensic merge-lineage receipt schema.

The receipt is the IMMUTABLE forensic record of why a merge happened — consumed by
a client's "why-merged" panel and by a downstream tuning tool. loom does not COMPUTE
any of these fields (its join path makes no model calls);
core's cascade produces the receipt and hands it to loom's persistence seam, which
stores it opaquely. This module is the CONTRACT for that shape + its validation.

The load-bearing rule: **a calibrated confidence is
meaningless without its calibration context.** A bare ``0.97`` is uninterpretable —
0.97 under which model, which model version, which cascade, which calibration map?
So :class:`MergeReceipt` ENFORCES that whenever ``calibrated_confidence`` is set,
the full context (``model_id`` + ``model_hash`` + ``cascade_version`` +
``calibration_map_id``) is present. A confidence without its context raises — the
binding is structural, not a convention the writer must remember.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class LineageReceiptError(ValueError):
    """Raised when a merge receipt violates the confidence↔context binding."""


@dataclass(frozen=True)
class CandidateScore:
    """One candidate master the cascade scored for this merge (forensic detail).

    ``canonical_id`` is the candidate it considered; ``score`` the raw (un-calibrated)
    cascade score; ``tier`` the stage that produced it (``exact`` / ``strong_alias`` /
    ``fuzzy`` / ``learned``); ``chosen`` marks the winner. The full candidate set is
    kept (not just the winner) so an auditor can see the runner-up margin.
    """

    canonical_id: str
    score: float
    tier: str = ""
    chosen: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_id": self.canonical_id,
            "score": self.score,
            "tier": self.tier,
            "chosen": self.chosen,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CandidateScore":
        return cls(
            canonical_id=d["canonical_id"],
            score=float(d.get("score", 0.0)),
            tier=d.get("tier", ""),
            chosen=bool(d.get("chosen", False)),
        )


@dataclass(frozen=True)
class MergeReceipt:
    """The immutable forensic receipt for one merge (the why-merged panel source).

    ``calibrated_confidence`` is bound to its FULL calibration context: a
    non-null confidence requires ``model_id`` + ``model_hash`` + ``cascade_version``
    + ``calibration_map_id``, all non-empty — else the receipt is uninterpretable
    and the constructor raises. A purely DETERMINISTIC merge (exact-tier snap, no
    model) carries ``calibrated_confidence=None`` and may legitimately leave the
    model context empty; ``deterministic=True`` records that explicitly.
    """

    model_id: str = ""
    model_hash: str = ""
    cascade_version: str = ""
    calibration_map_id: str = ""
    calibrated_confidence: float | None = None
    candidate_scores: tuple[CandidateScore, ...] = ()
    rationale: str = ""
    deterministic: bool = False

    # the four context fields a calibrated confidence is meaningless without
    _CONTEXT_FIELDS = ("model_id", "model_hash", "cascade_version", "calibration_map_id")

    def __post_init__(self) -> None:
        if self.calibrated_confidence is not None:
            if not (0.0 <= float(self.calibrated_confidence) <= 1.0):
                raise LineageReceiptError(
                    f"calibrated_confidence must be in [0,1], got "
                    f"{self.calibrated_confidence!r}"
                )
            missing = [f for f in self._CONTEXT_FIELDS if not (getattr(self, f) or "").strip()]
            if missing:
                raise LineageReceiptError(
                    "calibrated_confidence is meaningless without its calibration "
                    f"context: missing {missing}. A confidence must bind "
                    "model_id + model_hash + cascade_version + calibration_map_id."
                )
        # normalize candidate_scores to a tuple of CandidateScore (accept dicts)
        if self.candidate_scores and isinstance(self.candidate_scores[0], dict):
            object.__setattr__(
                self,
                "candidate_scores",
                tuple(CandidateScore.from_dict(c) for c in self.candidate_scores),
            )
        elif not isinstance(self.candidate_scores, tuple):
            object.__setattr__(self, "candidate_scores", tuple(self.candidate_scores))

    @property
    def chosen_candidate(self) -> CandidateScore | None:
        """The winning candidate (the one the merge resolved to), if recorded."""
        for c in self.candidate_scores:
            if c.chosen:
                return c
        return None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable receipt (the opaque object loom persists / the panel reads)."""
        return {
            "model_id": self.model_id,
            "model_hash": self.model_hash,
            "cascade_version": self.cascade_version,
            "calibration_map_id": self.calibration_map_id,
            "calibrated_confidence": self.calibrated_confidence,
            "candidate_scores": [c.to_dict() for c in self.candidate_scores],
            "rationale": self.rationale,
            "deterministic": self.deterministic,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "MergeReceipt | None":
        """Rebuild a receipt from its stored dict (None passes through as None)."""
        if not d:
            return None
        return cls(
            model_id=d.get("model_id", ""),
            model_hash=d.get("model_hash", ""),
            cascade_version=d.get("cascade_version", ""),
            calibration_map_id=d.get("calibration_map_id", ""),
            calibrated_confidence=d.get("calibrated_confidence"),
            candidate_scores=tuple(
                CandidateScore.from_dict(c) for c in d.get("candidate_scores", [])
            ),
            rationale=d.get("rationale", ""),
            deterministic=bool(d.get("deterministic", False)),
        )

    @classmethod
    def deterministic_exact(cls, *, rationale: str = "exact-tier snap") -> "MergeReceipt":
        """A receipt for a deterministic exact-tier snap (no model, no confidence).

        The conservative-tier merge loom performs has no calibrated
        confidence — it is a deterministic identity match — so the receipt records
        ``deterministic=True`` and leaves the model context empty, which is allowed
        precisely because ``calibrated_confidence`` is None.
        """
        return cls(deterministic=True, rationale=rationale)
