"""Shadow-mode label export contract.

The interface between loom and a downstream tuning tool: loom exports the merge
decisions (with their human verdicts, when present) as JSONL that such a tool
consumes for training/calibration. Loom provides only the contract + the export
shaping; the tuning tool itself is not part of loom.

Two rules shape the contract:

  * **Bind confidence to its context + carry the RAW surface.** A label row is
    ``{surface, master_id, calibrated_confidence, model_id, model_hash,
    cascade_version, calibration_map_id, human_verdict, provenance}``. The raw
    ``surface`` (not just ``master_id``) is mandatory — a tuning tool needs the actual
    text it scored; and ``calibrated_confidence`` travels WITH its
    model/cascade/calibration context (a confidence without context is
    uninterpretable, mirroring :class:`~kgspin_loom.schemas.lineage.MergeReceipt`).

  * **Stratified sampling, not a blind dump.** :func:`stratified_sample` draws a
    sample STRATIFIED by confidence band (low / mid / high / deterministic), so a
    tuning tool sees the decision boundary (mid-confidence merges) and not just the easy
    high-confidence mass — :func:`to_jsonl` exports a blind dump only if explicitly
    asked, and :func:`stratified_jsonl` is the recommended path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from kgspin_loom.schemas.lineage import MergeReceipt

# Confidence strata: the bands the export samples across so a tuning tool sees
# the decision boundary, not just the easy high-confidence mass. ``deterministic``
# is its own stratum — an exact-tier snap has no calibrated confidence at all.
_HIGH = 0.9
_MID = 0.6


def confidence_stratum(calibrated_confidence: float | None) -> str:
    """The sampling stratum for a confidence (``deterministic`` when None)."""
    if calibrated_confidence is None:
        return "deterministic"
    c = float(calibrated_confidence)
    if c >= _HIGH:
        return "high"
    if c >= _MID:
        return "mid"
    return "low"


@dataclass(frozen=True)
class ShadowExportRecord:
    """One shadow-mode label row — the training/calibration unit.

    Carries the RAW ``surface`` (the text scored) and the ``calibrated_confidence``
    BOUND to its full model/cascade/calibration context. ``human_verdict`` is the
    HITL audit outcome (``Agreed`` / ``Disagreed`` / ``Ambiguous`` / ``None`` if not
    yet audited) — the label a tuning tool learns from. ``provenance`` is the opaque
    source/version tuple loom already tracks.
    """

    surface: str
    master_id: str
    calibrated_confidence: float | None
    model_id: str
    model_hash: str
    cascade_version: str
    calibration_map_id: str
    human_verdict: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (self.surface or "").strip():
            raise ValueError("shadow export row requires the raw surface")
        # mirror the receipt binding: a confidence must carry its full context.
        if self.calibrated_confidence is not None:
            missing = [
                f for f in ("model_id", "model_hash", "cascade_version", "calibration_map_id")
                if not (getattr(self, f) or "").strip()
            ]
            if missing:
                raise ValueError(
                    f"calibrated_confidence without context is uninterpretable: "
                    f"missing {missing}"
                )

    @property
    def stratum(self) -> str:
        return confidence_stratum(self.calibrated_confidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "master_id": self.master_id,
            "calibrated_confidence": self.calibrated_confidence,
            "model_id": self.model_id,
            "model_hash": self.model_hash,
            "cascade_version": self.cascade_version,
            "calibration_map_id": self.calibration_map_id,
            "human_verdict": self.human_verdict,
            "provenance": self.provenance,
        }

    @classmethod
    def from_merge(
        cls,
        *,
        surface: str,
        master_id: str,
        receipt: MergeReceipt,
        human_verdict: str | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> "ShadowExportRecord":
        """Build a label row from a stored merge receipt (the common path)."""
        return cls(
            surface=surface,
            master_id=master_id,
            calibrated_confidence=receipt.calibrated_confidence,
            model_id=receipt.model_id,
            model_hash=receipt.model_hash,
            cascade_version=receipt.cascade_version,
            calibration_map_id=receipt.calibration_map_id,
            human_verdict=human_verdict,
            provenance=provenance or {},
        )


def stratified_sample(
    records: Iterable[ShadowExportRecord],
    *,
    per_stratum: int = 100,
) -> list[ShadowExportRecord]:
    """Sample ``records`` STRATIFIED by confidence band, not a blind dump.

    Takes up to ``per_stratum`` records from EACH band (low / mid / high /
    deterministic) so a tuning tool sees the decision boundary (mid-confidence merges)
    proportionally, never a sample dominated by the easy high-confidence mass.
    Deterministic (head of each stratum) so the export is reproducible — randomness
    in a label export would make a tuning run un-repeatable.
    """
    buckets: dict[str, list[ShadowExportRecord]] = {
        "low": [], "mid": [], "high": [], "deterministic": []
    }
    for r in records:
        buckets[r.stratum].append(r)
    out: list[ShadowExportRecord] = []
    for stratum in ("low", "mid", "high", "deterministic"):
        out.extend(buckets[stratum][:per_stratum])
    return out


def _records_to_jsonl(records: Iterable[ShadowExportRecord]) -> str:
    return "\n".join(json.dumps(r.to_dict(), default=str) for r in records)


def to_jsonl(
    records: Iterable[ShadowExportRecord],
    path: str | Path,
    *,
    stratified: bool = True,
    per_stratum: int = 100,
) -> Path:
    """Write the label export to JSONL. Stratified by default.

    ``stratified=True`` (recommended) writes a confidence-stratified sample;
    ``stratified=False`` writes a blind dump of every record (use only when the
    caller explicitly wants the full set). One JSON object per line.
    """
    recs = list(records)
    if stratified:
        recs = stratified_sample(recs, per_stratum=per_stratum)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_records_to_jsonl(recs) + ("\n" if recs else ""))
    return path
