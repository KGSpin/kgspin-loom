"""Label-export contract implementation.

Turns the isolated :class:`~kgspin_loom.store.shadow_store.ShadowStore`'s predictions
into a downstream tuning tool's gold-label input — :class:`~kgspin_loom.schemas.export.ShadowExportRecord`
rows (the frozen contract; reused, not re-declared). Two rules shape the
sampling, and they compose:

  * **Cover the FULL confidence distribution.**
    Stratified sampling must reach across the WHOLE probability space (the low/tail
    bands AND the high band), never a high-confidence-only skew, so that
    inverse-probability weighting (IPW) can reconstruct unbiased population metrics
    downstream. :func:`stratified_with_ipw` draws from EVERY populated stratum and
    stamps each sampled row with its ``inclusion_probability`` + ``ipw_weight`` so the
    bias is exactly correctable.

  * **No hardcoded sampling policy in the infra tier.**
    :func:`export_full` is the default loom export: the COMPLETE record set, no
    sampling. Any sampling is **config-driven** (:class:`StratificationConfig`,
    injected) — loom carries the mechanism, not a hardcoded business policy; the
    downstream consumer chooses the strategy.

The audit worklist (see :mod:`kgspin_loom.eval.wilson_lb`) is PRODUCED here
(:func:`build_audit_worklist`): a stratified sample of predictions for a human to
grade against the source text. The Wilson lower bound is then computed on those
human verdicts — never on gold overlap.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from kgspin_loom.schemas.export import ShadowExportRecord, confidence_stratum
from kgspin_loom.store.shadow_store import ShadowPrediction

# the strata the sampler guarantees coverage across (tail AND high).
_STRATA = ("low", "mid", "high", "deterministic")

# the four context fields a calibrated confidence is meaningless without.
_CONTEXT_FIELDS = ("model_id", "model_hash", "cascade_version", "calibration_map_id")


def _record_from_prediction(
    p: ShadowPrediction, human_verdict: str | None
) -> ShadowExportRecord:
    """Map one prediction to an export record, honoring the confidence-context rule.

    A calibrated confidence requires its full calibration context. When a prediction
    carries a confidence but is missing context (a misconfigured run, or a judge that
    never bound it), we DEMOTE the confidence to ``None`` and preserve the original
    value + the reason in ``provenance`` — exactly the honest fallback
    :mod:`kgspin_loom.api.loom_service` uses — so a bulk export never crashes and a
    confidence that DOES survive always has its context.
    """
    provenance: dict[str, Any] = {
        "prediction_id": p.prediction_id,
        "document_id": p.document_id,
        "entity_type": p.entity_type,
        "decision": p.decision,
    }
    confidence = p.calibrated_confidence
    if confidence is not None:
        missing = [f for f in _CONTEXT_FIELDS if not (getattr(p, f) or "").strip()]
        if missing:
            provenance["confidence_demoted"] = {
                "original_calibrated_confidence": confidence,
                "missing_context": missing,
                "reason": "calibrated_confidence without full context is "
                "uninterpretable; demoted to None for export",
            }
            confidence = None
    return ShadowExportRecord(
        surface=p.surface,
        master_id=p.master_id or "",
        calibrated_confidence=confidence,
        model_id=p.model_id,
        model_hash=p.model_hash,
        cascade_version=p.cascade_version,
        calibration_map_id=p.calibration_map_id,
        human_verdict=human_verdict,
        provenance=provenance,
    )


def build_records(
    predictions: Iterable[ShadowPrediction],
    *,
    human_verdicts: Mapping[str, str] | None = None,
) -> list[ShadowExportRecord]:
    """Build the FULL set of export records from shadow predictions (no sampling).

    ``human_verdicts`` optionally maps ``prediction_id`` → verdict (``Agreed`` /
    ``Disagreed`` / ``Ambiguous``) for already-audited rows; absent → ``None``
    (not yet audited).
    """
    verdicts = dict(human_verdicts or {})
    return [
        _record_from_prediction(p, verdicts.get(p.prediction_id)) for p in predictions
    ]


@dataclass(frozen=True)
class StratificationConfig:
    """Injected sampling policy (config-driven, not hardcoded in infra).

    ``per_stratum_cap`` is the max rows drawn from EACH populated band; the sampler
    covers every band, so this controls depth, not which bands. Within a band
    the draw is a SEEDED simple random sample without replacement (a real probability
    sample, so the stamped inclusion probabilities / IPW weights are valid) — the
    ``seed`` makes it reproducible, so a tuning run stays repeatable.
    """

    per_stratum_cap: int = 100
    seed: int = 1729


def _bucket(records: Iterable[ShadowExportRecord]) -> dict[str, list[ShadowExportRecord]]:
    buckets: dict[str, list[ShadowExportRecord]] = {s: [] for s in _STRATA}
    for r in records:
        buckets[confidence_stratum(r.calibrated_confidence)].append(r)
    return buckets


def stratified_with_ipw(
    records: Iterable[ShadowExportRecord],
    config: StratificationConfig | None = None,
) -> list[ShadowExportRecord]:
    """A confidence-stratified sample covering EVERY populated band, with IPW weights.

    For each band with ``N`` records, draws ``n = min(cap, N)`` as a SEEDED simple
    random sample without replacement and stamps each drawn row's provenance with::

        sample_stratum, stratum_population (N), stratum_sampled (n),
        inclusion_probability (n/N), ipw_weight (N/n)

    so downstream inverse-probability weighting can reconstruct unbiased population
    metrics. Because the draw is a genuine probability sample (equal
    inclusion probability ``n/N`` per element of the band), the stamped weights are
    VALID — a deterministic head-slice would not be a probability sample and the
    weights would be meaningless. The low/tail bands are sampled with the SAME
    mechanism as the high band — no high-confidence skew. The seed makes it
    reproducible.
    """
    config = config or StratificationConfig()
    buckets = _bucket(records)
    out: list[ShadowExportRecord] = []
    for stratum in _STRATA:
        pool = buckets[stratum]
        n_pop = len(pool)
        if n_pop == 0:
            continue
        n_take = min(config.per_stratum_cap, n_pop)
        incl_p = n_take / n_pop
        weight = n_pop / n_take
        # seeded SRSWOR: shuffle a copy with a per-(seed, stratum) RNG, take first n.
        # Per-stratum seeding so bands aren't drawn in a correlated order; stable
        # across runs for the same (seed, data) → reproducible export.
        shuffled = list(pool)
        random.Random(f"{config.seed}:{stratum}").shuffle(shuffled)
        for r in shuffled[:n_take]:
            prov = dict(r.provenance)
            prov.update(
                {
                    "sample_stratum": stratum,
                    "stratum_population": n_pop,
                    "stratum_sampled": n_take,
                    "inclusion_probability": incl_p,
                    "ipw_weight": weight,
                }
            )
            out.append(replace(r, provenance=prov))
    return out


def _to_jsonl(records: Iterable[ShadowExportRecord], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r.to_dict(), default=str) for r in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return path


def export_full(
    predictions: Iterable[ShadowPrediction],
    path: str | Path,
    *,
    human_verdicts: Mapping[str, str] | None = None,
) -> list[ShadowExportRecord]:
    """Bulk-export the COMPLETE record set to JSONL (the default loom export)."""
    records = build_records(predictions, human_verdicts=human_verdicts)
    _to_jsonl(records, path)
    return records


def export_sample(
    predictions: Iterable[ShadowPrediction],
    path: str | Path,
    *,
    config: StratificationConfig | None = None,
    human_verdicts: Mapping[str, str] | None = None,
) -> list[ShadowExportRecord]:
    """Export a full-coverage, IPW-weighted stratified SAMPLE to JSONL."""
    records = build_records(predictions, human_verdicts=human_verdicts)
    sample = stratified_with_ipw(records, config)
    _to_jsonl(sample, path)
    return sample


def build_audit_worklist(
    predictions: Iterable[ShadowPrediction],
    *,
    config: StratificationConfig | None = None,
) -> list[dict[str, Any]]:
    """PRODUCE the human-grading worklist: a stratified sample to audit.

    Each row carries the raw surface + the master the judge proposed + the IPW
    metadata + a blank ``human_verdict`` for the auditor to fill by reading the
    SOURCE TEXT. The Wilson lower bound is later computed on the returned verdicts —
    NOT on gold overlap (:mod:`kgspin_loom.eval.wilson_lb`).
    """
    sample = stratified_with_ipw(build_records(predictions), config)
    worklist: list[dict[str, Any]] = []
    for r in sample:
        worklist.append(
            {
                "prediction_id": r.provenance.get("prediction_id", ""),
                "surface": r.surface,
                "proposed_master_id": r.master_id,
                "calibrated_confidence": r.calibrated_confidence,
                "sample_stratum": r.provenance.get("sample_stratum"),
                "inclusion_probability": r.provenance.get("inclusion_probability"),
                "ipw_weight": r.provenance.get("ipw_weight"),
                "human_verdict": None,  # auditor fills: Agreed / Disagreed / Ambiguous
            }
        )
    return worklist
