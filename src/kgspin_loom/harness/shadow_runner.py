"""Shadow-mode runner & replay harness.

Routes replay/live ingest traffic through a model-agnostic :class:`Judge` and emits
the predictions EXCLUSIVELY to a :class:`kgspin_loom.store.shadow_store.ShadowStore`.
It writes nothing to the live ``world`` graph — three layers guarantee that:

  1. **The read source is read-only (primary).** Production injects a
     :class:`kgspin_loom.api.loom_service.LoomServiceAdapter` over a
     :class:`kgspin_loom.core.read_only_client.ReadOnlyGraphClient`, which has no
     write method at all.
  2. **The whole run is wrapped in :func:`~kgspin_loom.core.write_guard.shadow_guard`
     (secondary).** Any stray live-graph mutation trips the guard — a fatal
     crash with a structured CRITICAL near-miss log.
  3. **The only sink is the isolated :class:`ShadowStore`**, which itself has no
     live-graph capability.

It is **idempotent and resumable**: each item maps to a deterministic
``prediction_id``; an item already present in the store is skipped, so an
interrupted replay re-run neither double-counts predictions nor double-logs
divergences. The champion (baseline, e.g. fastText) vs challenger (the judge)
comparison is fed to a :class:`~kgspin_loom.eval.divergence_logger.DivergenceLogger`
when one is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol, Sequence

from kgspin_interface.hashing import sha256_hex

from kgspin_loom.core.write_guard import shadow_guard
from kgspin_loom.harness.judge import Judge, ReadSource, ShadowRequest
from kgspin_loom.store.shadow_store import ShadowPrediction, ShadowStore


@dataclass(frozen=True)
class RunConfig:
    """Identity of the cascade/calibration this shadow run is EVALUATING.

    The calibrated confidence a judge reports is meaningless without the
    cascade_version + calibration_map_id it was produced under (the confidence-context binding),
    so the run is configured with them and they are stamped onto every prediction.
    """

    run_id: str
    cascade_version: str = ""
    calibration_map_id: str = ""
    default_entity_type: str = "ENTITY"


@dataclass(frozen=True)
class ShadowItem:
    """One ingest/replay item to score. ``scrubbed_context`` is already PII-scrubbed."""

    surface: str
    entity_type: str = ""
    scrubbed_context: str = ""
    document_id: str = ""
    company_canonical_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def coerce(cls, item: "ShadowItem | dict[str, Any]") -> "ShadowItem":
        if isinstance(item, ShadowItem):
            return item
        return cls(
            surface=item["surface"],
            entity_type=item.get("entity_type", ""),
            scrubbed_context=item.get("scrubbed_context", ""),
            document_id=item.get("document_id", ""),
            company_canonical_id=item.get("company_canonical_id"),
            metadata=item.get("metadata", {}) or {},
        )


@dataclass
class RunReport:
    """Outcome of a :meth:`ShadowRunner.run` pass (the run evidence)."""

    run_id: str
    n_items: int = 0
    n_predicted: int = 0
    n_skipped_resumed: int = 0
    n_no_candidates: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "n_items": self.n_items,
            "n_predicted": self.n_predicted,
            "n_skipped_resumed": self.n_skipped_resumed,
            "n_no_candidates": self.n_no_candidates,
        }


class Baseline(Protocol):
    """Champion predictor (e.g. the fastText baseline). Returns a master_id or None."""

    def predict(self, surface: str, candidates: Sequence[Any]) -> Optional[str]: ...


class TopCandidateBaseline:
    """Champion that picks the top retrieved candidate (no abstention)."""

    def predict(self, surface: str, candidates: Sequence[Any]) -> Optional[str]:  # noqa: ARG002
        return getattr(candidates[0], "master_id", None) if candidates else None


class ConservativeAliasBaseline:
    """Champion that only commits on an EXACT-alias hit, else abstains (None).

    A realistic stand-in for a conservative fastText champion: it snaps only when the
    top candidate is an exact-alias match, so a retrieval-only (fuzzy) surface that
    the SLM challenger is willing to bind produces a champion/challenger DIVERGENCE —
    exactly the A/B signal the divergence logger exists to capture.
    """

    def predict(self, surface: str, candidates: Sequence[Any]) -> Optional[str]:  # noqa: ARG002
        if not candidates:
            return None
        top = candidates[0]
        if getattr(top, "provenance", "") == "exact_alias":
            return getattr(top, "master_id", None)
        return None


def prediction_id_for(run_id: str, item: ShadowItem) -> str:
    """Deterministic idempotency key for an item within a run.

    Keyed on (run_id, document_id, entity_type, surface) so re-processing the same
    item in a resumed replay maps to the same id — the store replaces in place and
    the runner skips it, so the run is idempotent.
    """
    digest = sha256_hex(
        f"{run_id}|{item.document_id}|{item.entity_type}|{item.surface}"
    )
    return "shadow_" + digest[:32]


class ShadowRunner:
    """Drives ingest/replay items through the judge → :class:`ShadowStore`."""

    def __init__(
        self,
        read_source: ReadSource,
        judge: Judge,
        store: ShadowStore,
        *,
        config: RunConfig,
        divergence_logger: Any | None = None,
        baseline: Baseline | None = None,
    ) -> None:
        self.read_source = read_source
        self.judge = judge
        self.store = store
        self.config = config
        self.divergence_logger = divergence_logger
        # default champion: conservative (exact-alias only) so a run surfaces
        # genuine divergences against the always-committing mock challenger.
        self.baseline: Baseline = baseline or ConservativeAliasBaseline()

    def run(self, items: Iterable["ShadowItem | dict[str, Any]"]) -> RunReport:
        """Score every item; emit predictions to the store ONLY. Resumable/idempotent.

        The whole pass runs inside :func:`shadow_guard`, so any live-graph write
        attempted anywhere downstream trips the fatal guard. Returns a
        :class:`RunReport`.
        """
        report = RunReport(run_id=self.config.run_id)
        known = self.store.known_ids()
        with shadow_guard():
            for raw in items:
                item = ShadowItem.coerce(raw)
                report.n_items += 1
                pid = prediction_id_for(self.config.run_id, item)
                if pid in known:
                    report.n_skipped_resumed += 1
                    continue
                self._process_one(item, pid, report)
                known.add(pid)
        return report

    def _process_one(self, item: ShadowItem, pid: str, report: RunReport) -> None:
        entity_type = item.entity_type or self.config.default_entity_type
        candidates = list(
            self.read_source.read_candidates(
                item.surface,
                entity_type=entity_type,
                company_canonical_id=item.company_canonical_id,
            )
        )
        request = ShadowRequest(
            surface=item.surface,
            entity_type=entity_type,
            scrubbed_context=item.scrubbed_context,
            document_id=item.document_id,
            company_canonical_id=item.company_canonical_id,
            metadata=item.metadata,
        )
        response = self.judge.judge(request, candidates)

        challenger = getattr(response, "master_id", None)
        confidence = float(getattr(response, "calibrated_confidence", 0.0) or 0.0)
        decision = str(getattr(response, "decision", "") or "")

        prediction = ShadowPrediction(
            prediction_id=pid,
            surface=item.surface,
            master_id=challenger,
            calibrated_confidence=confidence,
            model_id=self.judge.model_id,
            model_hash=self.judge.model_hash,
            cascade_version=self.config.cascade_version,
            calibration_map_id=self.config.calibration_map_id,
            entity_type=entity_type,
            document_id=item.document_id,
            decision=decision,
            metadata={"n_candidates": len(candidates)},
        )
        self.store.record(prediction)
        report.n_predicted += 1
        if not candidates:
            report.n_no_candidates += 1

        # champion (baseline) vs challenger (judge) — fed to the divergence logger.
        if self.divergence_logger is not None:
            champion = self.baseline.predict(item.surface, candidates)
            self.divergence_logger.record(
                surface=item.surface,
                champion_master_id=champion,
                challenger_master_id=challenger,
                challenger_confidence=confidence,
                prediction_id=pid,
                entity_type=entity_type,
            )
