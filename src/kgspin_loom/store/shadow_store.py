"""Isolated shadow-prediction store.

The data sink for shadow-mode predictions ``(surface, master_id,
calibrated_confidence, model_id, model_hash)`` plus the calibration context the
export contract binds to. It is deliberately a SEPARATE sink from the live graph:

  * **It cannot touch the live ``world`` graph.** The store exposes no merge,
    ``canonical_id``-write, or entity-upsert method — there is intentionally no API
    surface that could mutate the world graph (the structural half of the no-write
    rule; the runtime half is :mod:`kgspin_loom.core.write_guard`). A test
    asserts the absence of those method names.

  * **Idempotent on :attr:`ShadowPrediction.prediction_id`.** Re-recording the same
    prediction (an interrupted replay re-processing an item) REPLACES in place — the
    store never double-counts, which is what makes the runner resumable.

  * **Bounded (retention/TTL).** ``max_records`` caps the row count (oldest
    evicted FIFO) and ``ttl_seconds`` expires stale rows, so an unbounded internal
    eval run can't grow the store without limit. The full S3-backed prod store is
    deferred (pre-prod, controlled internal eval) — this is the in-process sink with
    the retention requirement honored.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


@dataclass(frozen=True)
class ShadowPrediction:
    """One shadow-mode prediction — what the judge said, never written to the graph.

    Carries the calibrated confidence BOUND to its full calibration context
    (``model_id`` + ``model_hash`` + ``cascade_version`` + ``calibration_map_id``),
    mirroring :class:`kgspin_loom.schemas.lineage.MergeReceipt`: a confidence without
    its context is uninterpretable, so the shadow run records the context of the
    cascade/calibration it is evaluating, not a bare float.
    """

    prediction_id: str
    surface: str
    master_id: str | None
    calibrated_confidence: float | None
    model_id: str
    model_hash: str
    cascade_version: str = ""
    calibration_map_id: str = ""
    entity_type: str = ""
    document_id: str = ""
    decision: str = ""
    recorded_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "surface": self.surface,
            "master_id": self.master_id,
            "calibrated_confidence": self.calibrated_confidence,
            "model_id": self.model_id,
            "model_hash": self.model_hash,
            "cascade_version": self.cascade_version,
            "calibration_map_id": self.calibration_map_id,
            "entity_type": self.entity_type,
            "document_id": self.document_id,
            "decision": self.decision,
            "recorded_at": self.recorded_at,
            "metadata": self.metadata,
        }


class ShadowStore:
    """In-process isolated sink for shadow predictions (no live-graph capability).

    Construct with optional retention bounds::

        store = ShadowStore(max_records=100_000, ttl_seconds=7 * 24 * 3600)

    ``now`` is injectable so retention is testable without sleeping.
    """

    def __init__(
        self,
        *,
        max_records: int | None = None,
        ttl_seconds: float | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        if max_records is not None and max_records <= 0:
            raise ValueError("max_records must be positive or None")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive or None")
        self._max_records = max_records
        self._ttl_seconds = ttl_seconds
        self._now = now
        self._rows: "OrderedDict[str, ShadowPrediction]" = OrderedDict()

    # -- write (the ONLY mutation this store supports — never the live graph) --
    def record(self, prediction: ShadowPrediction) -> ShadowPrediction:
        """Record a prediction idempotently (replace-in-place on prediction_id).

        Stamps ``recorded_at`` from the injected clock when the caller left it at
        the default ``0.0`` (so TTL has a real timestamp to age against), then
        applies retention. Returns the stored prediction.
        """
        if not prediction.prediction_id:
            raise ValueError("ShadowPrediction requires a prediction_id (idempotency key)")
        if prediction.recorded_at == 0.0:
            from dataclasses import replace

            prediction = replace(prediction, recorded_at=self._now())
        # replace-in-place: pop first so a re-record moves to the FIFO tail
        self._rows.pop(prediction.prediction_id, None)
        self._rows[prediction.prediction_id] = prediction
        self._apply_retention()
        return prediction

    def record_many(self, predictions: Iterable[ShadowPrediction]) -> int:
        n = 0
        for p in predictions:
            self.record(p)
            n += 1
        return n

    # -- retention -------------------------------------------------
    def prune(self) -> int:
        """Evict TTL-expired and over-cap rows; return the number evicted."""
        before = len(self._rows)
        self._apply_retention()
        return before - len(self._rows)

    def _apply_retention(self) -> None:
        if self._ttl_seconds is not None:
            cutoff = self._now() - self._ttl_seconds
            stale = [pid for pid, p in self._rows.items() if p.recorded_at < cutoff]
            for pid in stale:
                del self._rows[pid]
        if self._max_records is not None:
            while len(self._rows) > self._max_records:
                self._rows.popitem(last=False)  # FIFO — drop oldest

    # -- read --------------------------------------------------------------
    def known_ids(self) -> set[str]:
        """The prediction_ids already recorded — the runner's resume/idempotency set."""
        return set(self._rows.keys())

    def has(self, prediction_id: str) -> bool:
        return prediction_id in self._rows

    def predictions(self) -> list[ShadowPrediction]:
        return list(self._rows.values())

    def __len__(self) -> int:
        return len(self._rows)

    def count(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Iterator[ShadowPrediction]:
        return iter(self._rows.values())

    def clear(self) -> None:
        self._rows.clear()

    # -- persistence (to the isolated sink's OWN artifact, never the graph) --
    def to_jsonl(self, path: str | Path) -> Path:
        """Snapshot the store to JSONL (its own isolated artifact, not the graph)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(p.to_dict(), default=str) for p in self._rows.values()]
        path.write_text("\n".join(lines) + ("\n" if lines else ""))
        return path
