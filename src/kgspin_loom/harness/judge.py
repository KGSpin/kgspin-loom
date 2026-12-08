"""Model-agnostic judge interface + a non-writing stand-in.

The shadow runner routes ingest traffic through a *model-agnostic* judge: any
object that exposes ``model_id`` / ``model_hash`` and a ``judge(request, candidates)``
method returning a contract-conforming response. This is the same shape
``kgspin-core``'s ``MockJudge`` and ``ModelAgnosticClient`` expose — but loom never
imports core (no dependency inversion; the seam is duck-typed), so the interface is
re-declared here as :class:`Judge`.

:class:`ShadowMockJudge` is loom's own non-writing stand-in, used so the harness
(and its demo/e2e) runs self-contained and makes **no model calls**: it performs ZERO
model generation — no LLM call, no network — it is a deterministic
stub that picks the top candidate and reports a fixed calibrated confidence. It
honors the full response contract so the runner exercises the real plumbing. The
integration suite ALSO drives the runner with core's ``MockJudge`` through this same
:class:`Judge` interface (skipping if core is not importable) to prove the seam is
genuinely model-agnostic.

:class:`InMemoryReadSource` is a loom-local :class:`ReadSource` (candidate lookup)
for offline tests/demos; production injects the real
:class:`kgspin_loom.api.loom_service.LoomServiceAdapter` over a
:class:`kgspin_loom.core.read_only_client.ReadOnlyGraphClient`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

from kgspin_loom.api.loom_service import MasterCandidate


@dataclass(frozen=True)
class ShadowRequest:
    """The unit of work handed to the judge — duck-compatible with core's
    ``ResolutionRequest`` (same field names + ``composite_key`` property).

    ``scrubbed_context`` is the PII-scrubbed context; the harness only ever forwards
    scrubbed text across the judge boundary (it never carries raw context).
    """

    surface: str
    entity_type: str
    scrubbed_context: str = ""
    document_id: str = ""
    company_canonical_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def composite_key(self) -> Optional[str]:
        if self.company_canonical_id is None:
            return None
        return f"{self.company_canonical_id}::{self.surface}"


@dataclass(frozen=True)
class ShadowResponse:
    """The judge's output — duck-compatible with core's ``ResolutionResponse``.

    Shadow mode never persists, so the decision a non-writing judge returns is
    ``deferred`` (the cascade's "would hand off to the learned write tier"
    disposition) — the calibrated confidence + chosen master are still captured for
    measurement.
    """

    decision: str
    surface: str
    stage_id: str
    master_id: Optional[str] = None
    calibrated_confidence: float = 0.0
    model_id: Optional[str] = None
    model_hash: Optional[str] = None
    candidates: tuple[Any, ...] = ()
    trace: tuple[str, ...] = ()


@runtime_checkable
class Judge(Protocol):
    """Model-agnostic learned-tier interface (loom's duck mirror of core's).

    Conformance is by method/attribute name — core's ``MockJudge`` satisfies it
    without loom importing core.
    """

    @property
    def model_id(self) -> str: ...

    @property
    def model_hash(self) -> str: ...

    def judge(self, request: Any, candidates: Sequence[Any]) -> Any: ...


@runtime_checkable
class ReadSource(Protocol):
    """The candidate-read surface the runner depends on (a subset of ``LoomService``).

    :class:`kgspin_loom.api.loom_service.LoomServiceAdapter` satisfies it, as does
    :class:`InMemoryReadSource` and core's ``InMemoryLoom`` — the runner is agnostic
    to which.
    """

    def read_candidates(
        self, surface: str, *, entity_type: str, company_canonical_id: Optional[str] = None
    ) -> Sequence[Any]: ...


class ShadowMockJudge:
    """Loom's non-writing, zero-generation judge stand-in (makes no model calls).

    Picks the top candidate (candidates are pre-sorted most-confident first) and
    reports a fixed calibrated confidence. It performs NO model generation — it is a
    deterministic stub, never an LLM call — so it costs nothing and
    calls no model. It NEVER persists.

    Records every invocation (surface + the scrubbed context it received + that it
    wrote nothing) so a test can assert the judge was driven and that scrubbed (not
    raw) context crossed the boundary.
    """

    STAGE_ID = "model_judge"

    def __init__(self, model_id: str = "loom-shadow-mock-v0", confidence: float = 0.91):
        self._model_id = model_id
        self._confidence = float(confidence)
        self._model_hash = hashlib.sha256(model_id.encode()).hexdigest()[:16]
        self.invocations: list[dict[str, Any]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_hash(self) -> str:
        return self._model_hash

    def judge(self, request: Any, candidates: Sequence[Any]) -> ShadowResponse:
        surface = getattr(request, "surface", "")
        self.invocations.append(
            {
                "surface": surface,
                "scrubbed_context": getattr(request, "scrubbed_context", ""),
                "n_candidates": len(candidates),
                "wrote": False,  # structural: this judge has no write path
            }
        )
        if not candidates:
            return ShadowResponse(
                decision="deferred",
                surface=surface,
                stage_id=self.STAGE_ID,
                calibrated_confidence=0.0,
                model_id=self._model_id,
                model_hash=self._model_hash,
                trace=("model_judge:no_candidates",),
            )
        best = candidates[0]
        return ShadowResponse(
            decision="deferred",  # mocked + non-writing: never RESOLVE/WRITE
            surface=surface,
            stage_id=self.STAGE_ID,
            master_id=getattr(best, "master_id", None),
            calibrated_confidence=self._confidence,
            model_id=self._model_id,
            model_hash=self._model_hash,
            candidates=tuple(candidates),
            trace=("model_judge:deferred_no_write",),
        )


class InMemoryReadSource:
    """A loom-local :class:`ReadSource` over a surface→candidates table (offline).

    Keyed case-insensitively on the surface, mirroring core's ``InMemoryLoom``.
    Candidates are loom :class:`MasterCandidate` instances (most-confident first).
    """

    def __init__(self, candidates_by_surface: dict[str, Sequence[MasterCandidate]] | None = None):
        self._by_surface = {
            (k or "").lower(): list(v) for k, v in (candidates_by_surface or {}).items()
        }

    def add(self, surface: str, candidates: Sequence[MasterCandidate]) -> None:
        self._by_surface[(surface or "").lower()] = list(candidates)

    def read_candidates(
        self, surface: str, *, entity_type: str, company_canonical_id: Optional[str] = None
    ) -> Sequence[MasterCandidate]:  # noqa: ARG002 — contract params; this impl keys on surface
        return list(self._by_surface.get((surface or "").lower(), []))
