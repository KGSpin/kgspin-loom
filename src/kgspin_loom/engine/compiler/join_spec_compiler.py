"""Capability-driven Join-Spec compiler.

The compiler is the brain of the metadata-driven join engine. It consumes a
portable :class:`~kgspin_interface.join_spec.JoinSpec` and a backend's
:class:`~kgspin_interface.join_spec.BackendCapabilities` descriptor and produces
an **abstract execution plan**: for every join primitive the spec actually
exercises, it resolves the primitive against the backend (Native / Degrade /
Reject) and decides the overall execution mode.

Three execution modes, derived strictly from the per-primitive resolutions —
never from any domain knowledge:

* :attr:`ExecutionMode.PUSH_DOWN` — every required primitive resolves NATIVE.
  The whole join is handed to the backend as one native query (the adapter's
  job). Fastest, no in-memory join.
* :attr:`ExecutionMode.MULTI_PASS` — at least one primitive DEGRADEs and none
  REJECT. The join falls back to a bounded multi-pass (the engine retrieves
  per-hop result sets and joins them in-process). This path is the dangerous
  one — an unbounded in-memory cross-corpus join can OOM the node — so it is
  **always** governed by a :class:`CircuitBreaker`.
* :attr:`ExecutionMode.REJECT` — at least one primitive REJECTs. The spec is
  not executable on this backend at all; :func:`compile_join_spec` raises
  :class:`UnsupportedJoinSpecError` (fail-closed) listing the offenders.

Design contracts:

* **Domain-agnostic.** This module references no industry vocabulary. It only
  knows about contract-level primitives and resolutions. The audit test proves
  it.
* **Fail-closed.** An empty primitive set (a spec that requires nothing) is
  still compiled, but a REJECT anywhere wins. The breaker defaults to a
  conservative bound so a caller that forgets to size it cannot OOM.
* **Pure / no I/O.** Compilation never touches a database. It is a total
  function of (spec, capabilities, breaker). Executing the plan is the
  adapter's responsibility.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from kgspin_interface.join_spec import (
    BackendCapabilities,
    JoinPrimitive,
    JoinSpec,
    PRIMITIVE_CAPABILITY,
    Resolution,
    required_primitives,
)

__all__ = [
    "DEFAULT_CIRCUIT_BREAKER",
    "CircuitBreaker",
    "CircuitBreakerTripped",
    "ExecutionMode",
    "ExecutionPlan",
    "PrimitiveDecision",
    "UnsupportedJoinSpecError",
    "compile_join_spec",
]


# --------------------------- execution modes -------------------------


class ExecutionMode(StrEnum):
    """How the compiled plan must be executed against the backend."""

    PUSH_DOWN = "push_down"
    MULTI_PASS = "multi_pass"
    REJECT = "reject"


# --------------------------- circuit breaker -------------------------


class CircuitBreakerTripped(RuntimeError):
    """Raised when the degraded multi-pass join exceeds its configured bound.

    Carrying the limit and the observed value makes the failure self-explaining
    in logs and in the caller's capture — the operator sees *why* it tripped.
    """

    def __init__(self, *, kind: str, limit: int, observed: int) -> None:
        self.kind = kind
        self.limit = limit
        self.observed = observed
        super().__init__(
            f"circuit breaker tripped on {kind}: observed {observed} "
            f"exceeds limit {limit} (degraded multi-pass join aborted, "
            f"fail-fast — never an unbounded in-memory cross-corpus join)"
        )


@dataclass
class CircuitBreaker:
    """Fail-fast row + memory bound for the degraded (multi-pass) join path.

    The multi-pass executor materializes intermediate result sets in process
    memory. Without a bound, a wide cross-corpus join can exhaust the node's
    heap and crash it. This breaker is the OOM guard: the executor calls :meth:`admit` for every row it is about
    to buffer, and :meth:`CircuitBreakerTripped` is raised the moment either
    bound is crossed — before the offending row is retained.

    Both bounds are configurable. ``max_rows`` caps the count of buffered
    intermediate rows; ``max_memory_bytes`` caps their estimated heap footprint.
    A bound of ``0`` or negative is treated as "unbounded" *only* if explicitly
    requested via :meth:`unbounded` — the default constructor is always bounded.
    """

    max_rows: int = 100_000
    max_memory_bytes: int = 256 * 1024 * 1024  # 256 MiB

    # running tallies (reset with .reset())
    _rows: int = field(default=0, init=False)
    _bytes: int = field(default=0, init=False)

    @classmethod
    def unbounded(cls) -> CircuitBreaker:
        """An explicitly unbounded breaker.

        Use only for push-down plans (which never buffer) or tests. Naming it
        ``unbounded`` makes the dangerous choice visible at the call site rather
        than hiding behind a magic ``0``.
        """
        br = cls(max_rows=0, max_memory_bytes=0)
        return br

    @property
    def is_unbounded(self) -> bool:
        return self.max_rows <= 0 and self.max_memory_bytes <= 0

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def bytes(self) -> int:
        return self._bytes

    def reset(self) -> None:
        """Zero the running tallies (call once before a fresh multi-pass run)."""
        self._rows = 0
        self._bytes = 0

    def admit(self, row: Any, *, nbytes: int | None = None) -> None:
        """Account for one row about to be buffered; trip if a bound is crossed.

        ``nbytes`` may be supplied by the caller (cheaper than estimating);
        otherwise the row's shallow size is estimated with ``sys.getsizeof``.
        Raises :class:`CircuitBreakerTripped` *before* the bound is exceeded so
        the offending row is never retained.
        """
        if self.is_unbounded:
            return
        size = nbytes if nbytes is not None else _estimate_bytes(row)
        new_rows = self._rows + 1
        new_bytes = self._bytes + size
        if self.max_rows > 0 and new_rows > self.max_rows:
            raise CircuitBreakerTripped(
                kind="rows", limit=self.max_rows, observed=new_rows
            )
        if self.max_memory_bytes > 0 and new_bytes > self.max_memory_bytes:
            raise CircuitBreakerTripped(
                kind="memory_bytes", limit=self.max_memory_bytes, observed=new_bytes
            )
        self._rows = new_rows
        self._bytes = new_bytes

    def describe(self) -> dict[str, Any]:
        """Serializable bound description, for the execution-plan trace."""
        return {
            "max_rows": self.max_rows,
            "max_memory_bytes": self.max_memory_bytes,
            "unbounded": self.is_unbounded,
        }


# A conservative shared default so a caller that forgets to size a breaker still
# cannot OOM the node. Re-created per compile (it carries mutable tallies), so
# this is a *spec*, not a shared mutable instance — see compile_join_spec.
_DEFAULT_MAX_ROWS = 100_000
_DEFAULT_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_CIRCUIT_BREAKER = CircuitBreaker(
    max_rows=_DEFAULT_MAX_ROWS, max_memory_bytes=_DEFAULT_MAX_BYTES
)


def _estimate_bytes(row: Any) -> int:
    """Best-effort shallow heap estimate of a buffered row.

    Walks one level into dict/list/tuple/set so a typical
    ``{"field": "value", ...}`` row is measured by its contents, not just the
    container header. Deliberately shallow (no recursion) — it is a guard
    heuristic, not an exact accounting, and must stay cheap and stack-safe.
    """
    total = sys.getsizeof(row)
    if isinstance(row, dict):
        for k, v in row.items():
            total += sys.getsizeof(k) + sys.getsizeof(v)
    elif isinstance(row, (list, tuple, set, frozenset)):
        for v in row:
            total += sys.getsizeof(v)
    return total


# --------------------------- per-primitive decision ------------------


@dataclass(frozen=True)
class PrimitiveDecision:
    """The resolution of one required join primitive against the backend."""

    primitive: JoinPrimitive
    capability: str
    resolution: Resolution

    def as_row(self) -> dict[str, str]:
        return {
            "primitive": self.primitive.value,
            "capability": self.capability,
            "resolution": self.resolution.value,
        }


# --------------------------- errors ----------------------------------


class UnsupportedJoinSpecError(ValueError):
    """A spec cannot run on a backend because a required primitive REJECTs.

    Carries the rejected decisions so the caller can show
    exactly which primitives the backend cannot serve — fail-closed, never a
    silent partial execution.
    """

    def __init__(self, backend: str, rejected: list[PrimitiveDecision]) -> None:
        self.backend = backend
        self.rejected = rejected
        names = ", ".join(sorted(d.primitive.value for d in rejected))
        super().__init__(
            f"backend {backend!r} rejects required join primitive(s): {names} "
            f"— spec is not executable on this backend (fail-closed)"
        )


# --------------------------- execution plan --------------------------


@dataclass
class ExecutionPlan:
    """The compiled, backend-resolved plan for a join spec.

    Abstract: it records *what* must happen (mode + per-primitive decisions +
    breaker) but holds no backend query text — generating that is the adapter's
    job (:meth:`EngineAdapter.plan`). This separation keeps the compiler pure
    and the same plan inspectable across backends.
    """

    spec: JoinSpec
    backend: str
    mode: ExecutionMode
    decisions: list[PrimitiveDecision]
    circuit_breaker: CircuitBreaker

    @property
    def is_push_down(self) -> bool:
        return self.mode is ExecutionMode.PUSH_DOWN

    @property
    def is_multi_pass(self) -> bool:
        return self.mode is ExecutionMode.MULTI_PASS

    @property
    def degraded_primitives(self) -> list[PrimitiveDecision]:
        return [d for d in self.decisions if d.resolution is Resolution.DEGRADE]

    @property
    def native_primitives(self) -> list[PrimitiveDecision]:
        return [d for d in self.decisions if d.resolution is Resolution.NATIVE]

    def decision_matrix(self) -> list[dict[str, str]]:
        """Per-primitive Native/Degrade/Reject rows, sorted for stable output.

        This is the per-primitive decision matrix as data, so a caller can
        record it rather than rely on a prose claim that "logging shows" it.
        """
        return [d.as_row() for d in sorted(self.decisions, key=lambda d: d.primitive.value)]

    def describe(self) -> dict[str, Any]:
        """Fully serializable plan summary for logging / capture."""
        return {
            "backend": self.backend,
            "mode": self.mode.value,
            "spec_name": self.spec.name,
            "decision_matrix": self.decision_matrix(),
            "circuit_breaker": self.circuit_breaker.describe(),
        }


# --------------------------- the compiler ----------------------------


def compile_join_spec(
    spec: JoinSpec,
    backend: BackendCapabilities,
    *,
    circuit_breaker: CircuitBreaker | None = None,
) -> ExecutionPlan:
    """Compile ``spec`` against ``backend`` into an :class:`ExecutionPlan`.

    Steps (all driven strictly by the capability descriptor — zero domain
    knowledge):

    1. Compute the primitive set the spec actually exercises
       (:func:`kgspin_interface.join_spec.required_primitives`).
    2. Resolve every primitive against the backend
       (:meth:`BackendCapabilities.resolve_primitive`).
    3. If any resolves REJECT → raise :class:`UnsupportedJoinSpecError`.
    4. Else if any resolves DEGRADE → :attr:`ExecutionMode.MULTI_PASS`, with a
       bounded circuit breaker (the OOM guard).
    5. Else → :attr:`ExecutionMode.PUSH_DOWN`.

    ``circuit_breaker`` lets the caller size the OOM guard; when omitted a fresh
    conservatively-bounded breaker is created (never the shared
    :data:`DEFAULT_CIRCUIT_BREAKER`, which carries mutable tallies).
    """
    required = required_primitives(spec)

    decisions: list[PrimitiveDecision] = []
    for primitive in required:
        capability = PRIMITIVE_CAPABILITY[primitive]
        resolution = backend.resolve_primitive(primitive)
        decisions.append(
            PrimitiveDecision(
                primitive=primitive,
                capability=capability.value,
                resolution=resolution,
            )
        )

    rejected = [d for d in decisions if d.resolution is Resolution.REJECT]
    if rejected:
        raise UnsupportedJoinSpecError(backend.backend, rejected)

    has_degrade = any(d.resolution is Resolution.DEGRADE for d in decisions)
    if has_degrade:
        mode = ExecutionMode.MULTI_PASS
        # A degraded plan MUST be bounded. A fresh breaker per compile so the
        # running tallies are never shared between plans.
        breaker = circuit_breaker or CircuitBreaker(
            max_rows=_DEFAULT_MAX_ROWS, max_memory_bytes=_DEFAULT_MAX_BYTES
        )
    else:
        mode = ExecutionMode.PUSH_DOWN
        # Push-down never buffers, so an unbounded breaker is fine — but honor
        # a caller-supplied one if given (lets a caller keep a uniform bound).
        breaker = circuit_breaker or CircuitBreaker.unbounded()

    return ExecutionPlan(
        spec=spec,
        backend=backend.backend,
        mode=mode,
        decisions=decisions,
        circuit_breaker=breaker,
    )
