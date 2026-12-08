"""Unit tests for the capability-driven Join-Spec compiler.

Covers: native push-down, graceful degrade → multi-pass, fail-closed reject,
and the degraded-path circuit breaker (the OOM guard).
"""

from __future__ import annotations

import pytest

from kgspin_interface.join_spec import (
    BackendCapabilities,
    Capability,
    ComparisonOperator,
    ComparisonPredicate,
    CycleHandling,
    Guards,
    Hop,
    HopDirection,
    JoinSpec,
    PathDefinition,
    Resolution,
    SeedRetrieval,
    StructuralJoin,
)

from kgspin_loom.engine.compiler import (
    CircuitBreaker,
    CircuitBreakerTripped,
    ExecutionMode,
    UnsupportedJoinSpecError,
    compile_join_spec,
)


def _simple_spec(**seed_kw) -> JoinSpec:
    return JoinSpec(
        join_spec_version="1.0",
        name="t",
        seed_retrieval=SeedRetrieval(entity_type="A", **seed_kw),
        structural_join=StructuralJoin(
            paths=[PathDefinition(hops=[Hop(edge_type="e", direction=HopDirection.OUTBOUND)])]
        ),
    )


NATIVE_BACKEND = BackendCapabilities(
    backend="native",
    default_resolution=Resolution.REJECT,
    resolutions={
        Capability.NATIVE_GRAPH_TRAVERSAL: Resolution.NATIVE,
        Capability.DIRECTED_EDGES: Resolution.NATIVE,
        Capability.ATTRIBUTE_FILTER: Resolution.NATIVE,
        Capability.RESULT_LIMIT: Resolution.NATIVE,
        Capability.CYCLE_DETECTION: Resolution.NATIVE,
    },
)


def test_all_native_is_push_down():
    spec = _simple_spec(
        predicate=ComparisonPredicate(field="x", operator=ComparisonOperator.EQ, value=1),
        limit=10,
    )
    plan = compile_join_spec(spec, NATIVE_BACKEND)
    assert plan.mode is ExecutionMode.PUSH_DOWN
    assert plan.is_push_down
    assert all(d.resolution is Resolution.NATIVE for d in plan.decisions)
    # push-down never buffers → unbounded breaker is acceptable
    assert plan.circuit_breaker.is_unbounded


def test_degrade_is_multi_pass_with_bounded_breaker():
    degrade_traversal = BackendCapabilities(
        backend="relational",
        default_resolution=Resolution.REJECT,
        resolutions={
            Capability.NATIVE_GRAPH_TRAVERSAL: Resolution.DEGRADE,
            Capability.DIRECTED_EDGES: Resolution.NATIVE,
        },
    )
    spec = _simple_spec()
    plan = compile_join_spec(spec, degrade_traversal)
    assert plan.mode is ExecutionMode.MULTI_PASS
    assert plan.is_multi_pass
    # a degraded plan MUST be bounded (OOM guard)
    assert not plan.circuit_breaker.is_unbounded
    assert plan.circuit_breaker.max_rows > 0
    assert plan.circuit_breaker.max_memory_bytes > 0
    assert plan.degraded_primitives  # at least one degraded


def test_reject_raises_fail_closed():
    spec = _simple_spec()  # needs traversal; reject backend
    reject_backend = BackendCapabilities(
        backend="kv", default_resolution=Resolution.REJECT,
    )
    with pytest.raises(UnsupportedJoinSpecError) as exc:
        compile_join_spec(spec, reject_backend)
    assert reject_backend.backend == "kv"
    assert exc.value.rejected  # carries the offending decisions


def test_reject_wins_over_degrade():
    """If any primitive REJECTs, the whole plan is reject even with degrades."""
    mixed = BackendCapabilities(
        backend="mixed",
        default_resolution=Resolution.REJECT,
        resolutions={
            Capability.NATIVE_GRAPH_TRAVERSAL: Resolution.DEGRADE,
            Capability.DIRECTED_EDGES: Resolution.REJECT,
        },
    )
    with pytest.raises(UnsupportedJoinSpecError):
        compile_join_spec(_simple_spec(), mixed)


def test_decision_matrix_is_stable_and_complete():
    spec = _simple_spec(
        predicate=ComparisonPredicate(field="x", operator=ComparisonOperator.EQ, value=1),
        limit=5,
    )
    plan = compile_join_spec(spec, NATIVE_BACKEND)
    matrix = plan.decision_matrix()
    names = [row["primitive"] for row in matrix]
    assert names == sorted(names)  # stable order
    for row in matrix:
        assert set(row) == {"primitive", "capability", "resolution"}


def test_caller_can_size_the_breaker():
    degrade = BackendCapabilities(
        backend="d",
        default_resolution=Resolution.REJECT,
        resolutions={
            Capability.NATIVE_GRAPH_TRAVERSAL: Resolution.DEGRADE,
            Capability.DIRECTED_EDGES: Resolution.NATIVE,
        },
    )
    br = CircuitBreaker(max_rows=7, max_memory_bytes=1024)
    plan = compile_join_spec(_simple_spec(), degrade, circuit_breaker=br)
    assert plan.circuit_breaker is br


# --------------------------- circuit breaker -------------------------


def test_breaker_trips_on_rows():
    br = CircuitBreaker(max_rows=3, max_memory_bytes=10**9)
    for _ in range(3):
        br.admit({"a": 1})
    assert br.rows == 3
    with pytest.raises(CircuitBreakerTripped) as exc:
        br.admit({"a": 1})
    assert exc.value.kind == "rows"
    assert exc.value.limit == 3


def test_breaker_trips_on_memory():
    br = CircuitBreaker(max_rows=10**9, max_memory_bytes=1)
    with pytest.raises(CircuitBreakerTripped) as exc:
        br.admit({"big": "x" * 1000})
    assert exc.value.kind == "memory_bytes"


def test_breaker_does_not_retain_offending_row():
    br = CircuitBreaker(max_rows=2, max_memory_bytes=10**9)
    br.admit({"a": 1})
    br.admit({"a": 2})
    with pytest.raises(CircuitBreakerTripped):
        br.admit({"a": 3})
    # tally stayed at the last admitted count — the tripping row was not retained
    assert br.rows == 2


def test_unbounded_breaker_never_trips():
    br = CircuitBreaker.unbounded()
    assert br.is_unbounded
    for i in range(10_000):
        br.admit({"i": i})
    assert br.rows == 0  # unbounded does not even tally


def test_breaker_reset():
    br = CircuitBreaker(max_rows=5, max_memory_bytes=10**9)
    br.admit({"a": 1})
    br.reset()
    assert br.rows == 0 and br.bytes == 0


def test_cycle_handling_requires_cycle_guard_primitive():
    """A spec asking for cycle handling pulls in the CYCLE_GUARD primitive."""
    spec = JoinSpec(
        join_spec_version="1.0",
        seed_retrieval=SeedRetrieval(entity_type="A"),
        structural_join=StructuralJoin(
            paths=[PathDefinition(hops=[Hop(edge_type="e")])],
            guards=Guards(cycle_handling=CycleHandling.DEDUP_NODES),
        ),
    )
    # NATIVE_BACKEND maps cycle detection native → still push-down
    plan = compile_join_spec(spec, NATIVE_BACKEND)
    prim_names = {d.primitive.value for d in plan.decisions}
    assert "cycle_guard" in prim_names
