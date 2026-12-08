"""Capability-driven Join-Spec compiler."""

from kgspin_loom.engine.compiler.join_spec_compiler import (
    DEFAULT_CIRCUIT_BREAKER,
    CircuitBreaker,
    CircuitBreakerTripped,
    ExecutionMode,
    ExecutionPlan,
    PrimitiveDecision,
    UnsupportedJoinSpecError,
    compile_join_spec,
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
