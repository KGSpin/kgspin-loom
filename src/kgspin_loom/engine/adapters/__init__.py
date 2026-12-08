"""Concrete backend adapters for the Join-Spec engine."""

from kgspin_loom.engine.adapters.surrealdb_adapter import (
    SURREALDB_CAPABILITIES,
    CompiledQuery,
    SurrealDBAdapter,
    SurrealPlan,
)

__all__ = [
    "SURREALDB_CAPABILITIES",
    "CompiledQuery",
    "SurrealDBAdapter",
    "SurrealPlan",
]
