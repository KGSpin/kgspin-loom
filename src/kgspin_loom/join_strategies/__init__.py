"""Join strategies that execute a compiled Join-Spec over a World.

The no-op parity strategy is the anchor: it expresses loom's legacy hard-coded
cross-corpus stitch as a portable Join-Spec and runs it through the new
compiler/adapter architecture, proving zero-delta parity with the legacy branch
before any domain-agnostic refactor builds on top.
"""

from kgspin_loom.join_strategies.no_op_parity import (
    NoOpJoinParams,
    ParityResult,
    join_params_from_spec,
    legacy_no_op_join_spec,
    run_no_op_parity,
)

__all__ = [
    "NoOpJoinParams",
    "ParityResult",
    "join_params_from_spec",
    "legacy_no_op_join_spec",
    "run_no_op_parity",
]
