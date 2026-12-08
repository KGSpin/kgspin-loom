"""Domain-agnostic, spec-driven membership gating."""

from kgspin_loom.gates.membership_gate import (
    MATCH_EXACT,
    MATCH_FALLBACK,
    MATCH_NONE,
    MembershipDecision,
    MembershipGate,
    MembershipSpec,
    build_gate_registry,
    gate_for,
)

__all__ = [
    "MATCH_EXACT",
    "MATCH_FALLBACK",
    "MATCH_NONE",
    "MembershipDecision",
    "MembershipGate",
    "MembershipSpec",
    "build_gate_registry",
    "gate_for",
]
