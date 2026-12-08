"""Matcher contract + the surface↔master type-compatibility gate.

A matcher takes a surface and the Stage-1 candidate set and returns a
:class:`MatchOutcome` — snap (single, unambiguous) or no-snap (with a reason).
The risk dial is realized by *which* matchers the engine runs,
not by branching inside one: EXACT always; FUZZY only when opt-in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from kgspin_loom.snapping.models.resolution import MasterCandidate

# ── surface-type ↔ master-type compatibility ──────────────────────────────────
# Conservative gate: a COMPANY/ORG surface may only snap to a company or
# private-company master; a clinical-trial surface only to a clinical master. A surface whose type
# is unknown/empty is unconstrained (compatibility deferred to the identity-key
# match). This stops an offering surface ("analytics") from bridging to a COMPANY
# even before the identity-key test.
#
# The matrix is DATA, injected by the caller as a TypeCompatibilityPolicy (the
# default is the empty policy). That data widens eligibility so an ORG-class surface
# (COMPANY / RESEARCH_LAB / ISSUER) may snap to the SAME org master — enabling
# cross-type master snapping — while a denylisted type (FOOD / PERSON …) is barred
# from snapping onto an org master even when a name key collides (the poison hub).
from kgspin_loom.snapping.type_policy import (  # noqa: E402
    TypeCompatibilityPolicy,
    default_policy,
)


def type_compatible(
    surface_type: str,
    master_type: str,
    *,
    policy: TypeCompatibilityPolicy | None = None,
) -> bool:
    """Is ``master_type`` an allowed snap target for a surface of ``surface_type``?

    Delegates to the injected ``policy`` (default: the repo-root config). Unknown/
    empty surface types remain permissive — the identity-key test is then the sole
    gate — preserving the pre-cross-type contract.
    """
    return (policy or default_policy()).compatible(surface_type, master_type)


@dataclass
class MatchOutcome:
    """The result of one matcher pass over the candidate set."""

    matched: bool
    reason: str
    candidate: MasterCandidate | None = None
    snap_method: str = "none"
    confidence: float = 0.0
    similarity: float | None = None


class Matcher(Protocol):
    """Decide snap / no-snap / ambiguous for a surface against its candidates."""

    def match(self, surface: str, candidates: list[MasterCandidate]) -> MatchOutcome: ...
