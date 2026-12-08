"""Lens bridge rules.

Recursive expansion is **lens-agnostic**; the only per-lens difference is the
*bridge rule* — which shared entity-types constitute a valid inter-graph bridge
(AI bridges on ``CHIP``; clinical on ``DRUG``; news on ``COMPANY``/``PERSON``).

This module ships the generic **mechanism** (:class:`BridgeRule`) and ZERO domain
vocabulary — no "CHIP", no "AI", no SIC families (the domain-agnostic boundary).
Lens *instances* are data the caller or test layer supplies (the
bridge entity-types come from the lens's join-spec). When constructed from a
join-spec, the rule records the spec's version so a stitched world-graph's
provenance carries the join-spec it was built with.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BridgeRule:
    """Which shared canonical entities may bridge two source-graphs.

    ``bridge_entity_types`` is the admitted set (upper-cased entity-type labels);
    **empty means "any shared canonical entity bridges"** (the permissive default
    used by the no-op/parity path). ``join_spec_version`` is stamped into the
    world-graph provenance when the rule derives from a join-spec.
    """

    name: str = ""
    bridge_entity_types: frozenset[str] = frozenset()
    join_spec_version: str | None = None

    def admits(self, canonical_key: str, key_meta: dict) -> bool:
        """Does this canonical entity count as a valid bridge under the lens?"""
        if not self.bridge_entity_types:
            return True
        etype = (key_meta.get("entity_type") or "").strip().upper()
        return etype in self.bridge_entity_types

    @classmethod
    def from_entity_types(
        cls, entity_types, *, name: str = "", join_spec_version: str | None = None
    ) -> "BridgeRule":
        """Build a rule from a set of bridge entity-type labels (supplied as data)."""
        return cls(
            name=name,
            bridge_entity_types=frozenset(t.strip().upper() for t in entity_types if t),
            join_spec_version=join_spec_version,
        )

    @classmethod
    def from_join_spec(cls, spec, bridge_entity_types, *, name: str = "") -> "BridgeRule":
        """Build a rule for a join-spec lens, stamping the spec version.

        The bridge entity-types are still supplied by the lens author (loom ships
        no domain vocabulary); the spec contributes its version for provenance. A
        future iteration may derive the bridge types from the spec's structural
        paths — kept explicit here so the domain-agnostic boundary is unambiguous.
        """
        version = getattr(spec, "join_spec_version", None) or getattr(spec, "name", None)
        return cls.from_entity_types(
            bridge_entity_types,
            name=name or (getattr(spec, "name", "") or ""),
            join_spec_version=version,
        )


# The permissive default: any shared canonical entity bridges (parity / no-op
# lens, per the "no-op join-spec first" discipline).
ANY_ENTITY_BRIDGE = BridgeRule(name="any-entity")
