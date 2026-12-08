"""Data-driven surface-type ↔ master-type compatibility policy (cross-type ER).

This module ships the **shape** + the **loader** of an injectable cross-type
snap-eligibility policy. It ships NO domain content: loom
is a domain-agnostic OSS engine, so the entity-class equivalences (ORG /
CLINICAL), the master-table bindings, and the poison-hub denylist (FOOD / PERSON)
are all supplied by the **caller** — never baked in here.

The risk that cross-type entity resolution introduces is a *false merge*: snapping
``FOOD|apple`` onto the ``apple`` company master because the name string collides.
The guard against it must be DATA, not a hard-coded ``if surface_type == "FOOD"``
branch — and that data is the caller's :class:`TypeCompatibilityPolicy`, injected
into the snapper. A caller supplies it one of two ways:

  * construct/load a policy and pass it into the snapper/matcher directly, OR
  * point ``$LOOM_TYPE_COMPAT_CONFIG`` at the caller's YAML — then
    :func:`load_type_compatibility` / :func:`default_policy` pick it up.

**loom's own default is the EMPTY policy** (:func:`default_policy` with no env
override) — permissive, no classes, no denylist. This is the OSS-safe default: with
no injected domain knowledge the identity-key match is the sole gate, exactly the
pre-cross-type snapping contract. A realistic policy lives only as a *test fixture*
(``tests/fixtures/type_compatibility.fixture.yaml``), injected by the cross-type-ER
tests through the env override.

Policy semantics (mirrors the fixture YAML header):

  * ``classes`` — equivalence classes of types that may denote the same real-world
    entity, each carrying the master tables a member surface may snap onto. THIS is
    what lets two cross-TYPE surfaces of one entity resolve to one master id.
  * ``incompatible`` — a hard denylist: never snap onto a master even if a name key
    collides (the poison-hub guard).
  * unknown / empty surface types stay PERMISSIVE — the identity-key match is then
    the sole gate. This preserves the pre-cross-type snapping contract exactly.

Widening eligibility is the ONLY thing this policy does. The snap itself still
demands an exact identity-key match on exactly one master; the
risk dial stays conservative-exact-first.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

# The caller injects domain content. loom ships NO product config path: the only path loom honours is the caller's ``$LOOM_TYPE_COMPAT_CONFIG``
# override. With no override the default policy is EMPTY (see :func:`default_policy`).
_ENV_OVERRIDE = "LOOM_TYPE_COMPAT_CONFIG"


def _norm_type(t: str) -> str:
    return (t or "").strip().upper()


@dataclass(frozen=True)
class TypeClass:
    """One equivalence class: member types + the master tables they may snap onto."""

    name: str
    members: frozenset[str]
    master_types: frozenset[str]


@dataclass(frozen=True)
class TypeCompatibilityPolicy:
    """Injectable, data-driven cross-type snap-eligibility policy.

    Built from :func:`load_type_compatibility`. Pure data + lookups — no I/O, no
    branches keyed on specific domain values, so a Dry-Run sweep can swap policies
    without touching code.
    """

    classes: tuple[TypeClass, ...] = ()
    incompatible: frozenset[str] = frozenset()
    version: int = 0
    source_path: str = ""

    # -- derived lookups (built once) --------------------------------------
    _member_index: dict[str, tuple[TypeClass, ...]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        index: dict[str, list[TypeClass]] = {}
        for cls in self.classes:
            for m in cls.members:
                index.setdefault(m, []).append(cls)
        object.__setattr__(
            self, "_member_index", {k: tuple(v) for k, v in index.items()}
        )

    # -- the contract ------------------------------------------------------
    def classes_for(self, surface_type: str) -> tuple[TypeClass, ...]:
        """Equivalence classes a surface type belongs to (possibly several)."""
        return self._member_index.get(_norm_type(surface_type), ())

    def class_names_for(self, surface_type: str) -> tuple[str, ...]:
        return tuple(c.name for c in self.classes_for(surface_type))

    def compatible(self, surface_type: str, master_type: str) -> bool:
        """May a ``surface_type`` surface snap onto a ``master_type`` master?

        * empty/unknown surface type → ``True`` (permissive; identity key is the
          sole gate — preserves the pre-cross-type contract).
        * a classed type → ``True`` iff the master table is in one of its classes'
          ``master_types`` (the positive constraint).
        * a denylisted type → ``False`` (poison-hub guard; overrides permissiveness).
        * any other type → ``True`` (permissive).
        """
        st = _norm_type(surface_type)
        if not st:
            return True
        classes = self._member_index.get(st)
        if classes:
            return any(master_type in c.master_types for c in classes)
        if st in self.incompatible:
            return False
        return True

    def master_types_for(self, surface_type: str) -> tuple[str, ...]:
        """The master tables a surface type may snap onto (union over its classes).

        Empty for a denylisted or out-of-class type — so a caller can refuse to
        treat such a surface as a master (it has no legitimate master table).
        Sorted for deterministic routing.
        """
        out: set[str] = set()
        for c in self.classes_for(surface_type):
            out.update(c.master_types)
        return tuple(sorted(out))

    def in_a_class(self, surface_type: str) -> bool:
        """Is this surface type a member of any equivalence class? (org/clinical)."""
        return bool(self.classes_for(surface_type))

    def same_class(self, type_a: str, type_b: str) -> bool:
        """Do two surface types share at least one equivalence class?

        Used to label a snap as genuinely cross-TYPE-but-same-CLASS (e.g.
        ``RESEARCH_LAB`` vs ``COMPANY`` are both ``ORG``) for lineage + audit.
        """
        a = set(self.classes_for(type_a))
        return bool(a and a & set(self.classes_for(type_b)))

    def shared_class_name(self, type_a: str, type_b: str) -> str | None:
        for c in self.classes_for(type_a):
            if c in self.classes_for(type_b):
                return c.name
        return None

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "source_path": self.source_path,
            "classes": {
                c.name: {
                    "members": sorted(c.members),
                    "master_types": sorted(c.master_types),
                }
                for c in self.classes
            },
            "incompatible": sorted(self.incompatible),
        }


# The OSS-safe default: an EMPTY policy. No classes, no denylist → every surface
# type stays permissive (the identity key is the sole gate). loom ships zero domain
# content; the caller injects the real policy.
EMPTY_POLICY = TypeCompatibilityPolicy()


def load_type_compatibility(path: str | Path | None = None) -> TypeCompatibilityPolicy:
    """Load a policy from a YAML file (the caller's, or the env override).

    Resolution order: explicit ``path`` → ``$LOOM_TYPE_COMPAT_CONFIG`` →
    :data:`EMPTY_POLICY`. loom ships NO product config, so with neither a path nor
    the env override this returns the empty (permissive) policy rather than reading
    any bundled domain file.
    """
    resolved = path or os.environ.get(_ENV_OVERRIDE)
    if not resolved:
        return EMPTY_POLICY
    resolved = Path(resolved)
    data = yaml.safe_load(resolved.read_text()) or {}
    classes = tuple(
        TypeClass(
            name=name,
            members=frozenset(_norm_type(m) for m in (spec.get("members") or [])),
            master_types=frozenset(spec.get("master_types") or []),
        )
        for name, spec in (data.get("classes") or {}).items()
    )
    return TypeCompatibilityPolicy(
        classes=classes,
        incompatible=frozenset(_norm_type(t) for t in (data.get("incompatible") or [])),
        version=int(data.get("version", 0)),
        source_path=str(resolved),
    )


@lru_cache(maxsize=None)
def _load_cached(path: str) -> TypeCompatibilityPolicy:
    return load_type_compatibility(path)


def default_policy() -> TypeCompatibilityPolicy:
    """The process-wide default policy — EMPTY unless the caller injects one.

    With ``$LOOM_TYPE_COMPAT_CONFIG`` set, loads (and memoizes per path) the caller's
    YAML; otherwise returns :data:`EMPTY_POLICY`. Injected as the fallback by
    :func:`kgspin_loom.snapping.matchers.base.type_compatible` and the cross-type
    snapper, so an OSS deployment with no domain config stays permissive (identity is
    the sole gate) and a caller that supplies config picks it up with no signature
    change.
    """
    env = (os.environ.get(_ENV_OVERRIDE) or "").strip()
    if env:
        return _load_cached(env)
    return EMPTY_POLICY
