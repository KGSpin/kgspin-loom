"""Domain-agnostic, data-derived membership gate.

The membership gate answers one question: *is this entity a member of this
world?* Historically that answer leaked domain knowledge — hard-coded class
lists and ``if domain == "..."`` branches scattered through the builder. This
module makes the gate strictly **data-derived** and **spec-driven**:

* **Class-code-data-derived.** Class membership is decided by iterating the
  class-code range table (data: ``class -> (lo, hi)``, **injected** from the
  world-definition registry — loom ships no industry classification table)
  and the world's admitted-class list (data). There is no
  ``if class_name == "<some industry>"`` branch anywhere — adding a class is a
  data edit, never a code edit.
* **Spec-driven.** Each world contributes a :class:`MembershipSpec` (its
  admitted classes); the gate carries no world names of its own.
* **Branch natively on missing domains.** Gate lookup is a dict ``.get`` against
  a registry built from the world definitions — an unknown world resolves to
  ``None`` (fail-closed), never an explicit string comparison. The gate exists
  to refuse spend, so an unknown class code, an unknown world, and an
  unparseable code all fail **closed**.

Axis naming: the axis
was welded to one industry classification scheme's name. It is now the generic
``class_code`` axis — ``class_code`` (the code), ``class_name`` (the admitted
class it falls in), ``code_ranges`` (the injected range table). The pre-rename
config keys were accepted for one deprecation window and are now **removed**;
a world definition
still carrying them fails loudly, naming the canonical key. The deployment
labels the axis for its own operators via the world definition's ``key_label``.

This is the canonical membership implementation; the builder delegates to it.
The domain-agnostic audit (``tests/test_domain_agnostic_audit.py``) asserts this
module carries no industry vocabulary literals.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable

from kgspin_loom.removed_names import REMOVED_BY, no_such_field, unexpected_kwargs

__all__ = [
    "MembershipDecision",
    "MembershipGate",
    "MembershipSpec",
    "build_gate_registry",
    "gate_for",
]

_CODE_WIDTH = 4


def _normalize_code(code: str | int | None) -> str | None:
    """A class code as a zero-padded fixed-width string, or ``None`` if not a code.

    Fixed-width zero padding makes lexicographic comparison against the range
    table valid (the ranges are fixed-width numeric strings). A non-numeric or
    over-long value is not a code → ``None`` (the caller fails closed).
    """
    s = str(code or "").strip()
    if not s.isdigit() or len(s) > _CODE_WIDTH:
        return None
    return s.zfill(_CODE_WIDTH)


@dataclass(frozen=True)
class MembershipSpec:
    """A world's membership rule — pure data, no domain names in code.

    ``admitted_classes`` is the ordered list of class keys the world admits
    (e.g. drawn from a world-definition registry entry). ``code_ranges`` maps
    each class to its inclusive ``(lo, hi)`` fixed-width numeric range. Both are
    **required, injected data** — loom ships no industry classification table of
    its own; the ranges travel in with the world definition.
    """

    admitted_classes: tuple[str, ...]
    code_ranges: Mapping[str, tuple[str, str]]

    def __post_init__(self) -> None:
        unknown = [c for c in self.admitted_classes if c not in self.code_ranges]
        if unknown:
            raise ValueError(
                f"membership spec admits classes {unknown} absent from the "
                f"class-code range table {sorted(self.code_ranges)} — fail "
                f"closed at build time"
            )

    def __getattr__(self, name: str):  # pragma: no cover - error path only
        raise no_such_field(self, name)

    @classmethod
    def from_world_definition(
        cls,
        world_def: dict,
        *,
        code_ranges: Mapping[str, tuple[str, str]] | None = None,
        **removed,
    ) -> "MembershipSpec":
        """Build a spec from a world-definition registry entry (data-driven).

        Reads the admitted-class list (``membership.admitted_classes``) and the
        class-code range table (``membership.code_ranges``) straight off the
        registry data. The pre-rename keys were removed: a
        world definition still carrying them raises below, naming
        ``membership.code_ranges``, and the pre-rename kwarg raises a
        ``TypeError`` naming ``code_ranges``.

        The range table is taken from the explicit ``code_ranges`` argument when
        given, else from the world definition. It is **required data** — loom
        ships no classification table; a world definition that
        omits it fails closed.
        """
        if removed:
            raise unexpected_kwargs(
                "MembershipSpec.from_world_definition", removed, ("code_ranges",)
            )
        membership = world_def.get("membership") or {}
        classes = tuple(membership.get("admitted_classes") or ())
        ranges = code_ranges if code_ranges is not None else membership.get("code_ranges")
        if not ranges:
            raise ValueError(
                "membership spec requires a class-code range table "
                "(class -> (lo, hi)); supply it on the world definition's "
                "membership.code_ranges or pass code_ranges= — loom ships no "
                "classification table"
            )
        ranges = {k: tuple(v) for k, v in ranges.items()}
        return cls(admitted_classes=classes, code_ranges=ranges)


# Match-type vocabulary (soft-lead, not silent). A result
# is STRUCTURALLY labeled so a downstream consumer can tell an exact lake hit from
# a softer external-fallback lead from an honest empty — never inferred from prose.
MATCH_EXACT = "exact"        # the lake holds an authoritative record for the seed
MATCH_FALLBACK = "fallback"  # the lake is silent; an external authority answered
MATCH_NONE = "none"          # honest empty — no lake record, no fallback authority


@dataclass(frozen=True)
class MembershipDecision:
    """The gate's verdict for one entity, with self-explaining provenance.

    ``class_code`` is the entity's code on the injected classification axis and
    ``class_name`` the admitted class it fell in (``None`` when it fell in
    none). ``match_type`` STRUCTURALLY labels the provenance tier of the answer
    (:data:`MATCH_EXACT` / :data:`MATCH_FALLBACK` / :data:`MATCH_NONE`) so a
    soft/fallback lead is never silently conflated with an exact lake hit, and an
    honest empty is a first-class, labeled return — not a swallowed ``None``.
    """

    member: bool
    class_code: str
    class_name: str | None
    in_lake: bool
    evidence: str
    reason: str
    match_type: str = MATCH_NONE

    def __getattr__(self, name: str):  # pragma: no cover - error path only
        raise no_such_field(self, name)

    def as_dict(self, member_key: str, *, key_label: str = "member_key") -> dict:
        """Render in the ``check_membership`` dict shape (builder compat).

        ``key_label`` names the payload field carrying the member key — the
        deployment's column vocabulary (injected via
        the world definition's ``membership.key_label``, never a loom literal).
        """
        return {
            key_label: member_key,
            "member": self.member,
            "class_code": self.class_code,
            "class_name": self.class_name,
            "in_lake": self.in_lake,
            "evidence": self.evidence,
            "reason": self.reason,
            "match_type": self.match_type,
        }


class MembershipGate:
    """Decides membership for one world from its :class:`MembershipSpec`."""

    def __init__(self, spec: MembershipSpec) -> None:
        self._spec = spec

    @property
    def admitted_classes(self) -> tuple[str, ...]:
        return self._spec.admitted_classes

    def classify(self, class_code: str | int | None) -> str | None:
        """Which admitted class (if any) a class code falls in — data-iterated.

        Walks the admitted classes in order and returns the first whose range
        contains the code. Non-code input and codes outside every admitted range
        return ``None`` (fail closed). No per-class literal branching.
        """
        code = _normalize_code(class_code)
        if code is None:
            return None
        for cls in self._spec.admitted_classes:
            lo, hi = self._spec.code_ranges[cls]
            if lo <= code <= hi:
                return cls
        return None

    def is_member(self, class_code: str | int | None) -> bool:
        """True iff the class code falls in an admitted class."""
        return self.classify(class_code) is not None

    def decide(
        self,
        member_key: str,
        *,
        lake_lookup: Callable[[str], dict | None],
        class_code_fallback: Callable[[str], str | None] | None = None,
        code_field: str = "class_code",
        **removed,
    ) -> MembershipDecision:
        """Decide membership for ``member_key`` — lake first, fallback second.

        ``lake_lookup(member_key)`` returns the lake's record for the key (a
        dict carrying the class code and provenance) or ``None``; ``code_field``
        names the code column on that record (data — the deployment's own
        vocabulary, defaulting to the generic ``class_code``). A lake record
        that does not carry ``code_field`` fails **closed**; the pre-rename
        column name is no longer read as a fallback.

        ``class_code_fallback`` (optional) returns a class code from an external
        authority when the lake has nothing; its pre-rename kwarg spelling was
        removed and raises a ``TypeError`` naming this one. An unknown code
        fails **closed** — the gate refuses spend rather than guessing. Keys are
        case-normalized UPPER (the legacy contract for short symbol-style keys).
        """
        if removed:
            raise unexpected_kwargs(
                "MembershipGate.decide", removed, ("class_code_fallback",)
            )
        member_key = member_key.upper()

        hit = lake_lookup(member_key)
        if hit:
            code = self._code_of(hit, code_field)
            cls = self.classify(code)
            return MembershipDecision(
                member=cls is not None,
                class_code=code,
                class_name=cls,
                in_lake=True,
                evidence=(
                    f"lake record {hit.get('span_id', hit.get('id', '?'))} "
                    f"(doc {hit.get('doc_id', '?')}) carries {code_field}={code}"
                ),
                reason=self._reason(code, cls, in_lake=True),
                match_type=MATCH_EXACT,
            )

        code = class_code_fallback(member_key) if class_code_fallback is not None else None
        if code:
            cls = self.classify(code)
            return MembershipDecision(
                member=cls is not None,
                class_code=str(code),
                class_name=cls,
                in_lake=False,
                evidence=f"external fallback {code_field}={code}",
                reason=self._reason(str(code), cls, in_lake=False),
                match_type=MATCH_FALLBACK,
            )

        return MembershipDecision(
            member=False,
            class_code="",
            class_name=None,
            in_lake=False,
            evidence="no lake record, no fallback authority",
            reason=("class code unknown — membership fails closed "
                    "(the gate refuses spend, never guesses)"),
            match_type=MATCH_NONE,
        )

    @staticmethod
    def _code_of(hit: Mapping, code_field: str) -> str:
        """The class code on a lake record — the injected column only.

        A record without ``code_field`` yields the empty code, which fails
        closed downstream. The pre-rename column fallback was removed;
        a deployment whose lake column differs injects it via
        the world definition's ``membership.code_field``.
        """
        return str(hit.get(code_field, ""))

    def _reason(self, code: str, cls: str | None, *, in_lake: bool) -> str:
        if cls is not None:
            lo, hi = self._spec.code_ranges[cls]
            where = "" if in_lake else " (not yet in the lake — on-demand extraction path)"
            return f"class code {code} ∈ {cls} ({lo}-{hi}){where}"
        return f"class code {code} outside admitted classes {list(self._spec.admitted_classes)}"


# ---------------------------------------------------------------------------
# Registry: one gate per world, looked up by NAME via dict.get (fail-closed).
# This is the "branch natively on missing domain names" contract — no explicit
# string comparisons against world names anywhere.
# ---------------------------------------------------------------------------


def build_gate_registry(
    registry_data: dict,
    *,
    code_ranges: Mapping[str, tuple[str, str]] | None = None,
    **removed,
) -> dict[str, MembershipGate]:
    """Build ``{world_name: MembershipGate}`` from a world-definition registry.

    Roadmap-only worlds and worlds with no ``membership`` block at all (no
    servable membership) are skipped. Every gate is built from data; the world
    name is only ever a dict key, never a code branch.

    A world that DOES declare a membership block but no ``admitted_classes``
    raises: silently dropping it out of the registry would turn a
    misconfiguration into an indistinguishable fail-closed lookup. That is the
    shape a world definition still written in the removed pre-rename keys has,
    so the error names the canonical key.
    """
    if removed:
        raise unexpected_kwargs("build_gate_registry", removed, ("code_ranges",))
    gates: dict[str, MembershipGate] = {}
    for name, world in (registry_data.get("worlds") or {}).items():
        if world.get("roadmap"):
            continue
        membership = world.get("membership") or {}
        if not membership:
            continue
        if not membership.get("admitted_classes"):
            raise ValueError(
                f"world {name!r} declares a membership block with keys "
                f"{sorted(membership)} but no 'admitted_classes'; the "
                f"admitted-class list and 'code_ranges' are required data on "
                f"the membership block — {REMOVED_BY}"
            )
        spec = MembershipSpec.from_world_definition(world, code_ranges=code_ranges)
        gates[name] = MembershipGate(spec)
    return gates


def gate_for(registry: Mapping[str, MembershipGate], domain: str) -> MembershipGate | None:
    """Resolve the gate for a world/domain name — ``.get`` (fail-closed).

    Returns ``None`` for an unknown or roadmap-only world. The caller treats a
    missing gate as "not a servable world" — the native missing-domain branch,
    with no explicit ``if domain == ...`` comparison.
    """
    return registry.get(domain)
