"""Conservative surface normalization for snap matching.

Builds on the storage layer's :func:`kgspin_loom.stitch.naive_join.normalize_surface`
(lowercase, ``&``→``and``, whitespace collapse, trailing-punct strip) and adds a
SINGLE conservative step: stripping a trailing entity-form suffix so
``"Zephyr Dynamics, Inc."`` and the master's ``"Zephyr Dynamics Inc"`` compare
equal at the normalized-exact tier.

**The suffix list is caller-injected; loom's default is EMPTY**. The tiered corporate
legal-suffix gazetteer that used to live here drove *every* snap comparison from
inside the engine — domain content in a domain-agnostic engine.
A caller supplies its own :class:`NormalizationPolicy` one of two ways, mirroring
:mod:`kgspin_loom.snapping.type_policy`:

  * construct a policy and pass ``policy=`` into the normalizer, OR
  * point ``$LOOM_NORMALIZATION_POLICY_CONFIG`` at a JSON file — then
    :func:`default_policy` picks it up for every un-parameterized call.

With no injection nothing is peeled: the base normalization is the sole
transform, which is the OSS-safe default (it can only make matching STRICTER,
never merge two entities that an earlier engine kept apart). A realistic policy
lives as a test fixture (``tests/fixtures/normalization_policy.fixture.json``).

Conservative by design (Risk: normalization collisions → false positives): we do
NOT stem, drop stopwords, or strip everything to an acronym. Suffix-stripping is
the one transformation that is safe *when the caller says a suffix is
form-boilerplate rather than identifying content* — and we only strip it when
something remains.

Two tiers: SAFE suffixes are pure entity-FORM
boilerplate that never carries identity. AMBIGUOUS suffixes CAN be
identity-bearing — two entities differing only by an ambiguous suffix may be
distinct. Base normalization peels both (backward-compatible), but cross-type
snapping must NOT let a merge hinge on peeling an AMBIGUOUS suffix; see
:func:`normalize_for_match_strict`.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from kgspin_loom.stitch.naive_join import normalize_surface

__all__ = [
    "EMPTY_NORMALIZATION_POLICY",
    "NormalizationPolicy",
    "default_policy",
    "load_normalization_policy",
    "normalize_for_match",
    "normalize_for_match_strict",
    "scoped_policy",
]

# The caller injects the suffix vocabulary. loom ships NO suffix list and no
# product config path — the only path loom honours is this override.
_ENV_OVERRIDE = "LOOM_NORMALIZATION_POLICY_CONFIG"

@dataclass(frozen=True)
class NormalizationPolicy:
    """The caller's trailing-suffix vocabulary, in two tiers.

    ``safe_suffixes`` — pure entity-FORM boilerplate, peeled by both
    normalizers. ``ambiguous_suffixes`` — possibly identity-bearing, peeled by
    the lenient normalizer only. Both default EMPTY: loom ships no suffix
    gazetteer of its own.
    """

    safe_suffixes: tuple[str, ...] = ()
    ambiguous_suffixes: tuple[str, ...] = ()

    @property
    def all_suffixes(self) -> tuple[str, ...]:
        return tuple(self.safe_suffixes) + tuple(self.ambiguous_suffixes)

    def __bool__(self) -> bool:
        return bool(self.all_suffixes)

    @classmethod
    def from_dict(cls, data: dict) -> "NormalizationPolicy":
        """Parse a policy document.

        Accepts the flat shape ``{"safe_suffixes": [...], "ambiguous_suffixes":
        [...]}`` or a nested ``suffix_tiers`` block. The pre-rename key was
        removed; a document still using it parses to the EMPTY
        policy — which peels nothing, loom's documented default — rather than
        silently resolving under the dead spelling.
        """
        tiers = data.get("suffix_tiers") or data
        return cls(
            safe_suffixes=tuple(str(x).strip().lower() for x in (tiers.get("safe") or tiers.get("safe_suffixes") or ())),
            ambiguous_suffixes=tuple(str(x).strip().lower() for x in (tiers.get("ambiguous") or tiers.get("ambiguous_suffixes") or ())),
        )


#: loom's default: peel nothing. Never a suffix gazetteer.
EMPTY_NORMALIZATION_POLICY = NormalizationPolicy()


def load_normalization_policy(path: str | Path) -> NormalizationPolicy:
    """Load a policy from a JSON file (stdlib json, no third-party parser)."""
    return NormalizationPolicy.from_dict(json.loads(Path(path).read_text()))


@lru_cache(maxsize=8)
def _load_cached(path: str) -> NormalizationPolicy:
    return load_normalization_policy(path)


#: A per-instance policy in force for the current call (``ReadTimeSnapper(normalization_policy=…)``).
#: It outranks the process-wide env override, so two snappers in one process can run under two
#: policies (the caller passes its policy object, not an env var).
_SCOPED: ContextVar[NormalizationPolicy | None] = ContextVar("loom_scoped_normalization_policy", default=None)


@contextmanager
def scoped_policy(policy: NormalizationPolicy | None):
    """Run the enclosed un-parameterized normalizations under ``policy`` (``None``: no change)."""
    if policy is None:
        yield
        return
    token = _SCOPED.set(policy)
    try:
        yield
    finally:
        _SCOPED.reset(token)


def default_policy() -> NormalizationPolicy:
    """The policy for un-parameterized calls: a scoped per-instance policy, else the caller's env
    override, else EMPTY."""
    scoped = _SCOPED.get()
    if scoped is not None:
        return scoped
    path = os.environ.get(_ENV_OVERRIDE, "").strip()
    if not path:
        return EMPTY_NORMALIZATION_POLICY
    return _load_cached(path)


def normalize_for_match(surface: str, *, policy: NormalizationPolicy | None = None) -> str:
    """Normalize a surface for snap comparison (base normalize + suffix strip).

    Strips at most a short run of trailing suffixes from BOTH tiers (e.g.
    ``"… group inc"``) but never reduces the surface to empty — if only a suffix
    remains it is kept, so an entity literally named ``"Inc"`` is not normalized
    away. With no injected policy nothing is peeled.
    """
    policy = policy if policy is not None else default_policy()
    return _normalize(surface, policy.all_suffixes)


def normalize_for_match_strict(surface: str, *, policy: NormalizationPolicy | None = None) -> str:
    """Like :func:`normalize_for_match` but peels ONLY the SAFE-tier suffixes.

    AMBIGUOUS suffixes are KEPT, so two entities differing only by one stay
    distinct. The cross-type snapper requires a surface and its master to be
    equal under THIS stricter normalizer (or raw-equal) before snapping — a
    merge that only survives the lenient normalizer is refused (an
    ambiguous-suffix difference between distinct entities must not
    auto-merge).
    """
    policy = policy if policy is not None else default_policy()
    return _normalize(surface, policy.safe_suffixes)


def _normalize(surface: str, suffixes: tuple[str, ...]) -> str:
    base = normalize_surface(surface)
    # strip edge punctuation per token (base normalize only strips the whole-string
    # ends, so an internal "Dynamics, Inc." keeps the comma) and drop emptied tokens
    tokens = [t for t in (tok.strip(".,;:'\"()") for tok in base.split()) if t]
    # peel trailing suffixes, but never empty the surface out
    while len(tokens) > 1 and tokens[-1] in suffixes:
        tokens.pop()
    return " ".join(tokens)
