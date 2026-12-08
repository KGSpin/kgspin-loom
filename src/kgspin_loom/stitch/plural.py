"""Deterministic, conservative English plural stripping ("GPUs" vs "GPU").

Plurality blocking the non-master merge is a
normalization defect, not an ER-fuzzy-matching one. The fix is EXACT-AFTER-
NORMALIZATION: fold "GPUs" and "GPU" onto the same normalized surface, then let
the existing exact-equality non-master key do its job — never a fuzzy/stemming
predicate.

Conservative by design, mirroring :mod:`kgspin_loom.snapping.normalize`'s legal-
suffix stripper:

  * no stemming, no dictionary, no ``-ies`` -> ``y`` swap (ambiguous — "series"/
    "species" are invariant, "belies" would wrongly become "bely"; NEVER
    "trivially safe" enough to automate, so it is not attempted at all);
  * operates on exactly the FINAL token of an already base-normalized surface
    (mirrors the legal-suffix stripper's trailing-token scope);
  * tokens of length <= 3 are left untouched (too short to plural-strip safely
    — "us"/"as"/"vs" and the 3-char acronym class "aws"/"ses"/"sms" are all
    excluded by the length guard);
  * a folded RESULT must be >= 3 chars and contain a vowel, else the token is
    returned unchanged (an all-consonant result like "https"->"http" or a
    2-char stump like "axes"->"ax" is an acronym/mangle, never a singular);
  * tokens ending in ``-sis`` are never folded (Greek singulars — "analysis",
    "thesis", "basis", "diagnosis" — end in "s" without being plurals);
  * a conservative EXCEPTION LIST protects the sibilant/`-us`/`-as` class where a
    naive trailing-``s``/``es`` strip is wrong in EITHER direction ("gas"->"ga",
    "buses"->"buse"), plus invariant/mass/proper-noun forms ("news", "windows",
    "philips") where the fold would be a false merge;
  * an IRREGULAR-FOLD MAP handles the silent-e sibilant class the ``-ches``/
    ``-xes`` rule cannot distinguish ("caches" is "cache"+s, not "cach"+es):
    listed plurals fold to their EXPLICIT singular, so "cache"/"caches" merge.

This is loom MECHANISM config: the
DEFAULT exception list below is generic English irregular-plural protection —
not domain/business vocabulary — so loom ships it directly (unlike
``snapping.type_policy``'s EMPTY domain-content default). A caller may still
ADD to it via ``$LOOM_PLURAL_EXCEPTIONS_CONFIG`` (mirrors
``$LOOM_TYPE_COMPAT_CONFIG``'s env-override injection shape) — the caller's
list is UNIONED with the built-in default (additive, not replacing it), so
opting in can never silently drop the built-in safety net.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

# The caller may EXTEND (never replace) loom's own conservative default via this
# env-var-injected YAML file. Mirrors `snapping.type_policy`'s `$LOOM_TYPE_COMPAT_CONFIG`
# shape; unlike that policy, loom's own default here is non-empty (this is domain-blind
# MECHANISM config, not domain content).
_ENV_OVERRIDE = "LOOM_PLURAL_EXCEPTIONS_CONFIG"

# Generic English nouns ending in a sibilant ``s``/``us``/``as`` whose singular
# ALREADY ends in "s" (so stripping a bare trailing "s" mangles it: "gas"->"ga")
# and whose "-es" plural is likewise NOT a safe "-es" strip in general (the
# "-ses" ending is genuinely ambiguous with words like "purse"/"purses", where
# the correct strip IS the plain trailing "s" — see module docstring). Both the
# singular and the "-es"-plural spelling are listed so neither direction mangles.
# Domain-blind: general-vocabulary English, not business/product content.
DEFAULT_PLURAL_EXCEPTIONS: frozenset[str] = frozenset({
    "gas", "gases",
    "bus", "buses",
    "atlas", "atlases",
    "virus", "viruses",
    "status", "statuses",
    "campus", "campuses",
    "circus", "circuses",
    "chorus", "choruses",
    "focus", "focuses",
    "bonus", "bonuses",
    "census", "censuses",
    "corpus", "corpuses",
    "stimulus", "stimuluses",
    "surplus", "surpluses",
    "hiatus", "hiatuses",
    "nucleus", "nucleuses",
    "syllabus", "syllabuses",
    "cactus", "cactuses",
    "octopus", "octopuses",
    "walrus", "walruses",
    "plus", "pluses",
    "iris", "irises",
    "cannabis",
    # invariant nouns (singular == plural) — no rule below can detect these
    # without a dictionary, so they must be listed explicitly.
    "series", "species",
    # short common words that are NOT plurals despite a trailing "s" (len > 2,
    # so not caught by the length guard)
    "yes", "his",
    # Empirically confirmed mis-folds.
    # Invariant/mass nouns and generic proper-noun forms where the naive strip
    # is a false merge — fold NOT AT ALL.
    "news",        # invariant mass noun ("news" -> "new" false-merged)
    "axes", "axis",  # axes is axe-or-axis (ambiguous), axis ends bare "s"
    "windows",     # proper-noun/product form ("windows" -> "window" false merge)
    "philips",     # proper noun ("philips" -> "philip" false merge)
    "vegas",       # proper noun ("vegas" -> "vega" false merge)
    "analytics",   # mass noun ("analytics" -> "analytic" false merge)
    "sales",       # mass/function noun ("sales" -> "sale" flagged by review)
})

# The silent-e sibilant class: a base
# ending in silent "-e" pluralizes by ADDING a bare "s" ("cache" -> "caches"),
# but the surface form collides with the "-ches"/"-xes" ADDED-"es" rule
# ("watch" -> "watches"). No dictionary-free rule can tell them apart, so the
# listed plurals fold to their EXPLICIT singular — deterministic, reviewable
# data, generic English only (domain vocabulary would arrive via the env
# override below). The required case: "cache"/"caches" MUST merge.
DEFAULT_IRREGULAR_FOLDS: dict[str, str] = {
    "caches": "cache",
    "niches": "niche",
    "headaches": "headache",
    "mustaches": "mustache",
    "avalanches": "avalanche",
}


def load_plural_exceptions(path: str | Path | None = None) -> frozenset[str]:
    """Load the additive exception set: built-in default UNION the caller's YAML.

    Resolution order: explicit ``path`` -> ``$LOOM_PLURAL_EXCEPTIONS_CONFIG`` ->
    :data:`DEFAULT_PLURAL_EXCEPTIONS` alone (no override). The YAML shape is
    ``{version: int, exceptions: [str, ...], irregular_folds: {plural: singular}}``
    — the ``exceptions`` list is consumed here; ``irregular_folds`` by
    :func:`load_plural_irregulars` (same file, same additive semantics).
    """
    resolved = path or os.environ.get(_ENV_OVERRIDE)
    if not resolved:
        return DEFAULT_PLURAL_EXCEPTIONS
    resolved = Path(resolved)
    data = yaml.safe_load(resolved.read_text()) or {}
    extra = {str(w).strip().lower() for w in (data.get("exceptions") or []) if str(w).strip()}
    return DEFAULT_PLURAL_EXCEPTIONS | frozenset(extra)


def load_plural_irregulars(path: str | Path | None = None) -> dict[str, str]:
    """Load the additive irregular-fold map: built-in default plus the caller's
    ``irregular_folds`` YAML entries (a caller entry may override a default's
    TARGET but the built-in keys are never dropped — additive, like the
    exception list)."""
    resolved = path or os.environ.get(_ENV_OVERRIDE)
    if not resolved:
        return dict(DEFAULT_IRREGULAR_FOLDS)
    resolved = Path(resolved)
    data = yaml.safe_load(resolved.read_text()) or {}
    out = dict(DEFAULT_IRREGULAR_FOLDS)
    for k, v in (data.get("irregular_folds") or {}).items():
        k, v = str(k).strip().lower(), str(v).strip().lower()
        if k and v:
            out[k] = v
    return out


@lru_cache(maxsize=None)
def _load_cached(path: str) -> frozenset[str]:
    return load_plural_exceptions(path)


@lru_cache(maxsize=None)
def _load_irregulars_cached(path: str) -> dict[str, str]:
    return load_plural_irregulars(path)


def default_plural_exceptions() -> frozenset[str]:
    """The process-wide default exception set — re-reads the env var each call
    (not memoized at module scope) so tests can ``monkeypatch.setenv`` and get a
    fresh load, mirroring ``type_policy.default_policy()``.
    """
    env = (os.environ.get(_ENV_OVERRIDE) or "").strip()
    if env:
        return _load_cached(env)
    return DEFAULT_PLURAL_EXCEPTIONS


def default_plural_irregulars() -> dict[str, str]:
    """The process-wide irregular-fold map — env-override resolution mirrors
    :func:`default_plural_exceptions` (same YAML file, ``irregular_folds`` key)."""
    env = (os.environ.get(_ENV_OVERRIDE) or "").strip()
    if env:
        return _load_irregulars_cached(env)
    return DEFAULT_IRREGULAR_FOLDS


_VOWELS = frozenset("aeiouy")


def strip_trailing_plural(
    token: str,
    exceptions: frozenset[str] | None = None,
    irregulars: dict[str, str] | None = None,
) -> str:
    """Deterministically strip a trailing English plural off ONE token.

    Assumes ``token`` is already lowercased (base surface normalization runs
    first — see :func:`kgspin_loom.stitch.naive_join.normalize_surface`).
    No stemming, no ``-ies`` -> ``y`` (see module docstring). Two rules only:

      * unambiguous sibilant ``-es`` plurals formed by ADDING ``es`` to a base
        ending in ``x``/``ch``/``sh``, or a doubled ``ss`` (``boxes``,
        ``watches``, ``dishes``, ``classes``) -> strip the trailing ``es``.
        Deliberately NOT included: a bare ``-zes`` ending — that is usually a
        base already ending in silent ``-e`` plus a plain ``s`` (``size`` ->
        ``sizes``, ``prize`` -> ``prizes``), not an ``-es`` addition, so it
        falls through to the plain trailing-``s`` rule below instead. The
        silent-e ``-ches``/``-xes`` collision ("caches", "niches") is resolved
        by the explicit irregular-fold map, checked FIRST;
      * a plain trailing ``s`` that is not a double-``s`` ending (``class``,
        ``pass`` stay untouched) -> strip the trailing ``s``.

    Guards: tokens of length <= 3,
    exception-listed tokens, and ``-sis`` enders are returned unchanged; a
    folded result under 3 chars or without any vowel (an acronym stump like
    "http") is discarded and the token returned unchanged. All rules are pure
    ``str`` ops on already-lowercased input — deterministic and locale-safe.
    """
    if not token or len(token) <= 3:
        return token
    exc = exceptions if exceptions is not None else default_plural_exceptions()
    if token in exc:
        return token
    irr = irregulars if irregulars is not None else default_plural_irregulars()
    mapped = irr.get(token)
    if mapped is not None:
        return mapped
    if token.endswith("sis"):
        return token  # Greek singulars: analysis, thesis, basis, diagnosis, …
    if token.endswith(("xes", "ches", "shes", "sses")):
        folded = token[:-2]
    elif token.endswith("s") and not token.endswith("ss"):
        folded = token[:-1]
    else:
        return token
    if len(folded) < 3 or not (_VOWELS & set(folded)):
        return token  # acronym stump / mangle — never a real singular
    return folded
