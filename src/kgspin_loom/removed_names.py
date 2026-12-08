"""Loud, actionable errors for removed pre-rename names.

An earlier release renamed loom's domain-flavored wire and
configuration vocabulary to structural generics, and shipped a deprecated alias
for every rename so in-flight consumers were not broken mid-migration.
A later release deleted those aliases outright.

This module is what replaces them, and it is deliberately **not** a
compatibility layer: it holds no alias table, forwards no value, and makes
nothing keep working. It exists only so a caller still on a retired spelling
gets an error that names the canonical field, instead of a bare
``AttributeError('company')`` or a silently-empty payload.

It also carries **no retired spelling of its own**. Every message is assembled
from the caller's own runtime value plus the owner's canonical field names read
off the dataclass — so the dead vocabulary lives in the caller's data and never
in loom's source. That is precisely what lets
``tests/test_domain_agnostic_audit.py`` drop its deprecation-shim exemption:
with the alias tables gone, no production file needs to name a retired token at
all.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    # The narrowest correct input type for :func:`dataclasses.fields`. It lives
    # in ``_typeshed`` (type-checker-only), so it is imported under
    # TYPE_CHECKING and costs nothing at runtime.
    from _typeshed import DataclassInstance

__all__ = ["REMOVED_BY", "no_such_field", "unexpected_kwargs"]

#: The one-line "why" every removal error ends with.
REMOVED_BY: str = "the pre-rename spellings were removed"


def no_such_field(obj: "DataclassInstance", name: str) -> AttributeError:
    """The :class:`AttributeError` to raise from a dataclass ``__getattr__``.

    The message names the owner's canonical fields, read straight off the
    dataclass, so it cannot drift from the code.

    Dunder lookups get the plain message and no rename lecture: ``copy``,
    ``pickle`` and ``hasattr`` probe names like ``__deepcopy__`` with
    ``getattr(obj, name, default)`` and must see an ordinary miss.
    """
    cls = type(obj).__name__
    if name.startswith("__") and name.endswith("__"):
        return AttributeError(f"{cls!r} object has no attribute {name!r}")
    fields = ", ".join(f.name for f in dataclasses.fields(obj))
    return AttributeError(
        f"{cls!r} object has no attribute {name!r}; its fields are: "
        f"{fields} — {REMOVED_BY}"
    )


def unexpected_kwargs(
    owner: str,
    names: Iterable[str],
    canonical: Iterable[str],
) -> TypeError:
    """The :class:`TypeError` for keyword arguments a callable no longer takes.

    ``owner`` is the callable's name, ``names`` the keywords the caller passed
    (their runtime spellings — never a literal here), and ``canonical`` the
    parameters that replaced them.
    """
    got = ", ".join(repr(n) for n in sorted(names))
    want = ", ".join(repr(n) for n in canonical)
    return TypeError(
        f"{owner}() got unexpected keyword argument(s) {got}; the canonical "
        f"parameter(s) are {want} — {REMOVED_BY}"
    )
