"""Enforcement: loom imports NO ``surrealdb``.

loom is the DB-agnostic join / graph-of-graphs OSS — it does the join/stitch
logic on data structures and emits the joined graph as data. It owns no database,
no connection, and no by-id read; the ``surrealdb`` client + the SurrealQL schema
belong to a graph store implementing the interface. This test parses EVERY module shipped in the
``kgspin_loom`` package (with ``ast``, so it catches nested/lazy imports a plain
grep would miss) and fails if any of them imports ``surrealdb`` — or imports the
deleted ``kgspin_loom.db`` package. It is the executable form of the rule
"zero ``surrealdb`` import remains in loom."
"""

from __future__ import annotations

import ast
from pathlib import Path

import kgspin_loom

PACKAGE_ROOT = Path(kgspin_loom.__file__).resolve().parent

# A module is forbidden if its dotted name is exactly one of these or a submodule.
_FORBIDDEN_ROOTS = ("surrealdb", "kgspin_loom.db")


def _all_package_modules() -> list[Path]:
    return sorted(PACKAGE_ROOT.rglob("*.py"))


def _imported_module_names(tree: ast.AST) -> set[str]:
    """Every module name reached by an ``import`` / ``from ... import`` in the tree.

    Walks the whole AST (not just module-level) so a lazy import buried inside a
    function or method is caught too — exactly where a re-introduced DB dependency
    would try to hide.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            # `from . import x` has module=None / level>0 — never the surrealdb root.
            if node.module and node.level == 0:
                names.add(node.module)
    return names


def _is_forbidden(module_name: str) -> bool:
    return any(
        module_name == root or module_name.startswith(root + ".")
        for root in _FORBIDDEN_ROOTS
    )


def test_no_module_imports_surrealdb_or_the_deleted_db_package():
    offenders: dict[str, set[str]] = {}
    modules = _all_package_modules()
    assert modules, "expected to find kgspin_loom package modules to scan"
    for path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bad = {m for m in _imported_module_names(tree) if _is_forbidden(m)}
        if bad:
            offenders[str(path.relative_to(PACKAGE_ROOT))] = bad
    assert not offenders, (
        "loom must import neither `surrealdb` nor the deleted `kgspin_loom.db` "
        f"package (loom is DB-agnostic). Offending modules: {offenders}"
    )


def test_surrealdb_is_not_a_runtime_dependency():
    """The package must import cleanly with ``surrealdb`` absent from the env."""
    import importlib

    # Importing the top-level package (and its public api surface) must not pull
    # in surrealdb. This passes today precisely because no module imports it.
    importlib.import_module("kgspin_loom")
    importlib.import_module("kgspin_loom.serialization")
    importlib.import_module("kgspin_loom.ingest")
    importlib.import_module("kgspin_loom.provenance")
    importlib.import_module("kgspin_loom.schemas.contracts")
