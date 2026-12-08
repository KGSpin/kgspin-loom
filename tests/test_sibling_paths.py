"""The out-of-repo path resolver itself.

Four test sites used to hard-code one developer's absolute checkout path, so on
any other machine they skipped and the skip was indistinguishable from "nothing
to run". :mod:`sibling_paths` replaced that with
env-var → sibling → skip.

These tests pin the resolver's behaviour directly, because the ABSENT branch is
the one that cannot be observed by running the suite on a machine where the
siblings happen to be checked out — which is exactly how the original defect
stayed invisible.
"""

from __future__ import annotations

import ast
import re

import pytest

import sibling_paths

#: An absolute path into somebody's home directory, e.g. ``/Users/x/repos/y``.
#: Deliberately requires a user segment AND something under it, so the bare
#: prefix this very module matches on is not itself a hit.
_HOME_PATH_RE = re.compile(r"^/(?:Users|home)/[^/]+/.+")


def _home_path_literals(path):
    """``(lineno, value)`` for every string CONSTANT that is an absolute home path.

    AST-based and docstring-skipping: prose may legitimately describe the
    anti-pattern (this file and ``sibling_paths`` both do); only a live literal
    is a machine dependency.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and getattr(node, "body", None)
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    }
    return [
        (getattr(n, "lineno", -1), n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and id(n) not in docstrings
        and _HOME_PATH_RE.match(n.value)
    ]


def test_env_var_wins_when_it_points_at_something_present(tmp_path, monkeypatch):
    monkeypatch.setenv(sibling_paths.CORE_SRC_ENV, str(tmp_path))
    assert sibling_paths.core_src() == tmp_path


def test_env_var_pointing_at_an_absent_path_resolves_to_none(monkeypatch):
    """An operator's stale override must NOT silently fall back to the sibling.

    Falling back would run the test against a checkout the operator did not
    name — the same class of hidden machine dependency this replaced.
    """
    monkeypatch.setenv(sibling_paths.CORE_SRC_ENV, "/nonexistent/kgspin-core/src")
    assert sibling_paths.core_src() is None


def test_unset_env_var_falls_back_to_the_sibling_checkout(monkeypatch):
    monkeypatch.delenv(sibling_paths.CORE_SRC_ENV, raising=False)
    resolved = sibling_paths.core_src()
    expected = sibling_paths.SIBLINGS / "kgspin-core" / "src"
    assert resolved == (expected if expected.exists() else None)


def test_the_sibling_fallback_is_relative_to_this_repo():
    """Machine-independent: the fallback is <repo>/../name, never an absolute literal."""
    assert sibling_paths.SIBLINGS == sibling_paths.REPO.parent
    resolver = sibling_paths.REPO / "tests" / "sibling_paths.py"
    assert not _home_path_literals(resolver)


def test_demo_corpus_is_env_var_only(monkeypatch):
    """No sibling fallback: a consumer's corpus must be named explicitly.

    Loom's own parity corpus is in-repo, so the default path needs no sibling.
    """
    monkeypatch.delenv(sibling_paths.DEMO_CORPUS_ENV, raising=False)
    assert sibling_paths.demo_corpus() is None
    assert not sibling_paths.has_demo_corpus()


def test_demo_corpus_honours_a_present_override(tmp_path, monkeypatch):
    monkeypatch.setenv(sibling_paths.DEMO_CORPUS_ENV, str(tmp_path))
    assert sibling_paths.demo_corpus() == tmp_path
    assert not sibling_paths.has_demo_corpus()      # no manifest.json yet
    (tmp_path / "manifest.json").write_text("{}")
    assert sibling_paths.has_demo_corpus()


@pytest.mark.skipif(
    not sibling_paths.PARITY_CORPUS.is_dir(),
    reason="the optional parity corpus is not part of this tree",
)
def test_the_in_repo_parity_corpus_is_always_present():
    """When the parity corpus ships, it must not depend on any checkout but this one."""
    assert (sibling_paths.PARITY_CORPUS / "manifest.json").exists()


def test_skip_reason_names_the_env_var_that_would_run_the_test():
    reason = sibling_paths.skip_reason(sibling_paths.CORE_SRC_ENV, "kgspin-core")
    assert sibling_paths.CORE_SRC_ENV in reason


def test_no_repo_file_hard_codes_an_absolute_home_path():
    """AC: the four repointed sites — and any file added later — carry none.

    Repo-wide over ``tests/`` AND ``src/``, so this cannot rot back in through a
    module added later. It is the mechanical form of the finding:
    a checkout path baked into source is a single-machine dependency whose only
    symptom is a skip that looks like a pass.
    """
    offenders: list[str] = []
    roots = (sibling_paths.REPO / "tests", sibling_paths.REPO / "src")
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(sibling_paths.REPO)
            for lineno, value in _home_path_literals(path):
                offenders.append(f"{rel}:{lineno}: {value!r}")
    assert not offenders, "hard-coded home paths:\n" + "\n".join(offenders)
