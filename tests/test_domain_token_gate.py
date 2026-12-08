"""Domain-token grep gate (mechanical).

The rule: **zero domain tokens in src/** — grep gate
``COMPANY|COMMERCIAL_OFFERING|edgar|cik|ticker|nct|treats|offers`` **as
identifiers/values**, shipped as a test. This implements that gate precisely:

  * scope: every ``.py`` under ``src/kgspin_loom`` (the in-src test package was
    relocated to ``tests/``, so there is NO exemption);
  * what is scanned: IDENTIFIERS (names, attributes, parameters, function/class
    definitions, keyword arguments, import names) and string-constant VALUES;
  * what is NOT scanned: docstrings and comments — an explanatory docstring may
    name a domain word as a counter-example (matches the scope of
    ``test_no_domain_logic_gate.py`` / ``test_domain_agnostic_audit.py``);
  * matching: whole-token. The entity-type tokens (``COMPANY`` /
    ``COMMERCIAL_OFFERING``) match case-SENSITIVELY (the lowercase English word
    "company" in an identifier like a dataclass field is not the domain TYPE
    constant); the id/predicate tokens (``edgar|cik|nct|ticker|treats|offers``)
    match case-insensitively, with an optional plural ``s`` (``tickers``), and
    are boundary-guarded so ``nct_id`` trips but ``distinct`` does not.

Complements (does not replace) the two existing gates: this one bans the
REGISTRY/PREDICATE vocabulary removed from src; ``test_no_domain_logic_gate``
bans lens/world/SIC names repo-wide; ``test_domain_agnostic_audit`` bans the
wider vocabulary inside the engine core.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "kgspin_loom"

# Entity-TYPE tokens — case-sensitive whole tokens (the uppercase constants).
_TYPE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(COMPANY|COMMERCIAL_OFFERING)(?![A-Za-z0-9])")
# Registry-id / predicate tokens — case-insensitive whole tokens, optional
# plural "s"; boundaries exclude embedded hits ("distinct" does not contain a
# token "nct"; "nct_id" does).
_WORD_TOKEN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(edgar|cik|nct|ticker|treats|offers)s?(?![A-Za-z0-9])"
)

ALL_PY = sorted(SRC.rglob("*.py"))


def _docstring_constant_ids(tree: ast.Module) -> set[int]:
    """Object ids of the Constant nodes that are docstrings (ignored)."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                ids.add(id(body[0].value))
    return ids


def _hit(text: str) -> str | None:
    for rx in (_TYPE_TOKEN_RE, _WORD_TOKEN_RE):
        m = rx.search(text)
        if m:
            return m.group(0)
    return None


def _scan(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    skip = _docstring_constant_ids(tree)
    leaks: list[str] = []

    def check(lineno: int, kind: str, text: str) -> None:
        tok = _hit(text)
        if tok:
            leaks.append(
                f"{path.relative_to(SRC)}:{lineno}: domain token {tok!r} in {kind} {text[:60]!r}"
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            check(node.lineno, "value", node.value)
        elif isinstance(node, ast.Name):
            check(node.lineno, "name", node.id)
        elif isinstance(node, ast.Attribute):
            check(node.lineno, "attribute", node.attr)
        elif isinstance(node, ast.arg):
            check(node.lineno, "parameter", node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            check(node.lineno, "definition", node.name)
        elif isinstance(node, ast.keyword) and node.arg:
            check(node.value.lineno, "keyword", node.arg)
        elif isinstance(node, ast.alias):
            check(getattr(node, "lineno", 0), "import", node.name)
    return leaks


def test_gate_scope_is_all_of_src() -> None:
    """No carve-out survives: the in-src test package is gone (registry
    fixture data must not ship inside src/), so the gate covers
    every module loom ships."""
    assert ALL_PY, f"no python files under {SRC}?"
    assert not (SRC / "tests").exists(), (
        "src/kgspin_loom/tests reappeared — test/fixture code must live in "
        "tests/, not inside the shipped package"
    )


@pytest.mark.parametrize("path", ALL_PY, ids=lambda p: str(p.relative_to(SRC)))
def test_zero_domain_tokens_in_src(path: Path) -> None:
    leaks = _scan(path)
    assert not leaks, (
        "domain-token grep gate: domain tokens in loom src/ identifiers/values "
        "(the values are caller-injected config):\n" + "\n".join(leaks)
    )
