"""Domain-logic enforcement gate (mechanical, CI-runnable).

Loom is the generic join/stitch/snap engine. "Loom core names no domain" is a
review rule; this test makes it
MECHANICAL, so a domain branch or a domain-string default can never silently
creep back into ``src/`` (it crept back before — this is the check that
stops it).

What "domain" means here is precise: a **lens / world / SIC-family name** — the
vocabulary that selects a *domain instance*. Loom must name none of it; the
instances (which lenses stitch, which SIC classes a world admits) arrive as DATA
from outside (the join-spec / world definition / ``stitch_pair``), never as a
literal in loom code.

The gate runs THREE checks over every executable line of ``src/kgspin_loom``
(docstrings are stripped via the AST first, so an explanatory docstring that
*names* a domain as a counter-example — e.g. ``no "financial"`` — does not trip
it; only executable code does):

1. **No domain value anywhere in executable code.** No lens/world/SIC-family name
   appears as a string-constant VALUE (covers branches, defaults, dict keys, set
   members, assignments — everything).
2. **No domain-equality branch.** No ``X == "<lens>"`` / ``in {"<lens>", ...}``
   comparison (a stronger, structural restatement of #1 over a broader vocab that
   also catches one-off world names like ``"ai"``).
3. **No domain data ships in src/.** No SIC-family range table is defined in code,
   and the relocated ``world_definitions.json`` registry is gone from ``src/``.

Scope note (deliberate): the gate targets DOMAIN/LENS/WORLD/SIC vocabulary. The
legacy two-hop stitcher's GENERIC entity-type vocabulary (``COMPANY`` / ``offers``
/ ``CONDITION`` …) lives on in the sanctioned no-op parity baseline
(``stitch/naive_join.py`` + ``join_strategies/no_op_parity.py``) — it is a structural label set, not a domain
selection, and is left for the join-spec engine to fully spec-drive. The complementary
``test_domain_agnostic_audit.py`` already bans even that vocabulary inside the
engine core.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "kgspin_loom"

# Lens / world / SIC-family names — the "domain instance" vocabulary loom must not
# name. Exact, case-insensitive, whole-token match (never a substring, so generic
# identifiers like ``sic_class`` or ``clinical_master`` are not falsely flagged).
DOMAIN_VOCAB = frozenset({
    # lenses / worlds
    "financial", "clinical", "news", "healthcare",
    # SIC-family class names
    "pharma", "devices", "services",
})

# A broader set for the structural equality-branch check — adds one-off world /
# source names that would be a domain branch even though they are rare as values.
BRANCH_VOCAB = DOMAIN_VOCAB | frozenset({"ai", "data-centers-ai", "oncology", "fintech"})

# Sanctioned coincidences: generic-ENGLISH vocabulary that happens to collide
# with a lens name. ``stitch/plural.py`` ships a conservative English plural-
# exception list (domain-blind MECHANISM config); the invariant
# mass noun "news" is on it as a WORD ("news" must never fold to "new"), not a
# lens selection. Keyed (file, exact
# constant value) so any new coincidence is a deliberate, reviewed addition —
# never a blanket file exemption.
COINCIDENTAL_ENGLISH: frozenset[tuple[str, str]] = frozenset({
    ("stitch/plural.py", "news"),
})

# Loom's SHIPPED engine code only. The in-tree test package (``src/kgspin_loom/
# tests/``) legitimately carries domain FIXTURE data (a test may set
# ``{"domain": "financial"}`` as sample input) — fixtures are not engine code, so
# they are out of the gate's scope (the same way the top-level ``tests/`` tree is).
def _is_engine_code(p: Path) -> bool:
    return "tests" not in p.relative_to(SRC).parts


ALL_PY = [p for p in sorted(SRC.rglob("*.py")) if _is_engine_code(p)]


def _docstring_constant_ids(tree: ast.Module) -> set[int]:
    """Object ids of the Constant nodes that are docstrings (ignored by the scan)."""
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


def _tokens(value: str) -> set[str]:
    """Whole-token decomposition of a string constant for exact vocab matching."""
    cleaned = value
    for sep in ("|", ".", ":", "/", ",", " ", "\t", "\n"):
        cleaned = cleaned.replace(sep, " ")
    toks = {t.strip().lower() for t in cleaned.split() if t.strip()}
    toks.add(value.strip().lower())  # whole-value (covers single-token literals)
    return toks


@pytest.mark.parametrize("path", ALL_PY, ids=lambda p: str(p.relative_to(SRC)))
def test_no_domain_value_in_executable_code(path: Path) -> None:
    """Check 1: no lens/world/SIC-family name as a string VALUE in executable code."""
    tree = ast.parse(path.read_text(), filename=str(path))
    skip = _docstring_constant_ids(tree)
    leaks: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            if (str(path.relative_to(SRC)), node.value) in COINCIDENTAL_ENGLISH:
                continue
            hit = _tokens(node.value) & DOMAIN_VOCAB
            if hit:
                leaks.append(
                    f"{path.relative_to(SRC)}:{node.lineno}: domain value {sorted(hit)} "
                    f"in {node.value!r}"
                )
    assert not leaks, (
        "domain/lens/SIC vocabulary in loom executable code ("
        "supply it as data from outside, never a literal in loom):\n" + "\n".join(leaks)
    )


@pytest.mark.parametrize("path", ALL_PY, ids=lambda p: str(p.relative_to(SRC)))
def test_no_domain_equality_branch(path: Path) -> None:
    """Check 2: no ``X == "<domain>"`` / ``in {"<domain>", ...}`` branch."""
    tree = ast.parse(path.read_text(), filename=str(path))
    offenders: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        consts = [c for c in node.comparators if isinstance(c, ast.Constant)]
        if isinstance(node.left, ast.Constant):
            consts.append(node.left)
        # also catch membership against an inline container literal of domain names
        for comp in node.comparators:
            if isinstance(comp, (ast.Set, ast.List, ast.Tuple)):
                consts.extend(e for e in comp.elts if isinstance(e, ast.Constant))
        for c in consts:
            if isinstance(c.value, str) and c.value.strip().lower() in BRANCH_VOCAB:
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno}: branch on {c.value!r}")
    assert not offenders, (
        "domain-literal branch in loom (branch on data, not a "
        "domain name):\n" + "\n".join(offenders)
    )


def test_no_domain_string_param_defaults() -> None:
    """Check 2b: no function parameter DEFAULT is (or contains) a domain name."""
    offenders: list[str] = []

    def _const_strings(node: ast.AST) -> list[str]:
        out: list[str] = []
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
        elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            for e in node.elts:
                out.extend(_const_strings(e))
        elif isinstance(node, ast.Dict):
            for k in node.keys:
                if k is not None:
                    out.extend(_const_strings(k))
            for v in node.values:
                out.extend(_const_strings(v))
        return out

    for path in ALL_PY:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            for d in defaults:
                for s in _const_strings(d):
                    if s.strip().lower() in DOMAIN_VOCAB:
                        offenders.append(
                            f"{path.relative_to(SRC)}:{node.lineno}: param default names "
                            f"domain {s!r} in {node.name}()"
                        )
    assert not offenders, (
        "domain-string parameter default in loom (require it as an "
        "injected param, no domain default):\n" + "\n".join(offenders)
    )


def test_no_domain_data_ships_in_src() -> None:
    """Check 3: no domain DATA file or SIC-family range table ships under src/."""
    problems: list[str] = []

    # 3a: the relocated world-definition registry must not be back in shipped src/.
    for j in SRC.rglob("*.json"):
        if "tests" not in j.relative_to(SRC).parts:
            problems.append(f"unexpected data file under src/: {j.relative_to(SRC)}")
    for name in ("world_definitions.py", "world_definitions.json"):
        for hit in SRC.rglob(name):
            if "tests" not in hit.relative_to(SRC).parts:
                problems.append(f"relocated domain artifact back in src/: {hit.relative_to(SRC)}")

    # 3b: no SIC-family range table defined in code — a dict literal mapping a
    # SIC-family name to a 2-element (lo, hi) of 4-digit strings.
    sic_families = {"pharma", "devices", "services"}
    for path in ALL_PY:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            for k, v in zip(node.keys, node.values):
                if (
                    isinstance(k, ast.Constant)
                    and isinstance(k.value, str)
                    and k.value.lower() in sic_families
                    and isinstance(v, (ast.Tuple, ast.List))
                ):
                    problems.append(
                        f"{path.relative_to(SRC)}:{node.lineno}: hard-coded SIC-family "
                        f"range table (key {k.value!r}) — relocate to the world definition"
                    )
    assert not problems, (
        "domain data shipped in loom src/ (loom ships none):\n"
        + "\n".join(problems)
    )
