"""Domain-agnostic audit — REPO-WIDE.

Automated source scan asserting loom's **production code** carries zero
hard-coded industry vocabulary in executable code.

History / why it widened. The original audit named seven engine-core files by
hand, which is how several leaks slipped past it: ``membership_gate.py``
*was* in the list but ``sic`` was not in ``BANNED_VOCAB``, and
``stitch/naive_join.py`` / ``build/world_graph.py`` /
``join_strategies/no_op_parity.py`` were explicitly exempted as "the verbatim
legacy lens". Both escape hatches are closed:

  * **File discovery is automatic** (:func:`audited_files`) — every tracked
    ``.py`` file under the repo, minus the documented non-production roots in
    :data:`EXCLUDED_ROOTS`. A new module is audited the moment it is added; no
    one has to remember to list it.
  * **The vocabulary is wider** — ``sic``, ``issuer``, ``filer``, ``ticker``,
    ``cik`` and ``nct`` joined :data:`BANNED_VOCAB`.

What is scanned. The AST strips docstrings (a docstring may legitimately *name*
a domain word as a counter-example, e.g. 'no "financial"'), then checks every
remaining string constant against the banned vocabulary, token-wise. So a real
leak — ``if domain == "ai":`` or ``bridge_type = "COMMERCIAL_OFFERING"`` in
executable code — fails, while documentation does not.

Exemptions are DETERMINISTIC, never a per-line silence list — and there is
exactly ONE:

  :data:`LEXICAL_EXEMPTIONS` — an explicit ``(file, token) -> reason`` table for
  words that are banned as DOMAIN vocabulary but appear here in a purely
  linguistic role. It is asserted non-stale by
  :func:`test_no_stale_lexical_exemptions`, so a fixed leak cannot leave its
  exemption behind.

**The deprecation-shim exemption is gone.** It used to allow a retired token
where it appeared *as the thing being retired* — a key in a ``*_ALIASES`` rename
table, or the ``old`` argument of a deprecation-warning helper. Those alias
tables were the ONLY reason ``sic`` / ``issuer`` / ``filer`` / ``ticker`` /
``cik`` / ``nct`` still appeared in loom source at all; they were deleted, so the exemption went with them. :func:`test_no_shim_exemption_survives`
holds that line: reinstating an alias table now fails the audit outright, which
is what stops the dual naming from quietly growing back.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "kgspin_loom"

# Non-production roots, each with the reason it is out of scope. Test fixtures,
# demo scripts and docs are the CALLER side of the injection contract — domain
# values are exactly what belongs there (that is the whole point of
# docs/domain-injection-config.md). Production code is what must stay clean.
EXCLUDED_ROOTS = {
    "tests": "test fixtures/injected caller config legitimately name domain instances",
    "scripts": "demo + deployment scripts ARE the caller injecting domain values",
    "docs": "documentation and the dataflow-graph tooling's demo fixtures",
    "build": "build artifacts",
    ".venv": "vendored dependencies",
}

# Banned industry vocabulary. Exact, case-insensitive match against string
# constants, token-wise — never a substring (so "entity_type", "classify" or
# "string::contains" are fine).
BANNED_VOCAB = frozenset({
    # lens / domain names
    "financial", "clinical", "news", "healthcare",
    # industry-class family names
    "pharma", "devices", "services",
    # domain entity-type labels
    "company", "commercial_offering", "condition", "drug", "unicorn",
    # legacy domain predicates
    "offers", "treats", "develops",
    # source/domain identifiers
    "edgar", "ctgov", "arxiv", "ai",
    # the six later-added leakage tokens
    "sic", "issuer", "filer", "ticker", "cik", "nct",
})

# Deterministic linguistic exemptions: (repo-relative path, token) -> reason.
LEXICAL_EXEMPTIONS = {
    ("src/kgspin_loom/stitch/plural.py", "news"): (
        "invariant MASS NOUN in the plural-fold do-not-strip list ('news' -> "
        "'new' is a false merge). A linguistic rule, not the news LENS."
    ),
}

# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------

def _gitignored_python_files() -> set[Path]:
    """``.py`` files git is told to ignore — the ``.gitignore`` half of the filter.

    Deliberately NOT "git-tracked files": a brand-new, not-yet-committed module
    is production code and must be audited from the moment it lands in the
    working tree, not from the moment someone commits it.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "ls-files", "--others", "--ignored",
             "--exclude-standard", "*.py"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - git absent
        return set()
    return {REPO / line for line in out.splitlines() if line.strip()}


def audited_files() -> list[Path]:
    """Production ``.py`` files: repo-wide discovery minus the documented exclusions.

    Discovery is a walk of the working tree, filtered by (a) :data:`EXCLUDED_ROOTS`,
    (b) dot-directories and ``__pycache__``, and (c) anything ``.gitignore``
    excludes. Nothing is listed by hand.
    """
    ignored = _gitignored_python_files()
    out = []
    for path in REPO.rglob("*.py"):
        rel = path.relative_to(REPO)
        if rel.parts and rel.parts[0] in EXCLUDED_ROOTS:
            continue
        if any(part.startswith(".") for part in rel.parts):
            continue
        if "__pycache__" in rel.parts or path in ignored:
            continue
        out.append(path)
    return sorted(out)


AUDITED_FILES = audited_files()


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO))


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------

def _docstring_constant_ids(tree: ast.Module) -> set[int]:
    """Object ids of the Constant nodes that are docstrings (to be ignored)."""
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


def _code_string_constants(path: Path) -> list[tuple[int, str]]:
    """Every string Constant in executable code (docstrings excluded)."""
    tree = ast.parse(path.read_text(), filename=str(path))
    skip = _docstring_constant_ids(tree)
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            out.append((getattr(node, "lineno", -1), node.value))
    return out


def _hits(path: Path) -> list[str]:
    """Banned-vocabulary hits in one file, after every deterministic exemption."""
    rel = _rel(path)
    leaks: list[str] = []
    for lineno, value in _code_string_constants(path):
        # split on word boundaries so a multi-word SQL/string is checked token-wise
        tokens = {t.strip().lower() for t in value.replace("|", " ").replace(".", " ").split()}
        # also test the whole value (covers single-token literals like "ai")
        tokens.add(value.strip().lower())
        hit = {t for t in tokens & BANNED_VOCAB if (rel, t) not in LEXICAL_EXEMPTIONS}
        if hit:
            leaks.append(f"{rel}:{lineno}: banned vocab {sorted(hit)} in {value!r}")
    return leaks


# ---------------------------------------------------------------------------
# the audit
# ---------------------------------------------------------------------------

def test_discovery_is_repo_wide():
    """The audit scans the whole production tree, not a hand-maintained list."""
    assert AUDITED_FILES, "repo-wide discovery found no files"
    audited = {_rel(p) for p in AUDITED_FILES}
    # every production module under src/ is covered
    src_files = {_rel(p) for p in SRC.rglob("*.py") if "__pycache__" not in p.parts}
    missing = sorted(src_files - audited)
    assert not missing, f"production files escaped discovery: {missing}"
    # ... and the excluded roots really are excluded
    assert not [p for p in audited if p.split("/")[0] in EXCLUDED_ROOTS]
    # the seven originally hand-listed engine-core files are still in scope
    for legacy in (
        "src/kgspin_loom/engine/compiler/join_spec_compiler.py",
        "src/kgspin_loom/engine/adapters/surrealdb_adapter.py",
        "src/kgspin_loom/gates/membership_gate.py",
        "src/kgspin_loom/serialization/serialize_world.py",
        "src/kgspin_loom/provenance/stitch_provenance.py",
        "src/kgspin_loom/engine/components.py",
        "src/kgspin_loom/engine/anti_bridge.py",
    ):
        assert legacy in audited, f"engine-core file dropped out of the audit: {legacy}"
    # ... and so are the three the old audit deliberately exempted (findings L5-L7)
    for previously_exempt in (
        "src/kgspin_loom/stitch/naive_join.py",
        "src/kgspin_loom/build/world_graph.py",
        "src/kgspin_loom/join_strategies/no_op_parity.py",
    ):
        assert previously_exempt in audited


def test_banned_vocab_carries_the_six_new_tokens():
    assert {"sic", "issuer", "filer", "ticker", "cik", "nct"} <= BANNED_VOCAB


def test_no_banned_vocab():
    """AC-3: the whole repo's production code, zero banned-vocabulary hits.

    The hit count is printed so an operator can capture the empirical signal —
    run with ``-s`` to surface it (``BANNED_VOCAB_HITS=0``). It is deliberately
    a normal ``print`` rather than ``capsys.disabled()``: the latter interleaves
    with pytest's own progress line and splits the ``::test_no_banned_vocab
    PASSED`` verdict across two lines.
    """
    leaks: list[str] = []
    for path in AUDITED_FILES:
        leaks.extend(_hits(path))
    print(f"BANNED_VOCAB_HITS={len(leaks)}")
    print(f"AUDITED_FILES={len(AUDITED_FILES)} BANNED_VOCAB_SIZE={len(BANNED_VOCAB)}")
    assert not leaks, "domain vocabulary leaked into production code:\n" + "\n".join(leaks)


@pytest.mark.parametrize("path", AUDITED_FILES, ids=_rel)
def test_no_domain_vocab_in_code_string_constants(path):
    """Per-file view of :func:`test_no_banned_vocab` — names the offender."""
    leaks = _hits(path)
    assert not leaks, "domain vocabulary leaked:\n" + "\n".join(leaks)


def test_no_equality_branch_on_domain_literal():
    """No ``something == "<domain-literal>"`` comparison in production code."""
    offenders: list[str] = []
    for path in AUDITED_FILES:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                consts = [c for c in node.comparators if isinstance(c, ast.Constant)]
                if isinstance(node.left, ast.Constant):
                    consts.append(node.left)
                for c in consts:
                    if isinstance(c.value, str) and c.value.strip().lower() in BANNED_VOCAB:
                        offenders.append(f"{_rel(path)}:{node.lineno}: == {c.value!r}")
    assert not offenders, "domain-literal equality branch:\n" + "\n".join(offenders)


# ---------------------------------------------------------------------------
# the exemptions must not rot
# ---------------------------------------------------------------------------

def test_no_stale_lexical_exemptions():
    """Every lexical exemption is still load-bearing — a fixed leak drops its entry."""
    stale: list[str] = []
    for (rel, token), reason in LEXICAL_EXEMPTIONS.items():
        path = REPO / rel
        assert path.exists(), f"exemption names a missing file: {rel}"
        assert reason.strip(), f"exemption for {rel}/{token} carries no reason"
        found = False
        for _, value in _code_string_constants(path):
            tokens = {t.strip().lower() for t in value.replace("|", " ").replace(".", " ").split()}
            tokens.add(value.strip().lower())
            if token in tokens:
                found = True
                break
        if not found:
            stale.append(f"{rel}: {token!r} no longer appears — drop the exemption")
    assert not stale, "\n".join(stale)


def test_no_shim_exemption_survives():
    """The shim escape hatch is closed.

    The audit used to exempt retired tokens appearing inside a ``*_ALIASES``
    rename table or a deprecation-warning call. With the alias tables deleted,
    those six tokens have ZERO legitimate occurrences in loom, so the exemption
    is gone and reintroducing an alias table is a straight audit failure.
    """
    assert "_deprecation_shim_constants" not in globals()
    # a would-be alias table is no longer invisible to the scanner
    src = "ALIASES = {'issuer': 'partition'}\n"
    path = REPO / "tests" / "__audit_probe__.py"
    path.write_text(src)
    try:
        assert _hits(path), "an alias table must now trip the audit"
    finally:
        path.unlink()


def test_the_six_tokens_have_zero_occurrences_in_src():
    """The prize (exit criterion 4): no production file names a retired token."""
    retired = {"sic", "issuer", "filer", "ticker", "cik", "nct"}
    leaks: list[str] = []
    for path in AUDITED_FILES:
        for lineno, value in _code_string_constants(path):
            tokens = {t.strip().lower() for t in value.replace("|", " ").replace(".", " ").split()}
            tokens.add(value.strip().lower())
            if tokens & retired:
                leaks.append(f"{_rel(path)}:{lineno}: {value!r}")
    assert not leaks, "retired domain tokens still in production code:\n" + "\n".join(leaks)
