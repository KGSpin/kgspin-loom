"""``kgspin-loom-entry-points`` — generate and check ``docs/ENTRY-POINTS.md``.

The document is built from two sources only:

1. the commands declared in ``pyproject.toml [project.scripts]`` — each target
   module's :class:`~kgspin_loom.cli._common.Command` (the same object its
   ``--help`` is built from);
2. the SDK, :mod:`kgspin_loom.sdk` — each exported name's own docstring, or its
   :data:`~kgspin_loom.sdk.CONSTANT_DOCS` entry for a constant.

``check`` fails (exit 1) when a command, subcommand or SDK name has no help /
docstring, or when the file on disk differs from a fresh build.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

from kgspin_loom.cli._common import REPO_ROOT, Command, Step, Sub, build_parser

DOC_PATH = REPO_ROOT / "docs" / "ENTRY-POINTS.md"
PYPROJECT = REPO_ROOT / "pyproject.toml"
SDK_MODULE = "kgspin_loom.sdk"
SDK_SOURCE = Path(__file__).resolve().parents[1] / "sdk.py"


# ── sources ───────────────────────────────────────────────────────────────────

def declared_scripts(pyproject: Path = PYPROJECT) -> dict[str, str]:
    """``[project.scripts]`` as ``{command: "module:function"}``."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return dict(data.get("project", {}).get("scripts", {}))


def load_command(target: str) -> tuple[Command | None, str | None]:
    """Resolve ``module:function`` to its module's ``COMMAND``; ``(None, error)`` on failure."""
    mod_name, _, func = target.partition(":")
    try:
        mod = importlib.import_module(mod_name)
    except Exception as exc:  # noqa: BLE001 — reported as a check problem
        return None, f"cannot import {mod_name}: {exc}"
    if not callable(getattr(mod, func, None)):
        return None, f"{target}: no callable {func!r}"
    cmd = getattr(mod, "COMMAND", None)
    if not isinstance(cmd, Command):
        return None, f"{mod_name} has no COMMAND (the required help source)"
    return cmd, None


def sdk_origins(source: Path = SDK_SOURCE) -> dict[str, str]:
    """Map each SDK name to the module it is re-exported from (read from ``sdk.py``'s imports)."""
    origins: dict[str, str] = {}
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("kgspin_loom"):
            for alias in node.names:
                name = alias.asname or alias.name
                origins[name] = f"{node.module}.{alias.name}"
    return origins


def _own_doc(obj: object) -> str:
    """The object's OWN docstring (not inherited, not a dataclass's auto signature)."""
    doc = obj.__dict__.get("__doc__") if inspect.isclass(obj) else getattr(obj, "__doc__", None)
    doc = inspect.cleandoc(doc) if isinstance(doc, str) else ""
    name = getattr(obj, "__name__", "")
    if inspect.isclass(obj) and name and re.match(rf"^{re.escape(name)}\(", doc):
        return ""  # dataclass auto-generated "Name(field: type, ...)"
    return doc


def sdk_kind(obj: object) -> str:
    """``module`` / ``class`` / ``function`` / ``constant`` for an exported value."""
    if inspect.ismodule(obj):
        return "module"
    if inspect.isclass(obj):
        return "class"
    if inspect.isroutine(obj) or (callable(obj) and hasattr(obj, "__wrapped__")):
        return "function"
    return "constant"


def sdk_entries() -> list[dict]:
    """One row per SDK name, in export order: name, group, kind, origin, doc (may be empty)."""
    sdk = importlib.import_module(SDK_MODULE)
    origins = sdk_origins()
    rows = []
    for group, names in (("imported", sdk.IMPORTED), ("offered", sdk.OFFERED)):
        for name in names:
            obj = getattr(sdk, name, None)
            kind = sdk_kind(obj)
            doc = sdk.CONSTANT_DOCS.get(name, "") if kind == "constant" else _own_doc(obj)
            rows.append({"name": name, "group": group, "kind": kind,
                         "origin": origins.get(name, ""), "doc": doc, "present": hasattr(sdk, name)})
    return rows


# ── check ─────────────────────────────────────────────────────────────────────

def command_problems(prog: str, cmd: Command) -> list[str]:
    """Missing help for a command or any of its subcommands (job / reads / writes)."""
    out = []
    if cmd.prog != prog:
        out.append(f"{prog}: COMMAND.prog is {cmd.prog!r}")
    for what in ("job", "reads", "writes"):
        if not getattr(cmd, what).strip():
            out.append(f"{prog}: no {what} in help")
    if not cmd.subs:
        out.append(f"{prog}: no subcommands")
    for sub in cmd.subs:
        for what in ("job", "reads", "writes"):
            if not getattr(sub, what).strip():
                out.append(f"{prog} {sub.name}: no {what} in help")
    return out


def problems() -> list[str]:
    """Every missing help / docstring across the declared commands and the SDK."""
    out: list[str] = []
    scripts = declared_scripts()
    if not scripts:
        out.append("pyproject.toml declares no [project.scripts]")
    for prog, target in sorted(scripts.items()):
        cmd, err = load_command(target)
        if err:
            out.append(f"{prog}: {err}")
            continue
        out.extend(command_problems(prog, cmd))
    sdk = importlib.import_module(SDK_MODULE)
    names = list(sdk.IMPORTED) + list(sdk.OFFERED)
    if list(sdk.__all__) != names:
        out.append("kgspin_loom.sdk.__all__ differs from IMPORTED + OFFERED")
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        out.append(f"kgspin_loom.sdk exports duplicated: {dupes}")
    for row in sdk_entries():
        if not row["present"]:
            out.append(f"sdk.{row['name']}: listed but not defined")
        elif not row["doc"].strip():
            where = "CONSTANT_DOCS entry" if row["kind"] == "constant" else "docstring"
            out.append(f"sdk.{row['name']}: no {where}")
        if not row["origin"]:
            out.append(f"sdk.{row['name']}: not re-exported from a kgspin_loom module")
    extra = sorted(set(sdk.CONSTANT_DOCS) - set(names))
    if extra:
        out.append(f"CONSTANT_DOCS documents names the SDK does not export: {extra}")
    return out


# ── render ────────────────────────────────────────────────────────────────────

def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _first_paragraph(doc: str) -> str:
    return _cell(doc.strip().split("\n\n", 1)[0]) if doc else ""


def _options(sub: Sub) -> str:
    parts = [f"`{' / '.join(flags)}` — {kw.get('help', '')}" for flags, kw in sub.options]
    if sub.passthrough:
        parts.append(f"extra args → script: {sub.passthrough}")
    return "; ".join(parts)


def _runs(sub: Sub) -> str:
    try:
        steps: Sequence[Step] = sub.steps(type("A", (), {"strict": False})())
    except Exception:  # noqa: BLE001
        return ""
    return ", ".join(f"`{s.path}`" for s in steps)


def render() -> str:
    """The full text of ``docs/ENTRY-POINTS.md`` from the commands and the SDK."""
    L: list[str] = []
    L += [
        "# kgspin-loom — entry points",
        "",
        "<!-- GENERATED by `kgspin-loom-entry-points build` from pyproject.toml [project.scripts],",
        "     each command's help (kgspin_loom/cli/) and the kgspin_loom.sdk docstrings.",
        "     Do not edit by hand; `kgspin-loom-entry-points check` (and its test) fail when stale. -->",
        "",
        "Every intended way to run loom or import it. Running loom = one of the",
        "commands below. Importing loom from another package = a name from `kgspin_loom.sdk`.",
        "Commands run the repo's own scripts by path, so they need a source checkout.",
        "",
        "## Commands",
        "",
    ]
    scripts = declared_scripts()
    for prog, target in sorted(scripts.items()):
        cmd, err = load_command(target)
        L += [f"### `{prog}`", "", f"Entry: `{target}`", ""]
        if err:
            L += [f"**Unresolvable:** {err}", ""]
            continue
        L += [_cell(cmd.job), "", f"- **Reads:** {_cell(cmd.reads)}",
              f"- **Writes:** {_cell(cmd.writes)}", ""]
        L += ["| Subcommand | Job | Reads | Writes | Runs | Options |",
              "|---|---|---|---|---|---|"]
        for sub in cmd.subs:
            L.append(f"| `{sub.name}` | {_cell(sub.job)} | {_cell(sub.reads)} | "
                     f"{_cell(sub.writes)} | {_runs(sub)} | {_cell(_options(sub))} |")
        L.append("")
    rows = sdk_entries()
    L += [
        "## SDK — `kgspin_loom.sdk`",
        "",
        "`from kgspin_loom.sdk import <name>`. The original import paths keep working.",
        "",
    ]
    for group, title in (("imported", "Imported by calling applications today"),
                         ("offered", "Offered (public seams no caller imports by name yet)")):
        grp = [r for r in rows if r["group"] == group]
        L += [f"### {title} ({len(grp)})", "", "| Name | Kind | From | Description |",
              "|---|---|---|---|"]
        for r in grp:
            L.append(f"| `{r['name']}` | {r['kind']} | `{r['origin']}` | "
                     f"{_first_paragraph(r['doc'])} |")
        L.append("")
    return "\n".join(L)


# ── command ───────────────────────────────────────────────────────────────────

COMMAND = Command(
    prog="kgspin-loom-entry-points",
    job="Generate or check docs/ENTRY-POINTS.md, the one document listing every declared "
    "command (with its help) and every SDK name (with its docstring).",
    reads="pyproject.toml [project.scripts], src/kgspin_loom/cli/, src/kgspin_loom/sdk.py "
    "and the docstrings of every name it exports",
    writes="docs/ENTRY-POINTS.md (build); nothing (check)",
    subs=(
        Sub(name="build",
            job="Regenerate docs/ENTRY-POINTS.md from the commands' help and the SDK docstrings.",
            reads="pyproject.toml, src/kgspin_loom/cli/, src/kgspin_loom/sdk.py",
            writes="docs/ENTRY-POINTS.md",
            steps=lambda a: ()),
        Sub(name="check",
            job="Exit 1 if any command/subcommand lacks help, any SDK name lacks a docstring, "
            "or docs/ENTRY-POINTS.md differs from a fresh build.",
            reads="pyproject.toml, src/kgspin_loom/cli/, src/kgspin_loom/sdk.py, docs/ENTRY-POINTS.md",
            writes="nothing; prints the problems; exit status is the verdict",
            steps=lambda a: ()),
    ),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``kgspin-loom-entry-points``."""
    args = build_parser(COMMAND).parse_args(argv)
    if args.subcommand == "build":
        DOC_PATH.write_text(render(), encoding="utf-8")
        print(f"wrote {DOC_PATH.relative_to(REPO_ROOT)}")
        found = problems()
        for p in found:
            print(f"PROBLEM: {p}", file=sys.stderr)
        return 1 if found else 0
    found = problems()
    if not DOC_PATH.is_file():
        found.append(f"{DOC_PATH.relative_to(REPO_ROOT)} is missing (run: kgspin-loom-entry-points build)")
    elif DOC_PATH.read_text(encoding="utf-8") != render():
        found.append(f"{DOC_PATH.relative_to(REPO_ROOT)} is stale (run: kgspin-loom-entry-points build)")
    for p in found:
        print(f"PROBLEM: {p}", file=sys.stderr)
    if not found:
        print("entry points OK")
    return 1 if found else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
