"""Shared plumbing for loom's declared commands.

A command is a :class:`Command`: a job line plus what it reads and writes, and a
tuple of :class:`Sub` subcommands, each with its own job/reads/writes and the
existing script(s) it runs. :func:`build_parser` turns that into an argparse
parser whose descriptions carry ``Reads:`` / ``Writes:`` lines, and
:mod:`kgspin_loom.cli.entry_points` renders ``docs/ENTRY-POINTS.md`` from the
same parsers, so the help text and the document cannot drift apart.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

#: Repo root of the source checkout this package was imported from
#: (``src/kgspin_loom/cli/_common.py`` → four levels up).
REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Step:
    """One existing script to run: a repo-relative path, how to run it, and its fixed args.

    ``kind`` is ``"py"`` (run with the current interpreter) or ``"sh"`` (run with
    ``bash``). ``allow_fail`` mirrors a Makefile ``|| true``: a non-zero exit is
    reported but does not fail the command.
    """

    path: str
    kind: str = "py"
    args: tuple[str, ...] = ()
    allow_fail: bool = False


@dataclass(frozen=True)
class Sub:
    """A subcommand: its job, what it reads, what it writes, and the steps it runs.

    ``steps`` is a callable taking the parsed arguments so a flag (``--strict``)
    can change the steps. ``passthrough`` (its text is shown in the help) lets
    any further command-line arguments go to the last step unchanged, for
    scripts that take their own arguments.
    """

    name: str
    job: str
    reads: str
    writes: str
    steps: Callable[[argparse.Namespace], Sequence[Step]]
    passthrough: str = ""
    options: tuple[tuple[tuple[str, ...], dict], ...] = field(default=())


@dataclass(frozen=True)
class Command:
    """A declared command: one job, what it reads and writes, and its subcommands."""

    prog: str
    job: str
    reads: str
    writes: str
    subs: tuple[Sub, ...]


def describe(job: str, reads: str, writes: str) -> str:
    """The help-description format every command and subcommand uses."""
    return f"{job}\n\nReads:  {reads}\nWrites: {writes}"


def build_parser(cmd: Command) -> argparse.ArgumentParser:
    """Build the argparse parser for ``cmd``; each subcommand stores its :class:`Sub`."""
    parser = argparse.ArgumentParser(
        prog=cmd.prog,
        description=describe(cmd.job, cmd.reads, cmd.writes),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sp = parser.add_subparsers(dest="subcommand", metavar="SUBCOMMAND", required=True)
    for sub in cmd.subs:
        p = sp.add_parser(
            sub.name,
            help=sub.job,
            description=describe(sub.job, sub.reads, sub.writes),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        for flags, kw in sub.options:
            p.add_argument(*flags, **kw)
        if sub.passthrough:
            p.epilog = f"Any further arguments go to the script unchanged: {sub.passthrough}"
        p.set_defaults(_sub=sub)
    return parser


def _require_checkout() -> None:
    if not (REPO_ROOT / "pyproject.toml").is_file() or not (REPO_ROOT / "scripts").is_dir():
        sys.exit(
            f"kgspin-loom commands run the repo's own scripts and need a source checkout; "
            f"none found at {REPO_ROOT} (install loom editable from a clone)."
        )


def run_steps(steps: Sequence[Step], extra: Sequence[str] = ()) -> int:
    """Run ``steps`` in order from the repo root; stop at the first failing step.

    Returns the exit code of the failing step, or 0. ``extra`` is appended to the
    last step's arguments.
    """
    _require_checkout()
    for i, step in enumerate(steps):
        path = REPO_ROOT / step.path
        if not path.is_file():
            print(f"[kgspin-loom] missing script: {step.path}", file=sys.stderr)
            return 2
        argv = [sys.executable, str(path)] if step.kind == "py" else ["bash", str(path)]
        argv += list(step.args)
        if i == len(steps) - 1:
            argv += list(extra)
        print(f"[kgspin-loom] $ {' '.join(argv[1:] if step.kind == 'py' else argv)}", flush=True)
        rc = subprocess.call(argv, cwd=REPO_ROOT, env=os.environ.copy())
        if rc != 0:
            if step.allow_fail:
                print(f"[kgspin-loom] {step.path} exited {rc} (advisory, continuing)", flush=True)
                continue
            return rc
    return 0


def main_for(cmd: Command, argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` for ``cmd`` and run the chosen subcommand's steps."""
    parser = build_parser(cmd)
    args, extra = parser.parse_known_args(argv)
    sub: Sub = args._sub
    extra = [a for a in extra if a != "--"]
    if extra and not sub.passthrough:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return run_steps(sub.steps(args), extra)
