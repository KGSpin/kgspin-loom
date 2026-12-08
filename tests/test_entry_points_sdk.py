"""Declared commands + SDK + generated doc.

Fails when a declared command or subcommand has no help (job / reads / writes),
when an SDK name has no docstring (or CONSTANT_DOCS entry), when an SDK name is
not the very object at its original import path, or when docs/ENTRY-POINTS.md is
stale. Offline, no DB, no subprocess.
"""

from __future__ import annotations

import importlib
from dataclasses import replace

import pytest

from kgspin_loom import sdk
from kgspin_loom.cli import _common
from kgspin_loom.cli import entry_points as ep
from kgspin_loom.cli import graph

EXPECTED_COMMANDS = {
    "kgspin-loom-graph": "kgspin_loom.cli.graph:main",
    "kgspin-loom-entry-points": "kgspin_loom.cli.entry_points:main",
}


def test_pyproject_declares_the_commands():
    assert ep.declared_scripts() == EXPECTED_COMMANDS


def test_no_missing_help_or_docstring():
    assert ep.problems() == []


def test_entry_points_doc_is_current():
    assert ep.DOC_PATH.is_file(), "run: kgspin-loom-entry-points build"
    assert ep.DOC_PATH.read_text(encoding="utf-8") == ep.render(), (
        "docs/ENTRY-POINTS.md is stale — run: kgspin-loom-entry-points build"
    )


@pytest.mark.parametrize("prog,target", sorted(EXPECTED_COMMANDS.items()))
def test_every_command_and_subcommand_help_says_job_reads_writes(prog, target, capsys):
    cmd, err = ep.load_command(target)
    assert err is None
    parser = _common.build_parser(cmd)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0
    top = capsys.readouterr().out
    assert "Reads:" in top and "Writes:" in top
    for sub in cmd.subs:
        assert sub.name in top
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([sub.name, "--help"])
        assert exc.value.code == 0
        text = capsys.readouterr().out
        assert "Reads:" in text and "Writes:" in text and sub.job.split()[0] in text


@pytest.mark.parametrize("prog,target", sorted(EXPECTED_COMMANDS.items()))
def test_every_step_script_exists(prog, target):
    cmd, _ = ep.load_command(target)
    ns = type("A", (), {"strict": True})()
    for sub in cmd.subs:
        for step in sub.steps(ns):
            assert (_common.REPO_ROOT / step.path).is_file(), f"{prog} {sub.name}: {step.path}"


def test_graph_check_matches_makefile_semantics():
    advisory = graph._check_steps(type("A", (), {"strict": False})())
    strict = graph._check_steps(type("A", (), {"strict": True})())
    # make graph-check: amended.sh || true; the two python gates without --strict
    assert [s.allow_fail for s in advisory] == [True, False, False]
    assert [s.args for s in advisory] == [(), (), ()]
    # make graph-check-strict: all blocking, the two python gates with --strict
    assert [s.allow_fail for s in strict] == [False, False, False]
    assert [s.args for s in strict] == [(), ("--strict",), ("--strict",)]


def test_sdk_exports_are_the_original_objects():
    origins = ep.sdk_origins()
    assert set(origins) == set(sdk.__all__)
    for name in sdk.__all__:
        mod_name, _, attr = origins[name].rpartition(".")
        mod = importlib.import_module(mod_name)
        assert getattr(sdk, name) is getattr(mod, attr), name


def test_sdk_covers_every_name_imported_by_other_repos():
    # 69 (module, name) pairs -> 69 SDK names (the two different Provenance
    # classes become Provenance / ManifestProvenance), plus the 4 functions
    # applications call on the imported `service` module.
    assert len(sdk.IMPORTED) == 73
    assert {"Provenance", "ManifestProvenance", "service", "make_engine"} <= set(sdk.IMPORTED)
    assert len(sdk.OFFERED) == 11


def test_checker_flags_missing_command_help():
    bad = replace(graph.COMMAND, subs=(replace(graph.COMMAND.subs[0], reads=" "),))
    assert any("no reads" in p for p in ep.command_problems("kgspin-loom-graph", bad))
    assert any("no job" in p for p in ep.command_problems("kgspin-loom-graph", replace(bad, job="")))


def test_checker_flags_undocumented_sdk_constant(monkeypatch):
    docs = dict(sdk.CONSTANT_DOCS)
    docs.pop("SNAP_FUZZY_NAME")
    monkeypatch.setattr(sdk, "CONSTANT_DOCS", docs)
    assert "sdk.SNAP_FUZZY_NAME: no CONSTANT_DOCS entry" in ep.problems()


def test_checker_flags_dataclass_autodoc_as_missing():
    from dataclasses import dataclass

    @dataclass
    class Bare:
        x: int

    assert ep._own_doc(Bare) == ""


def test_check_command_fails_on_stale_doc(tmp_path, monkeypatch, capsys):
    stale = tmp_path / "ENTRY-POINTS.md"
    stale.write_text(ep.render() + "\nhand edit\n", encoding="utf-8")
    monkeypatch.setattr(ep, "DOC_PATH", stale)
    monkeypatch.setattr(ep, "REPO_ROOT", tmp_path)
    assert ep.main(["check"]) == 1
    assert "stale" in capsys.readouterr().err
    stale.write_text(ep.render(), encoding="utf-8")
    assert ep.main(["check"]) == 0


def test_passthrough_forwards_script_options_and_rejects_them_otherwise(monkeypatch):
    cmd = _common.Command(
        prog="probe", job="j", reads="r", writes="w",
        subs=(
            _common.Sub(name="with-passthrough", job="j", reads="r", writes="w",
                        steps=lambda a: (_common.Step("scripts/example.py"),),
                        passthrough="[ARGS]"),
            _common.Sub(name="without", job="j", reads="r", writes="w",
                        steps=lambda a: (_common.Step("scripts/example.py"),)),
        ),
    )
    seen = {}
    monkeypatch.setattr(_common, "run_steps", lambda steps, extra=(): seen.update(
        steps=[s.path for s in steps], extra=list(extra)) or 0)
    assert _common.main_for(cmd, ["with-passthrough", "directed", "--x", "1"]) == 0
    assert seen == {"steps": ["scripts/example.py"], "extra": ["directed", "--x", "1"]}
    with pytest.raises(SystemExit):
        _common.main_for(cmd, ["without", "--bogus"])
