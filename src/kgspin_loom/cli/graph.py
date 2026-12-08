"""``kgspin-loom-graph`` — loom's data-flow graph governance.

The declared equivalent of the Makefile ``graph-*`` targets: same scripts, same
order, same advisory/strict semantics. The Makefile stays as it is.
"""

from __future__ import annotations

from collections.abc import Sequence

from kgspin_loom.cli._common import Command, Step, Sub, main_for

_G = "docs/architecture/loom-dataflow-graph"
_GRAPH_JSON = f"{_G}/graph/"

_BUILD = (Step(f"{_G}/ast_build.py"),)
_TRACE = (Step(f"{_G}/ast_trace.py"), Step(f"{_G}/reconcile.py"))


def _check_steps(args) -> tuple[Step, ...]:
    strict = bool(getattr(args, "strict", False))
    flag = ("--strict",) if strict else ()
    return (
        Step("scripts/ci/check_graph_amended.sh", kind="sh", allow_fail=not strict),
        Step("scripts/ci/graph_static_consistency.py", args=flag),
        Step("scripts/ci/graph_trace_freshness.py", args=flag),
    )


COMMAND = Command(
    prog="kgspin-loom-graph",
    job=(
        "Build, trace, reconcile and gate loom's data-flow graph "
        f"({_G}/), the code-derived map of loom's stitch/assemble/resolve/snap pipeline."
    ),
    reads=f"src/kgspin_loom/ (AST), {_GRAPH_JSON}",
    writes=f"{_GRAPH_JSON} (build/trace/regen); nothing (check)",
    subs=(
        Sub(
            name="build",
            job="Regenerate the static, code-derived graph (deterministic). Same as `make graph-build`.",
            reads="src/kgspin_loom/ (AST only; imports nothing)",
            writes=f"{_GRAPH_JSON}nodes.json, call_edges.json, imports.json, inheritance.json, "
            "config_field_sites.json, gate_nodes.json, pipeline_pathways.json, reachability.json",
            steps=lambda a: _BUILD,
        ),
        Sub(
            name="trace",
            job="Re-run the dynamic seam trace (in-memory, no DB, no LLM) and reconcile it "
            "against the static graph. Same as `make graph-trace`.",
            reads=f"src/kgspin_loom/ (executes the pipeline seams on synthetic data), {_GRAPH_JSON}*.json",
            writes=f"{_GRAPH_JSON}trace_capture_all.json, pipeline_pathways_dynamic.json, "
            "dynamic_trace_reconciliation.md, GRAPH-SUMMARY.md",
            steps=lambda a: _TRACE,
        ),
        Sub(
            name="regen",
            job="Full regeneration: build, then trace + reconcile. Same as `make graph-regen`.",
            reads=f"src/kgspin_loom/, {_GRAPH_JSON}",
            writes=f"{_GRAPH_JSON} (everything build and trace write)",
            steps=lambda a: _BUILD + _TRACE,
        ),
        Sub(
            name="check",
            job="Run the three data-flow graph gates: path coupling (a pipeline change must touch the "
            "graph dir), static consistency (rebuild in a temp dir and diff), trace freshness. "
            "Advisory by default (`make graph-check`); `--strict` makes all three blocking "
            "(`make graph-check-strict`, the CI gate).",
            reads=f"git diff BASE_REF..HEAD_REF (env, default origin/master..HEAD), src/kgspin_loom/, "
            f"{_GRAPH_JSON}; env GRAPH_GATE_OVERRIDE, PR_BODY, PR_LABELS",
            writes="nothing (static rebuild goes to a temp dir); exit status is the verdict",
            steps=_check_steps,
            options=((("--strict",), {"action": "store_true",
                                       "help": "make every gate blocking (the CI setting)"}),),
        ),
    ),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``kgspin-loom-graph``."""
    return main_for(COMMAND, argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
