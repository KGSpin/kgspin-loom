#!/usr/bin/env python3
"""graph_trace_freshness.py — loom data-flow graph dynamic-trace freshness guard.

Adapted from kgspin-core scripts/ci/graph_trace_freshness.py, re-rooted to loom.

The path-coupling gate (``check_graph_amended.sh``) enforces that a PR which touches
the loom pipeline ALSO touches *something* under the canonical graph dir. The
static-consistency gate (``graph_static_consistency.py``) asserts the code-derived
STATIC graph == the committed static graph. Neither closes this gap: the **dynamic
trace** (``graph/trace_capture_all.json``, produced by ``ast_trace.py`` + folded by
``reconcile.py``) can silently go STALE while both other gates stay green —

    * the coupling gate passes if you touch *any* graph-dir file (a README edit
      satisfies it) without ever re-running the trace;
    * the static gate only compares the AST-derived static graph, which the dynamic
      trace is not part of.

So the dynamic layer — the stitch/assemble/resolve/snap RUNTIME behaviour the
data-flow RCAs hang off — had no automatic "you changed the pipeline but didn't
re-capture the trace" tripwire. This guard makes it durable.

How it works
------------
Compare the mtime of ``graph/trace_capture_all.json`` against the NEWEST mtime of
the loom-pipeline file set (the same set the coupling gate guards). If
the trace predates the newest pipeline source, the trace is stale.

    default (advisory) : FRESH/WARN, exit 0   — wired into ``make graph-check``
    --strict (blocking): BLOCK, exit 2        — wired into ``make graph-check-strict``

mtime caveat (honest)
---------------------
File mtimes are a LOCAL signal: ``git checkout`` does not preserve them, so in a
fresh CI checkout every file gets the checkout time and this guard is a no-op
(everything looks "fresh"). That is intentional: the gap this closes is the *local
developer* loop — "I edited resolve_view and re-ran ast_build.py (static), but forgot
ast_trace.py (dynamic)". For the CI plane the coupling gate + static-consistency gate
already fire on the PR diff. A git-diff-range refinement is the natural follow-up.

Exit codes
    0  fresh, OR stale in advisory mode
    2  stale in --strict mode
    3  harness error (trace or source tree missing)

Usage
    python scripts/ci/graph_trace_freshness.py [--strict] [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GRAPH_DIR = REPO / "docs" / "architecture" / "loom-dataflow-graph"
TRACE = GRAPH_DIR / "graph" / "trace_capture_all.json"
SRC = REPO / "src" / "kgspin_loom"

# The loom pipeline surface — mirrors ast_build.py's SCOPE_DIRS + SCOPE_FILES and
# the EXTRACTION_RE in check_graph_amended.sh. Kept in lockstep: if one moves, move
# the others.
_SCOPE_DIRS = ("engine", "stitch", "snapping", "join_strategies", "build")
_SCOPE_FILES = (
    "corroboration.py",
    "storage/views.py",
    "provenance/stitch_provenance.py",
    "provenance/contract.py",
)


def _pipeline_files() -> list[Path]:
    files: list[Path] = []
    for sub in _SCOPE_DIRS:
        d = SRC / sub
        if d.exists():
            files.extend(p for p in sorted(d.rglob("*.py"))
                         if "__pycache__" not in p.parts)
    for rel in _SCOPE_FILES:
        p = SRC / rel
        if p.exists():
            files.append(p)
    return files


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true",
                    help="exit 2 (block) if the dynamic trace is stale, instead of advisory exit 0")
    ap.add_argument("--json", action="store_true", help="emit a machine-readable JSON report")
    args = ap.parse_args()

    if not TRACE.exists():
        print(f"graph-trace-freshness: ERROR — missing {TRACE.relative_to(REPO)}", file=sys.stderr)
        return 3

    # CI plane: mtimes are a LOCAL signal (see "mtime caveat" above). The docstring's
    # assumption that a fresh checkout makes this a no-op is WRONG in practice: git
    # writes files in sequence with sub-second mtime spread, so the comparison becomes
    # a checkout write-order lottery (observed 2026-07-29: "STALE by 0s" on a clean
    # checkout because the trace happened to be written before storage/views.py).
    # In CI the coupling gate + static-consistency gate carry the real guarantees, so
    # this guard reports and exits 0 there — strictness stays meaningful locally.
    if os.environ.get("CI"):
        print("graph-trace-freshness: SKIPPED in CI — checkout mtimes are write-order noise, "
              "not an edit signal; freshness is a local-developer guard (static-consistency + "
              "coupling gates cover the CI plane).")
        return 0
    src_files = _pipeline_files()
    if not src_files:
        print(f"graph-trace-freshness: ERROR — no loom pipeline source files found under "
              f"{SRC.relative_to(REPO)} (tree moved?)", file=sys.stderr)
        return 3

    trace_mtime = TRACE.stat().st_mtime
    newest = max(src_files, key=lambda p: p.stat().st_mtime)
    newest_mtime = newest.stat().st_mtime
    stale = trace_mtime < newest_mtime

    report = {
        "trace": str(TRACE.relative_to(REPO)),
        "trace_mtime": trace_mtime,
        "newest_pipeline_src": str(newest.relative_to(REPO)),
        "newest_pipeline_src_mtime": newest_mtime,
        "pipeline_files_checked": len(src_files),
        "stale": stale,
        "lag_seconds": round(newest_mtime - trace_mtime, 1) if stale else 0.0,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("graph-trace-freshness (dynamic-trace freshness)")
        print(f"  trace:                {report['trace']}")
        print(f"  newest pipeline src:  {report['newest_pipeline_src']}")
        print(f"  files checked:        {report['pipeline_files_checked']}")
        if not stale:
            print("  RESULT: FRESH — trace_capture_all.json is newer than the loom pipeline.")
        else:
            print(f"  RESULT: STALE — the dynamic trace predates the pipeline by "
                  f"{report['lag_seconds']:.0f}s.")
            print(f"    newest src: {report['newest_pipeline_src']}")
            print("  => regenerate the dynamic layer:")
            print("       python docs/architecture/loom-dataflow-graph/ast_trace.py   # strict, no lenient flag")
            print("       python docs/architecture/loom-dataflow-graph/reconcile.py")
            print("     then commit graph/trace_capture_all.json + the reconciled artifacts.")

    if stale and args.strict:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
