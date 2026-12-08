#!/usr/bin/env python3
"""graph_static_consistency.py — loom data-flow graph SECONDARY check (real drift gate).

Adapted from kgspin-core scripts/ci/graph_static_consistency.py, re-rooted
to loom. The canonical static graph is produced by ``ast_build.py`` — a CODE-
INTROSPECTING builder that walks the loom pipeline source tree with the Python
``ast`` module and DERIVES the graph from the code. Because it is deterministic AND
reads the live source, we assert **EQUALITY**: regenerate into a temp dir and
compare the node-id set + call-edge set against the committed ``graph/nodes.json`` /
``graph/call_edges.json``.

What it DETECTS (both directions):
    * nodes/edges the CODE has but the committed graph LACKS  → graph is stale, the
      pipeline source grew/changed and the graph wasn't regenerated.
    * nodes/edges the committed graph has but the CODE no longer produces → a
      hand-edit or a stale commit.

CI-safety: ``ast_build.py`` imports only ``ast`` + ``json`` + ``pathlib`` — no model
backend, no network, fully deterministic (re-run == byte-for-byte).

Exit codes
    0  consistent
    0  drift found, advisory mode (report only)
    2  drift found, --strict mode (promote-to-blocking)
    3  harness error (builder failed / files missing)

Usage
    python scripts/ci/graph_static_consistency.py [--strict] [--json]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GRAPH_DIR = REPO / "docs" / "architecture" / "loom-dataflow-graph"
BUILDER = GRAPH_DIR / "ast_build.py"
COMMITTED_NODES = GRAPH_DIR / "graph" / "nodes.json"
COMMITTED_EDGES = GRAPH_DIR / "graph" / "call_edges.json"


def _regenerate(tmp: Path) -> tuple[dict, dict]:
    """Run the code-introspecting builder into an isolated dir.

    ``ast_build.py`` resolves the repo root from its own location, so we run the
    committed copy in place and just redirect its output dir with ``--out``.
    """
    out = tmp / "graph"
    proc = subprocess.run(
        [sys.executable, str(BUILDER), "--out", str(out)],
        cwd=str(REPO), capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ast_build.py failed (rc={proc.returncode}):\n{proc.stderr}")
    nodes = json.loads((out / "nodes.json").read_text(encoding="utf-8"))
    edges = json.loads((out / "call_edges.json").read_text(encoding="utf-8"))
    return nodes, edges


def _node_ids(doc: dict) -> set[str]:
    return {n["id"] for n in doc["nodes"]}


def _edge_keys(doc: dict) -> set[tuple[str, str]]:
    return {(e["from"], e["to"]) for e in doc["edges"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true",
                    help="exit 2 (block) if drift is found, instead of advisory exit 0")
    ap.add_argument("--json", action="store_true", help="emit a machine-readable JSON report")
    args = ap.parse_args()

    for required in (BUILDER, COMMITTED_NODES, COMMITTED_EDGES):
        if not required.exists():
            print(f"graph-static-consistency: ERROR — missing {required.relative_to(REPO)}", file=sys.stderr)
            return 3

    try:
        with tempfile.TemporaryDirectory(prefix="loom_graph_static_") as td:
            regen_nodes, regen_edges = _regenerate(Path(td))
    except Exception as exc:  # builder crash / malformed output
        print(f"graph-static-consistency: ERROR — {exc}", file=sys.stderr)
        return 3

    committed_nodes = json.loads(COMMITTED_NODES.read_text(encoding="utf-8"))
    committed_edges = json.loads(COMMITTED_EDGES.read_text(encoding="utf-8"))

    rn, cn = _node_ids(regen_nodes), _node_ids(committed_nodes)
    re_, ce = _edge_keys(regen_edges), _edge_keys(committed_edges)

    nodes_code_has_graph_lacks = sorted(rn - cn)
    nodes_graph_has_code_lacks = sorted(cn - rn)
    edges_code_has_graph_lacks = sorted(re_ - ce)
    edges_graph_has_code_lacks = sorted(ce - re_)

    consistent = not (nodes_code_has_graph_lacks or nodes_graph_has_code_lacks
                      or edges_code_has_graph_lacks or edges_graph_has_code_lacks)

    report = {
        "builder": "ast_build.py (code-introspecting)",
        "builder_nodes": len(regen_nodes["nodes"]),
        "committed_nodes": len(committed_nodes["nodes"]),
        "builder_edges": len(regen_edges["edges"]),
        "committed_edges": len(committed_edges["edges"]),
        "nodes_in_code_missing_from_graph": nodes_code_has_graph_lacks,
        "nodes_in_graph_missing_from_code": nodes_graph_has_code_lacks,
        "edges_in_code_missing_from_graph": [list(e) for e in edges_code_has_graph_lacks],
        "edges_in_graph_missing_from_code": [list(e) for e in edges_graph_has_code_lacks],
        "consistent": consistent,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("graph-static-consistency (code-derived equality check)")
        print(f"  code (ast_build.py): {report['builder_nodes']} nodes / {report['builder_edges']} edges")
        print(f"  committed graph:     {report['committed_nodes']} nodes / {report['committed_edges']} edges")
        if consistent:
            print("  RESULT: CONSISTENT — committed graph == code-derived graph.")
        else:
            print("  RESULT: DRIFT — the committed graph does not match the code:")
            for nid in nodes_code_has_graph_lacks:
                print(f"    [+node in CODE, missing from graph]  {nid}")
            for nid in nodes_graph_has_code_lacks:
                print(f"    [-node in GRAPH, gone from code]     {nid}")
            for frm, to in edges_code_has_graph_lacks:
                print(f"    [+edge in CODE]  {frm} -> {to}")
            for frm, to in edges_graph_has_code_lacks:
                print(f"    [-edge in GRAPH] {frm} -> {to}")
            print("  => regenerate:  python docs/architecture/loom-dataflow-graph/ast_build.py")
            print("     then commit graph/nodes.json + graph/call_edges.json.")

    if not consistent and args.strict:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
