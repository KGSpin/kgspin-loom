"""Tests for the loom data-flow-graph instrument.

Verifies the ported core dataflow-graph instrument (static AST builder + dynamic
seam trace + reconcile) behaves correctly AND that the committed graph artifacts
are consistent with the live source — the parity the CI gate enforces.

$0 / no network / no model backend: the dynamic seams run the real loom code
in-memory (the same paths ast_trace.py drives).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GRAPH_DIR = REPO / "docs" / "architecture" / "loom-dataflow-graph"
GRAPH = GRAPH_DIR / "graph"
CI = REPO / "scripts" / "ci"


def _load_module(name: str, path: Path):
    """Import a graph-dir script as a module (the dir is not a package)."""
    if str(GRAPH_DIR) not in sys.path:
        sys.path.insert(0, str(GRAPH_DIR))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ast_build():
    return _load_module("loom_ast_build", GRAPH_DIR / "ast_build.py")


@pytest.fixture(scope="module")
def ast_trace():
    return _load_module("loom_ast_trace", GRAPH_DIR / "ast_trace.py")


# ---------------------------------------------------------------------------
# Static layer
# ---------------------------------------------------------------------------

def test_static_build_is_deterministic(ast_build, tmp_path):
    """Re-run == byte-for-byte identical (the CI drift gate relies on this)."""
    a, b = tmp_path / "a", tmp_path / "b"
    ast_build.build(a)
    ast_build.build(b)
    for name in ("nodes.json", "call_edges.json", "config_field_sites.json",
                 "gate_nodes.json", "pipeline_pathways.json", "reachability.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), f"{name} non-deterministic"


def test_all_pipeline_entries_resolve(ast_build, tmp_path):
    """Every declared loom pipeline entry exists in the source (no entry-not-found)."""
    ast_build.build(tmp_path)
    paths = json.loads((tmp_path / "pipeline_pathways.json").read_text())
    unresolved = {p: v["error"] for p, v in paths["pipelines"].items() if "error" in v}
    assert not unresolved, f"unresolved pipeline entries: {unresolved}"
    assert len(paths["pipelines"]) == len(ast_build.PIPELINE_ENTRIES)


def test_static_graph_is_nontrivial(ast_build, tmp_path):
    summary = ast_build.build(tmp_path)
    assert summary["nodes"] > 200
    assert summary["call_edges"] > 100
    assert summary["distinct_config_fields"] >= 10  # the governing toggles


def test_committed_static_graph_matches_source(ast_build, tmp_path):
    """Committed nodes/edges == code-derived (the static-consistency gate)."""
    ast_build.build(tmp_path)
    for name in ("nodes.json", "call_edges.json"):
        live = {n["id"] for n in json.loads((tmp_path / name).read_text()).get("nodes", [])} \
            if name == "nodes.json" else \
            {(e["from"], e["to"]) for e in json.loads((tmp_path / name).read_text())["edges"]}
        committed_doc = json.loads((GRAPH / name).read_text())
        committed = {n["id"] for n in committed_doc.get("nodes", [])} \
            if name == "nodes.json" else \
            {(e["from"], e["to"]) for e in committed_doc["edges"]}
        assert live == committed, (
            f"{name} DRIFT — committed graph != code-derived. "
            f"Run `make graph-build` and commit. "
            f"code-only={sorted(live - committed)[:5]} graph-only={sorted(committed - live)[:5]}"
        )


# ---------------------------------------------------------------------------
# Dynamic layer — the seams genuinely exercise the RCAs
# ---------------------------------------------------------------------------

def test_every_seam_runs_without_error(ast_trace):
    for scenario, fx in ast_trace.FIXTURES.items():
        for seam, fn in ast_trace.SEAMS.items():
            rec = ast_trace.run_one(seam, scenario, fn, fx)
            assert rec["error"] is None, f"{seam}×{scenario} errored: {rec['error']}"
            assert rec["fired_node_count"] > 0, f"{seam}×{scenario} fired nothing"


def test_resolve_view_union_dedups_shared_canonical(ast_trace):
    """membership + resolve_view union: the shared canonical collapses to one node."""
    for scenario in ast_trace.FIXTURES:
        m = ast_trace.seam_resolve_view_union(ast_trace.FIXTURES[scenario])
        assert m["source_graphs"] == 2
        assert m["dedup_count"] == 1, scenario          # the shared canonical
        assert m["shared_nodes"] == 1, scenario
        assert m["corroborated_count"] >= 1, scenario   # CCA cross-corpus fired


def test_edge_evidence_aggregation_adr009(ast_trace):
    """Two rows asserting the same triple aggregate into one edge with
    evidence_count==2 (not dropped to the first row)."""
    m = ast_trace.seam_resolve_view_union(ast_trace.FIXTURES["tech"])
    assert m["max_edge_evidence_count"] == 2


def test_from_graph_view_orphan_suppression(ast_trace):
    """from_graph_view: a source_doc_id=None edge is partitioned as unkeyed and
    renders only because both endpoints are present nodes (never dangled/bridged)."""
    for scenario in ast_trace.FIXTURES:
        m = ast_trace.seam_from_graph_view(ast_trace.FIXTURES[scenario])
        assert m["unkeyed_relationships"] == 1, scenario       # the orphan partitioned
        assert m["orphan_edges_rendered"] == 1, scenario        # rendered (both endpoints present)
        assert m["dedup_count"] == 1, scenario


def test_stitch_two_hop_joins_on_shared_bridge(ast_trace):
    for scenario in ast_trace.FIXTURES:
        m = ast_trace.seam_stitch_two_hop(ast_trace.FIXTURES[scenario])
        assert m["stitched_paths"] == 1, scenario
        assert "—offers→" in m["path_sample"] and "—treats→" in m["path_sample"]


def test_assemble_world_honest_empty(ast_trace):
    """world build + serialize: full/empty/invalid-focus statuses are first-class."""
    for scenario in ast_trace.FIXTURES:
        m = ast_trace.seam_assemble_world(ast_trace.FIXTURES[scenario])
        assert m["full_status"] == "full"
        assert m["empty_status"] == "empty"            # focus=[] → honest empty
        assert m["invalid_focus_status"] == "empty"    # bad seed → honest empty, no crash
        assert m["focused_status"] == "ok"
        assert m["stitched_paths"] == 1


def test_snap_corroborate_exact_and_reject(ast_trace):
    """snap path: real masters snap exactly; a generic surface zero-snaps; the
    master-snap corroboration signal reaches resolve_view."""
    for scenario in ast_trace.FIXTURES:
        m = ast_trace.seam_snap_corroborate(ast_trace.FIXTURES[scenario])
        assert m["snapped"] >= 1, scenario
        assert m["no_snap"] >= 1, scenario             # the generic surface rejected
        assert m["master_snap_corroborated_nodes"] >= 1, scenario


def test_seam_probes_fire(ast_trace):
    """The load-bearing RCA functions actually execute (the dynamic verdict)."""
    expect = {
        "resolve_view_union": "resolve_view",
        "from_graph_view": "membership.from_graph_view",
        "stitch_two_hop": "stitch_two_hop",
        "assemble_world": "assemble_world",
        "snap_corroborate": "snap_propose",
    }
    fx = ast_trace.FIXTURES["pharma"]
    for seam, probe in expect.items():
        rec = ast_trace.run_one(seam, "pharma", ast_trace.SEAMS[seam], fx)
        assert probe in rec["seam_probes"], f"{seam}: probe {probe} did not fire"


# ---------------------------------------------------------------------------
# Reconcile + committed artifacts
# ---------------------------------------------------------------------------

def test_committed_artifacts_exist():
    for name in ("nodes.json", "call_edges.json", "config_field_sites.json",
                 "gate_nodes.json", "pipeline_pathways.json", "reachability.json",
                 "trace_capture_all.json", "pipeline_pathways_dynamic.json",
                 "dynamic_trace_reconciliation.md", "GRAPH-SUMMARY.md"):
        assert (GRAPH / name).exists(), f"missing committed artifact {name}"


def test_committed_trace_zero_errors():
    trace = json.loads((GRAPH / "trace_capture_all.json").read_text())
    assert trace["runs"], "no runs captured"
    assert all(r["error"] is None for r in trace["runs"])


def test_node_confirmation_has_confirmations():
    dyn = json.loads((GRAPH / "pipeline_pathways_dynamic.json").read_text())
    counts = dyn["node_confirmation"]["summary"]["counts"]
    assert counts["DYN_CONFIRMED"] > 0
    # every contradiction is classified by mechanism (no un-triaged surprises)
    contras = (counts["DYN_CONTRADICTED"])
    kinds = dyn["node_confirmation"]["summary"]["contradiction_kinds"]
    assert sum(kinds.values()) == contras


# ---------------------------------------------------------------------------
# Gates (the data-flow graph enforcement)
# ---------------------------------------------------------------------------

def test_static_consistency_gate_passes():
    """The committed graph == code-derived graph (the real drift gate)."""
    proc = subprocess.run(
        [sys.executable, str(CI / "graph_static_consistency.py"), "--json"],
        capture_output=True, text=True, cwd=str(REPO),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["consistent"], report


def test_trace_freshness_gate_advisory_exit0():
    """Advisory mode always exits 0 (mtime is a local signal)."""
    proc = subprocess.run(
        [sys.executable, str(CI / "graph_trace_freshness.py")],
        capture_output=True, text=True, cwd=str(REPO),
    )
    assert proc.returncode == 0, proc.stderr


def test_path_coupling_gate_clean_tree_passes():
    """With no pipeline files changed, the coupling gate passes."""
    proc = subprocess.run(
        ["bash", str(CI / "check_graph_amended.sh")],
        capture_output=True, text=True, cwd=str(REPO),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
