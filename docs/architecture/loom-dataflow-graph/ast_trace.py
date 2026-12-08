#!/usr/bin/env python3
"""ast_trace.py — dynamic-trace validator for the loom pipeline seams.

Adapted from kgspin-core's ``ast_trace.py``. Where core runs the 6
extractors × ≥2 issuers under ``sys.settrace``, loom runs its **stitch → assemble
→ resolve_view → snap/corroborate → world-graph** seams over ≥2 in-memory
source-graphs that share ≥1 canonical. Every run executes the REAL loom code under
read-only ``sys.settrace`` (no production mutation) and captures:

  * the execution-surface functions that ACTUALLY fired (node ids, matching the
    static graph's ``module.Class.func`` convention),
  * the caller->callee CALL EDGES actually taken,
  * the seam's result metrics (node/edge/dedup/stitch/snap counts), and
  * which named seam-probe functions fired (the loom analog of core's
    plan-dispatch hits).

The seams exercised:

  * ``resolve_view_union``       — membership (``by_canonical_key``) + resolve_view
                                   union + intrinsic dedup + edge-evidence
                                   aggregation + corroboration propagation.
  * ``from_graph_view``          — the ``source_doc_id`` partition + the
                                   ORPHAN-SUPPRESSION render-guard (an edge with
                                   ``source_doc_id is None`` renders only when both
                                   endpoints are nodes; never dangled / bridged).
  * ``stitch_two_hop``           — the cross-domain two-hop join + JoinGuard
                                   (earned-evidence + cross-issuer frequency) + near-misses.
  * ``assemble_world``           — world-graph build + bounded BFS serialize +
                                   focus-narrowing / honest-empty (orphan suppression
                                   at render time).
  * ``snap_corroborate``         — the snapping pipeline (candidate-gen → EXACT
                                   match → attribute-flow) feeding the master-snap
                                   corroboration signal + ``same_as`` identity edges
                                   back through resolve_view (the snap/stitch path).

ISOLATION: pure in-memory, ZERO network, ZERO model backend, no model calls.
STRICT mode — no lenient flag (parity with core). Deterministic.

Output: ``graph/trace_capture_all.json`` (consumed by reconcile.py).

Usage:
    python docs/architecture/loom-dataflow-graph/ast_trace.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

# The loom pipeline modules to attribute fired frames to — mirrors ast_build.py's
# SCOPE_DIRS + SCOPE_FILES so the trace's node ids are comparable to the static graph.
TRACE_ROOTS = (
    "kgspin_loom.engine",
    "kgspin_loom.stitch",
    "kgspin_loom.snapping",
    "kgspin_loom.join_strategies",
    "kgspin_loom.build",
    "kgspin_loom.corroboration",
    "kgspin_loom.storage.views",
    "kgspin_loom.provenance.stitch_provenance",
    "kgspin_loom.provenance.contract",
)

# Named seam probes — the loom analog of core's PLAN_CONSUMERS. After each run we
# report which of these fired (by node-id suffix match), so the reconciliation can
# state per-seam whether the load-bearing RCA function actually executed.
SEAM_PROBES = {
    "membership.from_rows": "AssemblyIndex.from_rows",
    "membership.from_graph_view": "AssemblyIndex.from_graph_view",
    "bridge_key": "assembly.bridge_key",
    "resolve_view": "assembly.resolve_view",
    "corroborate_node": "corroboration_propagation.corroborate_node",
    "promote_corroboration": "corroboration_propagation.promote_corroboration",
    "edge_corroboration_min": "assembly._edge_corroboration_status",
    "stitch_two_hop": "naive_join.stitch_two_hop",
    "join_guard_build": "JoinGuard.build",
    "near_misses": "naive_join.near_misses",
    "assemble_world": "world_graph.assemble_world",
    "serialize_world": "world_graph.serialize_world",
    "bfs_bounded": "world_graph._bfs_bounded",
    "snap_propose": "SnappingEngine.propose",
    "exact_match": "ExactMatcher.match",
    "candidate_gen": "InMemoryCandidateProvider.candidates",
}


def _node_id(frame) -> str | None:
    mod = frame.f_globals.get("__name__", "")
    if not any(mod == r or mod.startswith(r + ".") for r in TRACE_ROOTS):
        return None
    qual = frame.f_code.co_qualname if hasattr(frame.f_code, "co_qualname") \
        else frame.f_code.co_name
    qual = qual.replace(".<locals>", "")
    return f"{mod}.{qual}"


class Tracer:
    def __init__(self):
        self.nodes: "OrderedDict[str, int]" = OrderedDict()
        self.edges: Counter = Counter()

    def __call__(self, frame, event, arg):
        if event != "call":
            return None
        nid = _node_id(frame)
        if nid is None:
            return None
        self.nodes[nid] = self.nodes.get(nid, 0) + 1
        back = frame.f_back
        if back is not None:
            caller = _node_id(back)
            if caller:
                self.edges[(caller, nid)] += 1
        return None


# ===========================================================================
# Fixtures — ≥2 source-graphs per scenario that SHARE ≥1 canonical entity.
# Two scenarios (the loom analog of core's ≥2 issuers): a pharma corpus and a
# tech corpus, each a distinct shared-canonical structure.
# ===========================================================================

FIXTURES = {
    "pharma": {
        "kind": "financial(PFE)+clinical(NCT) sharing COMMERCIAL_OFFERING|paxlovid",
        # --- row form (resolve_view / from_rows) ---
        "entity_rows": [
            {"entity_id": "edgar:PFE::COMPANY|pfizer inc", "source_id": "edgar:PFE",
             "domain": "financial", "entity_type": "COMPANY",
             "canonical_surface": "Pfizer Inc.", "canonical_key": "COMPANY|pfizer inc",
             "canonical_id": None, "corroboration_status": "authoritative",
             "extraction_method": "edgar"},
            {"entity_id": "edgar:PFE::COMMERCIAL_OFFERING|paxlovid", "source_id": "edgar:PFE",
             "domain": "financial", "entity_type": "COMMERCIAL_OFFERING",
             "canonical_surface": "Paxlovid", "canonical_key": "COMMERCIAL_OFFERING|paxlovid",
             "canonical_id": None, "corroboration_status": "authoritative",
             "extraction_method": "edgar"},
            {"entity_id": "ctgov:NCT04::COMMERCIAL_OFFERING|paxlovid", "source_id": "ctgov:NCT04",
             "domain": "clinical", "entity_type": "COMMERCIAL_OFFERING",
             "canonical_surface": "Paxlovid", "canonical_key": "COMMERCIAL_OFFERING|paxlovid",
             "canonical_id": None, "corroboration_status": "uncorroborated",
             "extraction_method": "curated"},
            {"entity_id": "ctgov:NCT04::CONDITION|covid-19", "source_id": "ctgov:NCT04",
             "domain": "clinical", "entity_type": "CONDITION",
             "canonical_surface": "COVID-19", "canonical_key": "CONDITION|covid-19",
             "canonical_id": None, "corroboration_status": "uncorroborated",
             "extraction_method": "curated"},
        ],
        "rel_rows": [
            {"rel_id": "edgar:PFE::REL::0", "source_id": "edgar:PFE", "domain": "financial",
             "predicate": "offers", "subject_id": "COMPANY|pfizer inc",
             "object_id": "COMMERCIAL_OFFERING|paxlovid", "extraction_class": "deterministic",
             "confidence": 0.99},
            {"rel_id": "ctgov:NCT04::REL::0", "source_id": "ctgov:NCT04", "domain": "clinical",
             "predicate": "treats", "subject_id": "COMMERCIAL_OFFERING|paxlovid",
             "object_id": "CONDITION|covid-19", "extraction_class": "curated",
             "confidence": 0.95},
        ],
        # --- GraphView form (from_graph_view): an UNKEYED orphan edge included ---
        "view_entities": [
            ("edgar:PFE::COMPANY|pfizer", "COMPANY", "Pfizer Inc.", "authoritative", "edgar"),
            ("shared::OFFERING|paxlovid", "COMMERCIAL_OFFERING", "Paxlovid", "uncorroborated", "curated"),
            ("ctgov:NCT04::CONDITION|covid", "CONDITION", "COVID-19", "uncorroborated", "curated"),
        ],
        "view_rels": [
            # two source docs both touch the shared offering (the bridge)
            ("edgar:PFE::r0", "edgar:PFE", "offers", "edgar:PFE::COMPANY|pfizer", "shared::OFFERING|paxlovid"),
            ("ctgov:NCT04::r0", "ctgov:NCT04", "treats", "shared::OFFERING|paxlovid", "ctgov:NCT04::CONDITION|covid"),
            # ORPHAN edge: source_doc_id None — belongs to no atom, must render only
            # when both endpoints are present nodes (the orphan-suppression seam).
            ("orphan::r0", None, "industry_peer", "edgar:PFE::COMPANY|pfizer", "shared::OFFERING|paxlovid"),
        ],
        # --- naive-join Graph form (stitch_two_hop / assemble_world) ---
        "financial": {
            "entities": [{"text": "Pfizer Inc.", "entity_type": "COMPANY"},
                         {"text": "Paxlovid", "entity_type": "COMMERCIAL_OFFERING"},
                         {"text": "Biologics", "entity_type": "COMMERCIAL_OFFERING"}],
            "relationships": [{"subject": "Pfizer Inc.", "predicate": "offers", "object": "Paxlovid"},
                              {"subject": "Pfizer Inc.", "predicate": "offers", "object": "Biologics"}],
        },
        "clinical": {
            "entities": [{"text": "Paxlovid", "entity_type": "COMMERCIAL_OFFERING"},
                         {"text": "COVID-19", "entity_type": "CONDITION"}],
            "relationships": [{"subject": "Paxlovid", "predicate": "treats", "object": "COVID-19"}],
        },
        # --- snapping fixture (masters + surfaces) ---
        "masters": [
            {"canonical_id": "company_master:0000078003", "master_type": "company_master",
             "canonical_surface": "Pfizer Inc.",
             "search_terms": ["Pfizer Inc.", "Pfizer", "PFE", "0000078003"],
             "corroboration_status": "authoritative"},
            {"canonical_id": "clinical_master:NCT04960202", "master_type": "clinical_master",
             "canonical_surface": "EPIC-HR Paxlovid Trial",
             "search_terms": ["EPIC-HR Paxlovid Trial", "NCT04960202", "Paxlovid"],
             "corroboration_status": "uncorroborated"},
        ],
        "surfaces": [
            {"surface": "Pfizer", "surface_type": "COMPANY", "bridge_key": "COMPANY|pfizer inc"},
            {"surface": "PFE", "surface_type": "COMPANY", "bridge_key": "COMPANY|pfizer inc"},
            {"surface": "Biologics", "surface_type": "COMMERCIAL_OFFERING", "bridge_key": None},  # generic → no snap
        ],
    },
    "tech": {
        "kind": "financial(NVDA)+research(arxiv) sharing CHIP|h100",
        "entity_rows": [
            {"entity_id": "edgar:NVDA::COMPANY|nvidia", "source_id": "edgar:NVDA",
             "domain": "financial", "entity_type": "COMPANY",
             "canonical_surface": "NVIDIA", "canonical_key": "COMPANY|nvidia",
             "canonical_id": None, "corroboration_status": "authoritative",
             "extraction_method": "edgar"},
            {"entity_id": "edgar:NVDA::CHIP|h100", "source_id": "edgar:NVDA",
             "domain": "financial", "entity_type": "CHIP",
             "canonical_surface": "H100", "canonical_key": "CHIP|h100",
             "canonical_id": None, "corroboration_status": "authoritative",
             "extraction_method": "edgar"},
            {"entity_id": "arxiv:2401::CHIP|h100", "source_id": "arxiv:2401",
             "domain": "research", "entity_type": "CHIP",
             "canonical_surface": "H100", "canonical_key": "CHIP|h100",
             "canonical_id": None, "corroboration_status": "uncorroborated",
             "extraction_method": "llm_derived:deepseek"},
            {"entity_id": "arxiv:2401::METHOD|transformer", "source_id": "arxiv:2401",
             "domain": "research", "entity_type": "METHOD",
             "canonical_surface": "transformer", "canonical_key": "METHOD|transformer",
             "canonical_id": None, "corroboration_status": "uncorroborated",
             "extraction_method": "llm_derived:deepseek"},
        ],
        "rel_rows": [
            {"rel_id": "edgar:NVDA::REL::0", "source_id": "edgar:NVDA", "domain": "financial",
             "predicate": "offers", "subject_id": "COMPANY|nvidia",
             "object_id": "CHIP|h100", "extraction_class": "deterministic", "confidence": 0.98},
            {"rel_id": "arxiv:2401::REL::0", "source_id": "arxiv:2401", "domain": "research",
             "predicate": "trains_on", "subject_id": "METHOD|transformer",
             "object_id": "CHIP|h100", "extraction_class": "stochastic", "confidence": 0.7},
            # a SECOND row asserting the SAME triple as edgar — exercises
            # edge-evidence aggregation (group, append, don't drop).
            {"rel_id": "edgar:NVDA::REL::1", "source_id": "edgar:NVDA", "domain": "financial",
             "predicate": "offers", "subject_id": "COMPANY|nvidia",
             "object_id": "CHIP|h100", "extraction_class": "deterministic", "confidence": 0.96},
        ],
        "view_entities": [
            ("edgar:NVDA::COMPANY|nvidia", "COMPANY", "NVIDIA", "authoritative", "edgar"),
            ("shared::CHIP|h100", "CHIP", "H100", "uncorroborated", "edgar"),
            ("arxiv:2401::METHOD|transformer", "METHOD", "transformer", "uncorroborated", "llm_derived:deepseek"),
        ],
        "view_rels": [
            ("edgar:NVDA::r0", "edgar:NVDA", "offers", "edgar:NVDA::COMPANY|nvidia", "shared::CHIP|h100"),
            ("arxiv:2401::r0", "arxiv:2401", "trains_on", "arxiv:2401::METHOD|transformer", "shared::CHIP|h100"),
            ("orphan::r0", None, "industry_peer", "edgar:NVDA::COMPANY|nvidia", "shared::CHIP|h100"),
        ],
        "financial": {
            "entities": [{"text": "NVIDIA", "entity_type": "COMPANY"},
                         {"text": "H100", "entity_type": "COMMERCIAL_OFFERING"}],
            "relationships": [{"subject": "NVIDIA", "predicate": "offers", "object": "H100"}],
        },
        "clinical": {
            "entities": [{"text": "H100", "entity_type": "COMMERCIAL_OFFERING"},
                         {"text": "Large Language Models", "entity_type": "CONDITION"}],
            "relationships": [{"subject": "H100", "predicate": "treats", "object": "Large Language Models"}],
        },
        "masters": [
            {"canonical_id": "company_master:0001045810", "master_type": "company_master",
             "canonical_surface": "NVIDIA Corporation",
             "search_terms": ["NVIDIA Corporation", "NVIDIA", "NVDA", "0001045810"],
             "corroboration_status": "authoritative"},
        ],
        "surfaces": [
            {"surface": "NVIDIA", "surface_type": "COMPANY", "bridge_key": "COMPANY|nvidia"},
            {"surface": "NVDA", "surface_type": "COMPANY", "bridge_key": "COMPANY|nvidia"},
            {"surface": "H100", "surface_type": "CHIP", "bridge_key": None},  # no chip master → no snap
        ],
    },
}


# ===========================================================================
# Seam exercises — each drives REAL loom code over a fixture and returns metrics.
# ===========================================================================

def seam_resolve_view_union(fx: dict) -> dict:
    """Membership (by_canonical_key) + resolve_view union + dedup + corroboration
    + edge-evidence aggregation."""
    from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view

    idx = AssemblyIndex.from_rows(fx["entity_rows"], fx["rel_rows"])
    sgids = sorted(idx.source_graphs)
    view = resolve_view(idx, sgids)
    stats = view["stats"]
    shared = sum(1 for n in view["nodes"] if n.get("shared"))
    corr = sum(1 for n in view["nodes"]
               if n.get("corroboration_status") in ("corroborated", "authoritative"))
    max_ev = max((e.get("evidence_count", 0) for e in view["edges"]), default=0)
    return {
        "source_graphs": len(idx.source_graphs),
        "bridge_keys": len(idx.by_canonical_key),
        "node_count": stats["node_count"],
        "edge_count": stats["edge_count"],
        "dedup_count": stats["dedup_count"],
        "stitched_count": stats["stitched_count"],
        "corroborated_count": stats["corroborated_count"],
        "shared_nodes": shared,
        "nodes_corr_or_auth": corr,
        "max_edge_evidence_count": max_ev,
    }


def seam_from_graph_view(fx: dict) -> dict:
    """from_graph_view partition + ORPHAN-SUPPRESSION render-guard."""
    from kgspin_interface.graph_store import Entity, GraphView, Relationship

    from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view

    ents = tuple(
        Entity(entity_id=eid, entity_type=et, name=nm,
               corroboration_status=cs, extraction_method=em)
        for (eid, et, nm, cs, em) in fx["view_entities"]
    )
    rels = tuple(
        Relationship(rel_id=rid, predicate=pred, subject_id=s, object_id=o,
                     source_doc_id=sdid)
        for (rid, sdid, pred, s, o) in fx["view_rels"]
    )
    view = GraphView(entities=ents, relationships=rels)
    idx = AssemblyIndex.from_graph_view(view)
    sgids = sorted(idx.source_graphs)
    resolved = resolve_view(idx, sgids)
    rendered_orphan = sum(1 for e in resolved["edges"] if e["edge_kind"] == "derived")
    return {
        "source_graphs": len(idx.source_graphs),
        "unkeyed_relationships": len(idx.unkeyed_relationships),
        "bridge_keys": len(idx.by_canonical_key),
        "node_count": resolved["stats"]["node_count"],
        "edge_count": resolved["stats"]["edge_count"],
        "dedup_count": resolved["stats"]["dedup_count"],
        "orphan_edges_rendered": rendered_orphan,
    }


def seam_stitch_two_hop(fx: dict) -> dict:
    """Cross-domain two-hop join + JoinGuard + near-misses."""
    from kgspin_loom.stitch.naive_join import (
        Graph,
        JoinGuard,
        JoinPolicy,
        join_statistics,
        near_misses,
        stitch_two_hop,
    )

    fin = Graph.from_dict(fx["financial"], "financial")
    clin = Graph.from_dict(fx["clinical"], "clinical")
    guard = JoinGuard.build(
        [fin, clin],
        policy=JoinPolicy(frequency_k=1,
                          frequency_guard_types=frozenset({"COMMERCIAL_OFFERING"})),
        frequency_sources=[fin],
    )
    # stitch vocabulary is caller-injected — this probe supplies an example
    # deployment's values as fixture data.
    paths = stitch_two_hop(fin, clin, guard=guard,
                           bridge_type="COMMERCIAL_OFFERING",
                           left_predicate="offers",
                           right_predicate="treats")
    nm = near_misses(fin, clin, bridge_type="COMMERCIAL_OFFERING",
                     right_predicate="treats")
    js = join_statistics(fin, clin, guard=guard)
    return {
        "stitched_paths": len(paths),
        "path_sample": paths[0].render() if paths else "",
        "near_misses": len(nm),
        "total_merges": js.total_merges,
        "blocked_merges": sum(len(v) for v in js.blocked_merges.values()),
        "generic_exclusions": len(guard.generic_exclusions),
    }


def seam_assemble_world(fx: dict) -> dict:
    """World-graph build + bounded BFS serialize + focus-narrowing / honest-empty."""
    from kgspin_loom.build.world_graph import (
        assemble_world,
        serialize_world,
        source_from_edge_list,
    )
    from kgspin_loom.stitch.naive_join import StitchSpec

    sources = [
        source_from_edge_list(fx["financial"], {"id": "fin-0", "lens": "financial",
                                                 "partition": "PARTITION-0",
                                                 "extraction_class": "deterministic"}),
        source_from_edge_list(fx["clinical"], {"id": "clin-0", "lens": "clinical",
                                                "extraction_class": "curated"}),
    ]
    world = assemble_world(
        sources,
        stitch_pair=("financial", "clinical"),
        # injected stitch vocabulary — probe fixture data
        stitch_spec=StitchSpec(
            bridge_type="COMMERCIAL_OFFERING", seed_type="COMPANY",
            target_type="CONDITION", left_predicate="offers",
            right_predicate="treats",
            frequency_guard_types=frozenset({"COMMERCIAL_OFFERING"}),
        ),
    )
    full = serialize_world(world)                         # no focus: full bounded
    empty = serialize_world(world, focus=[])              # honest-empty (orphan/focus)
    miss = serialize_world(world, focus=["__no_such_node__"])  # invalid seed → honest empty
    focused = serialize_world(world, focus=list(world.nodes)[:1], max_hops=2)
    return {
        "world_nodes": len(world.nodes),
        "world_edges": len(world.edges),
        "stitched_paths": len(world.stitched_paths),
        "near_misses": len(world.near_misses),
        "full_status": full["status"],
        "full_served_nodes": full["stats"]["served_nodes"],
        "empty_status": empty["status"],
        "invalid_focus_status": miss["status"],
        "focused_status": focused["status"],
    }


def seam_snap_corroborate(fx: dict) -> dict:
    """Snapping (candidate-gen → EXACT → attribute-flow) feeding the master-snap
    corroboration signal + ``same_as`` identity edges through resolve_view."""
    from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
    from kgspin_loom.snapping.candidates import InMemoryCandidateProvider
    from kgspin_loom.snapping.engine import SnappingEngine
    from kgspin_loom.snapping.models.resolution import MasterCandidate

    masters = [
        MasterCandidate(
            canonical_id=m["canonical_id"], master_type=m["master_type"],
            canonical_surface=m["canonical_surface"],
            exact_keys=[(t, "name") for t in m["search_terms"]],
            search_terms=m["search_terms"],
            corroboration_status=m["corroboration_status"],
        )
        for m in fx["masters"]
    ]
    engine = SnappingEngine(InMemoryCandidateProvider(masters))
    resolutions = engine.propose_many(fx["surfaces"])
    snapped = [r for r in resolutions if r.snapped]

    # Feed the master-snaps back into resolve_view via snapped_bridge_keys (BR-3):
    # the snap surfaces the master↔extraction bridge + the same_as identity edge.
    idx = AssemblyIndex.from_rows(fx["entity_rows"], fx["rel_rows"])
    for surf, res in zip(fx["surfaces"], resolutions):
        bkey = surf.get("bridge_key")
        if res.snapped and bkey and bkey in idx.key_meta:
            idx.snapped_bridge_keys[bkey] = {
                "canonical_id": res.canonical_id,
                "master_type": res.canonical_master_type,
                "snap_method": res.snap_method,
            }
    view = resolve_view(idx, sorted(idx.source_graphs))
    snap_edges = sum(1 for e in view["edges"] if e["edge_kind"] == "snap")
    master_snapped_nodes = sum(1 for n in view["nodes"]
                               if "master_snap" in (n.get("corroboration_signals") or []))
    return {
        "surfaces_proposed": len(resolutions),
        "snapped": len(snapped),
        "no_snap": len(resolutions) - len(snapped),
        "snap_methods": dict(Counter(r.snap_method for r in resolutions)),
        "snapped_bridge_keys": len(idx.snapped_bridge_keys),
        "same_as_edges_rendered": snap_edges,
        "master_snap_corroborated_nodes": master_snapped_nodes,
    }


SEAMS = OrderedDict([
    ("resolve_view_union", seam_resolve_view_union),
    ("from_graph_view", seam_from_graph_view),
    ("stitch_two_hop", seam_stitch_two_hop),
    ("assemble_world", seam_assemble_world),
    ("snap_corroborate", seam_snap_corroborate),
])


def run_one(seam: str, scenario: str, fn, fx: dict) -> dict:
    tracer = Tracer()
    err = None
    metrics: dict = {}
    t0 = time.time()
    sys.settrace(tracer)
    try:
        metrics = fn(fx)
    except Exception as exc:  # capture, don't abort the matrix
        err = f"{type(exc).__name__}: {exc}"
    finally:
        sys.settrace(None)
    wall = time.time() - t0

    fired = set(tracer.nodes)
    probes = {
        label: True
        for label, suffix in SEAM_PROBES.items()
        if any(n.endswith(suffix) or (suffix in n) for n in fired)
    }
    return {
        "seam": seam,
        "scenario": scenario,
        "scenario_kind": fx.get("kind", ""),
        "error": err,
        "metrics": metrics,
        "seam_probes": probes,
        "fired_nodes": sorted(tracer.nodes),
        "fired_node_count": len(tracer.nodes),
        "fired_edges": sorted(f"{a}|{b}" for (a, b) in tracer.edges),
        "fired_edge_count": len(tracer.edges),
        "wall_seconds": round(wall, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seams", default=",".join(SEAMS))
    ap.add_argument("--scenarios", default=",".join(FIXTURES))
    ap.add_argument("--out", default=str(HERE / "graph" / "trace_capture_all.json"))
    args = ap.parse_args()

    seams = [s.strip() for s in args.seams.split(",") if s.strip()]
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    runs = []
    for scenario in scenarios:
        fx = FIXTURES[scenario]
        for seam in seams:
            print(f"[RUN] {seam} x {scenario} ...", file=sys.stderr, flush=True)
            rec = run_one(seam, scenario, SEAMS[seam], fx)
            print(f"      nodes={rec['fired_node_count']} edges={rec['fired_edge_count']} "
                  f"probes={len(rec['seam_probes'])} wall={rec['wall_seconds']}s "
                  f"err={rec['error']}", file=sys.stderr, flush=True)
            runs.append(rec)

    out = {
        "_meta": {
            "task": "dynamic-trace validation (loom stitch/assemble/resolve/snap seams)",
            "ported_from": "kgspin-core docs/architecture/pipeline-dataflow-graph/ast_trace.py",
            "backend": "in-memory; ZERO network / ZERO model backend (no model calls)",
            "bright_line": "read-only sys.settrace; no production mutation; strict mode (no lenient flag).",
            "scenarios": {s: FIXTURES[s]["kind"] for s in scenarios},
            "seams": seams,
            "trace_roots": list(TRACE_ROOTS),
            "seam_probes": SEAM_PROBES,
        },
        "runs": runs,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    n_err = sum(1 for r in runs if r["error"])
    print(f"[OUT] {args.out} ({len(runs)} runs, {n_err} errors)", file=sys.stderr)
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
