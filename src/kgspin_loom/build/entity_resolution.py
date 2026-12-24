"""Conservative entity resolution / canonicalization.

Folds duplicate World nodes that resolve to the SAME canonical master onto one
logical node — e.g. five surface variants of NVIDIA ("NVIDIA Corporation",
"NVDA", the CIK, a strong alias …) collapse to one node carrying the master's
``canonical_id`` and a ``merge_lineage`` of EVERY merged source node id.

The discipline is REUSED, not reinvented:
the merge decision is delegated to the existing
:class:`~kgspin_loom.snapping.engine.SnappingEngine` running its DEFAULT
**conservative Tier-0 EXACT** policy. Two surfaces merge only when each snaps to
the *same* canonical master on an exact identity key (ticker / CIK / NCT /
canonical name / authoritative strong alias). A generic term, a soundalike
("Apple Inc" vs "Apple Corps"), or an ambiguous-identity collision NEVER merges —
the structural false-bridge guarantee of the EXACT matcher. Aggressive/fuzzy
merging is not implemented; it would be gated on a measured precision lift.

Two public surfaces:

* :func:`canonicalize_world` — the in-place World transform. Auditable + reversible:
  every merged node records ``canonical_id`` + ``merge_lineage`` (all source ids);
  no provenance is dropped (edge ``doc_refs`` are unioned, node ``domains`` merged).
* :func:`pairwise_merge_precision` — the evaluation harness. Pairwise merge
  precision/recall on a curated held-out sample of AMBIGUOUS entity pairs, with a
  95% Wilson CI and the explicit false-merge list. The acceptance gate is
  **precision ≥ 0.98** (node-count-drop alone is insufficient — a drop can be
  false merges).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations

from kgspin_loom.build.world_graph import World, _edge_id
from kgspin_loom.relation_direction import canonical_endpoints
from kgspin_loom.snapping.audit import wilson_interval
from kgspin_loom.snapping.engine import SnappingEngine


# ── World canonicalization ────────────────────────────────────────────────────
@dataclass
class MergeRecord:
    """One canonical node and the source node ids folded onto it (reversible)."""

    canonical_node_id: str
    canonical_id: str
    canonical_master_type: str | None
    merged_node_ids: list[str]

    @property
    def fold(self) -> int:
        return len(self.merged_node_ids)


@dataclass
class CanonicalizationReport:
    """What :func:`canonicalize_world` did — for reporting."""

    nodes_before: int
    nodes_after: int
    edges_before: int
    edges_after: int
    snapped_nodes: int
    merges: list[MergeRecord] = field(default_factory=list)

    @property
    def merged_away(self) -> int:
        """How many nodes the canonicalization removed (folds with fold ≥ 2)."""
        return self.nodes_before - self.nodes_after

    @property
    def multi_source_merges(self) -> list[MergeRecord]:
        return [m for m in self.merges if m.fold >= 2]

    def as_dict(self) -> dict:
        return {
            "nodes_before": self.nodes_before,
            "nodes_after": self.nodes_after,
            "edges_before": self.edges_before,
            "edges_after": self.edges_after,
            "snapped_nodes": self.snapped_nodes,
            "merged_away": self.merged_away,
            "merges": [
                {"canonical_node_id": m.canonical_node_id, "canonical_id": m.canonical_id,
                 "master_type": m.canonical_master_type, "fold": m.fold,
                 "merge_lineage": m.merged_node_ids}
                for m in self.merges
            ],
        }


def canonicalize_world(
    world: World, engine: SnappingEngine, *, surface_types: set[str] | None = None
) -> CanonicalizationReport:
    """Fold duplicate nodes onto their canonical master, IN PLACE. Reversible.

    For each node, the snapping engine proposes a resolution from the node's
    surface (label) and type. Nodes that snap to the same ``canonical_id`` are
    merged into one canonical node (id = the master's ``canonical_id``) carrying
    ``canonical_id`` + ``merge_lineage`` (all source node ids). Nodes that do not
    snap keep their own id untouched (conservative: never merged on surface alone).

    ``surface_types`` (optional) restricts canonicalization to those node types;
    others pass through unchanged.
    """
    nodes_before = len(world.nodes)
    edges_before = len(world.edges)

    # 1. propose a snap per node → build the old-id → new-id remap.
    remap: dict[str, str] = {}
    lineage: dict[str, list[str]] = defaultdict(list)
    master_of: dict[str, tuple[str | None, str | None]] = {}  # new_id -> (master_type, canonical_surface)
    snapped_nodes = 0
    for nid, node in world.nodes.items():
        ntype = node["node_type"]
        if surface_types is not None and ntype not in surface_types:
            remap[nid] = nid
            continue
        res = engine.propose(node["label"], surface_type=ntype)
        if res.snapped and res.canonical_id:
            snapped_nodes += 1
            new_id = res.canonical_id
            remap[nid] = new_id
            # a node an earlier pass folded stands for every source node it already holds
            lineage[new_id].extend(node.get("merge_lineage") or [nid])
            master_of[new_id] = (res.canonical_master_type, res.canonical_surface)
        else:
            remap[nid] = nid

    # 2. rebuild the node set under the remapped ids (union domains / partition_counts).
    new_nodes: dict[str, dict] = {}
    for old_id, node in world.nodes.items():
        new_id = remap[old_id]
        n = new_nodes.get(new_id)
        if n is None:
            n = dict(node)
            n["id"] = new_id
            n["domains"] = set(node["domains"])
            n["merge_lineage"] = list(node.get("merge_lineage") or [])
            if "partition_counts" in node:
                n["partition_counts"] = dict(node["partition_counts"])
            new_nodes[new_id] = n
        else:
            n["domains"].update(node["domains"])
            if len(node["label"]) > len(n["label"]):
                n["label"] = node["label"]
            for part, count in (node.get("partition_counts") or {}).items():
                counts = n.setdefault("partition_counts", {})
                counts[part] = counts.get(part, 0) + count

    # 3. stamp canonical_id + merge_lineage (ALL source ids) on the merged nodes.
    merges: list[MergeRecord] = []
    for new_id, members in lineage.items():
        n = new_nodes[new_id]
        master_type, canonical_surface = master_of[new_id]
        members_sorted = sorted(set(members))
        n["canonical_id"] = new_id
        n["merge_lineage"] = members_sorted
        if master_type:
            n["master_type"] = master_type
        if canonical_surface:
            n["label"] = canonical_surface
        merges.append(MergeRecord(
            canonical_node_id=new_id, canonical_id=new_id,
            canonical_master_type=master_type, merged_node_ids=members_sorted,
        ))

    # 4. rebuild edges with remapped endpoints; drop self-loops; union doc_refs.
    new_edges: dict[str, dict] = {}
    new_adjacency: dict[str, set[str]] = defaultdict(set)
    for e in world.edges.values():
        frm = remap.get(e["from"], e["from"])
        to = remap.get(e["to"], e["to"])
        if frm == to:
            continue  # a relationship that collapses onto one node after the merge
        # A remapped UNDIRECTED edge re-sorts onto its canonical
        # pair, so two orders that meet at the merged masters stay ONE edge.
        frm, to, _ = canonical_endpoints(e, frm, to)
        new_eid = _edge_id(e["domain"], e["source_id"], frm, e["predicate"], to)
        ne = new_edges.get(new_eid)
        if ne is None:
            ne = dict(e)
            ne["id"] = new_eid
            ne["from"] = frm
            ne["to"] = to
            ne["doc_refs"] = list(e["doc_refs"])
            new_edges[new_eid] = ne
            new_adjacency[frm].add(new_eid)
            new_adjacency[to].add(new_eid)
        else:
            for ref in e["doc_refs"]:
                if ref not in ne["doc_refs"]:
                    ne["doc_refs"].append(ref)

    world.nodes = new_nodes
    world.edges = new_edges
    world.adjacency = {k: set(v) for k, v in new_adjacency.items()}

    return CanonicalizationReport(
        nodes_before=nodes_before, nodes_after=len(new_nodes),
        edges_before=edges_before, edges_after=len(new_edges),
        snapped_nodes=snapped_nodes,
        merges=sorted(merges, key=lambda m: (-m.fold, m.canonical_node_id)),
    )


# ── pairwise merge-precision evaluation ────────────────────────────────────────
@dataclass
class PairwiseMergeAudit:
    """Pairwise merge precision/recall on a curated ambiguous-pair sample.

    Precision is the headline gate (≥0.98): of the pairs the system MERGED, what
    fraction truly should merge. ``false_merges`` lists every precision miss by
    name so a catastrophic false-merge (Apple Inc / Apple Corps) is never hidden
    behind an aggregate.
    """

    n_pairs: int
    positives: int               # gold should_merge == True
    negatives: int               # gold should_merge == False
    predicted_merges: int        # pairs the system merged
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    ci_low: float | None
    ci_high: float | None
    false_merges: list[tuple[str, str]] = field(default_factory=list)
    missed_merges: list[tuple[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "n_pairs": self.n_pairs, "positives": self.positives, "negatives": self.negatives,
            "predicted_merges": self.predicted_merges,
            "true_positives": self.true_positives, "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": self.precision, "recall": self.recall,
            "precision_ci95": [self.ci_low, self.ci_high],
            "false_merges": self.false_merges, "missed_merges": self.missed_merges,
        }


def _predicts_merge(engine: SnappingEngine, a: str, a_type: str, b: str, b_type: str) -> bool:
    """The system MERGES a pair iff both surfaces snap to the same canonical master."""
    ra = engine.propose(a, surface_type=a_type)
    rb = engine.propose(b, surface_type=b_type)
    return bool(ra.snapped and rb.snapped and ra.canonical_id == rb.canonical_id)


def pairwise_merge_precision(
    engine: SnappingEngine, pairs: list[dict]
) -> PairwiseMergeAudit:
    """Score the engine's merge decisions over labeled pairs (evaluation harness).

    Each pair: ``{a, b, should_merge, a_type?, b_type?}``. A pair is a *predicted
    merge* when both surfaces snap to the same canonical master. Precision =
    TP/(TP+FP) over predicted merges, with a 95% Wilson CI; recall = TP/(TP+FN).
    """
    tp = fp = fn = 0
    false_merges: list[tuple[str, str]] = []
    missed: list[tuple[str, str]] = []
    positives = sum(1 for p in pairs if p["should_merge"])
    for p in pairs:
        predicted = _predicts_merge(
            engine, p["a"], p.get("a_type", ""), p["b"], p.get("b_type", "")
        )
        should = bool(p["should_merge"])
        if predicted and should:
            tp += 1
        elif predicted and not should:
            fp += 1
            false_merges.append((p["a"], p["b"]))
        elif (not predicted) and should:
            fn += 1
            missed.append((p["a"], p["b"]))
    predicted_merges = tp + fp
    precision = round(tp / predicted_merges, 4) if predicted_merges else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) else None
    ci_low = ci_high = None
    if predicted_merges:
        ci_low, ci_high = wilson_interval(tp, predicted_merges)
    return PairwiseMergeAudit(
        n_pairs=len(pairs), positives=positives, negatives=len(pairs) - positives,
        predicted_merges=predicted_merges, true_positives=tp,
        false_positives=fp, false_negatives=fn,
        precision=precision, recall=recall, ci_low=ci_low, ci_high=ci_high,
        false_merges=false_merges, missed_merges=missed,
    )


def build_pairs_from_groups(groups: list[dict]) -> list[dict]:
    """Generate labeled ambiguous pairs from curated entity groups (deterministic).

    Each group: ``{canonical_id, surface_type, merge_surfaces, distractors}``.
    Pairs generated:

    * **positive** — every pair WITHIN a group's ``merge_surfaces`` (should merge).
    * **negative (soundalike)** — each merge surface × each in-group ``distractor``
      (a near-name that must NOT merge — the Apple Inc / Apple Corps trap).
    * **negative (cross-group)** — the lead surface of every group pair (distinct
      entities must not merge).

    Order-stable so the audit sample is reproducible.
    """
    pairs: list[dict] = []
    for g in groups:
        st = g.get("surface_type", "")
        surfaces = g["merge_surfaces"]
        for a, b in combinations(surfaces, 2):
            pairs.append({"a": a, "b": b, "a_type": st, "b_type": st, "should_merge": True})
        for s in surfaces:
            for d in g.get("distractors", []):
                pairs.append({"a": s, "b": d, "a_type": st, "b_type": st, "should_merge": False})
    for ga, gb in combinations(groups, 2):
        if ga["merge_surfaces"] and gb["merge_surfaces"]:
            pairs.append({
                "a": ga["merge_surfaces"][0], "a_type": ga.get("surface_type", ""),
                "b": gb["merge_surfaces"][0], "b_type": gb.get("surface_type", ""),
                "should_merge": False,
            })
    return pairs
