"""Investigation-worthiness scorer.

Deterministic, measurable, no LLM. These signal weights rank WHY an edge needs
outside corroboration; they are NOT probabilities. ``stochastic_only`` dominates
by design — an uncorroborated LLM-only claim is exactly what news investigation
is for, regardless of how connected its endpoints are (degree is only the floor).

Ported from an internal prototype without behaviour change; it
operates over loom's :class:`World` (same ``nodes`` / ``edges`` / ``adjacency``
/ ``near_misses`` / ``join_guard`` shape).
"""

from __future__ import annotations

from kgspin_loom.build.world_graph import VERIFIED_CLASSES, World
from kgspin_loom.stitch.naive_join import key_normalize

SCORER_SIGNAL_WEIGHTS = {
    "stochastic_only": 4.0,  # stochastic class with no verified edge on the same node pair
    "single_source": 2.0,    # a single document/source backs the claim
    "weak_join": 2.0,        # crosses a seam admitted on earned casing only (no gazetteer)
    "near_miss": 1.0,        # endpoint sits next to a join the guard refused
}

_SIGNAL_PHRASES = {
    "stochastic_only": "stochastic-only (no corroborating verified edge on this node pair)",
    "single_source": "single-source (one document backs it)",
    "weak_join": "weak join (seam admitted on earned casing only, no gazetteer provenance)",
    "near_miss": "near-miss adjacent (the guard refused an almost-join here)",
}


def _pair_key(edge: dict) -> tuple[str, str]:
    return tuple(sorted((edge["from"], edge["to"])))  # type: ignore[return-value]


def _build_pair_indexes(world: World) -> tuple[dict, dict]:
    pair_classes: dict[tuple[str, str], set[str]] = {}
    pair_sources: dict[tuple[str, str], set[str]] = {}
    for e in world.edges.values():
        key = _pair_key(e)
        pair_classes.setdefault(key, set()).add(e["extraction_class"])
        pair_sources.setdefault(key, set()).add(e.get("source_id", ""))
    return pair_classes, pair_sources


def _near_miss_surfaces(world: World) -> set[str]:
    # near_misses surfaces are emitted in the FOLDED key space —
    # key_normalize keeps this set in that same space (idempotent on
    # already-folded surfaces).
    out: set[str] = set()
    for m in world.near_misses:
        for surf in (getattr(m, "right_surface", ""), getattr(m, "candidate_left_surface", "")):
            if surf:
                out.add(key_normalize(surf))
    return out


def score_edge(world: World, edge: dict, *, pair_classes: dict, pair_sources: dict,
               near_surfaces: set[str]) -> dict:
    """Deterministic investigation-worthiness for one edge.

    Returns ``{edge_id, score, signals, reason}``. A zero score means the edge
    is corroborated backbone — nothing to investigate.
    """
    key = _pair_key(edge)
    signals: dict[str, bool] = {}

    corroborated = bool(pair_classes.get(key, set()) & VERIFIED_CLASSES)
    signals["stochastic_only"] = edge["extraction_class"] == "stochastic" and not corroborated

    distinct_docs = {r.get("doc_id", "") for r in edge.get("doc_refs", [])} - {""}
    signals["single_source"] = len(distinct_docs) <= 1 and len(pair_sources.get(key, set())) <= 1

    # JoinGuard.allowlist and near_misses are built in the FOLDED key space
    # (naive_join.key_normalize) — node labels must be folded the same way, or
    # a plural-labeled node spuriously fires weak_join and never fires
    # near_miss.
    allowlist = world.join_guard.allowlist if world.join_guard else frozenset()
    weak = False
    near = False
    for nid in (edge["from"], edge["to"]):
        node = world.nodes.get(nid)
        if node is None:
            continue
        norm = key_normalize(node["label"])
        if len(node["domains"]) > 1 and norm not in allowlist:
            weak = True
        if norm in near_surfaces:
            near = True
    signals["weak_join"] = weak
    signals["near_miss"] = near

    score = sum(SCORER_SIGNAL_WEIGHTS[s] for s, fired in signals.items() if fired)
    fired = [_SIGNAL_PHRASES[s] for s, on in signals.items() if on]
    reason = " + ".join(fired) if fired else "no investigation signals (corroborated multi-source backbone)"
    return {"edge_id": edge["id"], "score": score, "signals": signals, "reason": reason}


def investigation_candidates(world: World,
                             lenses: tuple[str, ...] | None = None) -> list[dict]:
    """All lens edges scored and ranked for investigation.

    ``lenses`` restricts scoring to those lenses; ``None`` (the default) scores
    **every lens present in the World** — data-driven, no hard-coded domain
    vocabulary. Order: score desc, then degree desc (degree is the
    FLOOR — it only breaks ties, never creates worthiness), then edge id.
    """
    pair_classes, pair_sources = _build_pair_indexes(world)
    near_surfaces = _near_miss_surfaces(world)
    scored = []
    for e in world.edges.values():
        if lenses is not None and e["domain"] not in lenses:
            continue
        s = score_edge(world, e, pair_classes=pair_classes, pair_sources=pair_sources,
                       near_surfaces=near_surfaces)
        degree = min(len(world.adjacency.get(e["from"], ())), len(world.adjacency.get(e["to"], ())))
        s.update({
            "from": e["from"], "to": e["to"], "predicate": e["predicate"], "domain": e["domain"],
            "extraction_class": e["extraction_class"], "degree_floor": degree,
        })
        scored.append(s)
    scored.sort(key=lambda s: (-s["score"], -s["degree_floor"], s["edge_id"]))
    return scored
