"""One retrieval "document" per world-graph NODE (ported from an internal prototype).

A node's profile is its
surface label (tripled, so a name match outranks a one-token brush), its type,
its domains, the predicates + counterpart labels of its incident edges, and any
evidence snippets. This profile text is what BOTH the legacy in-memory BM25 and
the SurrealDB BM25/vector engines index — so the engine-parity comparison is
apples-to-apples (same documents, different engines).
"""

from __future__ import annotations

from kgspin_loom.build.world_graph import World

_SNIPPET_CHARS = 360
_MAX_EVIDENCE_PER_NODE = 4


def build_node_profiles(world: World) -> list[dict]:
    """Return ``[{node_id, label, node_type, domains, profile, evidence}]`` per node.

    Deterministic: nodes in sorted id order; profile token order is stable.
    """
    out: list[dict] = []
    for nid in sorted(world.nodes):
        node = world.nodes[nid]
        profile: list[str] = [node["label"]] * 3 + [node["node_type"].replace("_", " ")]
        profile.extend(sorted(node["domains"]))
        evidence: list[dict] = []
        for eid in sorted(world.adjacency.get(nid, ())):
            edge = world.edges[eid]
            other = edge["to"] if edge["from"] == nid else edge["from"]
            profile.append(edge["predicate"].replace("_", " "))
            profile.append(world.nodes[other]["label"])
            s_label = world.nodes[edge["from"]]["label"]
            o_label = world.nodes[edge["to"]]["label"]
            for ref in edge["doc_refs"]:
                snippet = (ref.get("evidence_text") or "").strip()[:_SNIPPET_CHARS]
                if ref.get("doc_id"):
                    profile.append(ref["doc_id"])
                if not snippet:
                    continue
                profile.append(snippet)
                if len(evidence) < _MAX_EVIDENCE_PER_NODE:
                    evidence.append({
                        "edge_id": eid, "doc_id": ref.get("doc_id", ""),
                        "snippet": snippet,
                        "statement": f"{s_label} —{edge['predicate']}→ {o_label}",
                        "domain": edge["domain"],
                    })
                break
        out.append({
            "node_id": nid,
            "label": node["label"],
            "node_type": node["node_type"],
            "domains": sorted(node["domains"]),
            "profile": " ".join(profile),
            "evidence": evidence,
        })
    return out
