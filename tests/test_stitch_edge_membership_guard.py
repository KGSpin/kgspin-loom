"""Extracted-edge node-membership guard.

The extracted-edge emission loop in :func:`resolve_view` (``assembly.py``) resolves each
relationship endpoint through ``_endpoint`` (entity_id / canonical-key → bridge key →
policy cluster representative) and now DROPS any edge whose (re-pointed) endpoint is not a
rendered node of this view — the SAME ``node_ids`` membership check the unkeyed (``:867``)
and snap (``:918``) loops already carry.

Why: on a multi-doc union an extracted edge whose endpoint lands on a bridge key that is
not a rendered node of the selected doc-set used to be emitted anyway, then silently
dropped at the client (``worldgraph_core.js:391``). The guard makes the emitted edge set
match what the client renders — client-parity by construction, so ``stats.edge_count`` is
honest (matching the already-honest unkeyed/snap loops).

  * Case A — dangling extracted edge (endpoint not in the node set) → NOT emitted.
  * Case B — collapsed endpoint (raw bridge key folds via the cluster map onto a rendered
    representative) → STILL emitted, endpoint == representative id. The load-bearing
    assertion: this is the only case that could regress into dropping a GOOD edge.
  * Case C — the unkeyed (``:867``) and snap (``:918``) loops are unchanged.
  * ``edge_count`` parity — ``stats.edge_count`` equals the emitted/rendered edge count
    and every emitted endpoint is in the node set (the "dropped rels" symptom, measured).
"""

from __future__ import annotations

from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.merge_policy import MergePolicy, MergeTier

MASTER_SNAP = "master_snap"
EXACT_TICKER = "exact:ticker"

NV, H100, A100 = "COMPANY|nvidia", "CHIP|h100", "CHIP|a100"


# ── fixture builders (mirror test_edge_evidence_aggregation) ───────────────────
def _ent(sgid: str, ckey: str, *, canonical_id=None, master_type=None) -> dict:
    etype, surface = ckey.split("|", 1)
    return {
        "entity_id": f"{sgid}::{ckey}", "source_id": sgid, "domain": "",
        "entity_type": etype.upper(), "canonical_surface": surface,
        "canonical_key": ckey, "canonical_id": canonical_id,
        "master_type": master_type, "corroboration_status": None,
    }


def _rel(rid: str, sgid: str, subj: str, pred: str, obj: str,
         xclass: str = "extracted", conf=None) -> dict:
    return {
        "rel_id": rid, "source_id": sgid, "domain": "",
        "predicate": pred, "subject_id": subj, "object_id": obj,
        "extraction_class": xclass, "confidence": conf,
    }


def _extracted(view: dict) -> list[dict]:
    return [e for e in view["edges"] if e["edge_kind"] == "extracted"]


def _admit_master_snap() -> MergePolicy:
    """A policy admitting the master_snap signal up to BALANCED (folds a snapped
    surface onto its master), mirroring test_merge_policy_clustering._admit."""
    return MergePolicy(
        tier=MergeTier.BALANCED,
        tier_signals={t: frozenset({MASTER_SNAP}) for t in MergeTier},
    )


# ── Case A — dangling extracted edge dropped AT THE SOURCE ─────────────────────
def test_dangling_extracted_edge_not_emitted():
    """An extracted edge whose (re-pointed) object endpoint is NOT a rendered node of
    the selected source-graph is dropped at the source — never emitted (was: emitted,
    then client-dropped). NVIDIA is a registered node; H100 is not (no entity row), so
    the NVIDIA→offers→H100 edge dangles and must be suppressed."""
    ents = [_ent("g1", NV)]                       # only NVIDIA is a rendered node
    rels = [_rel("g1::r0", "g1", NV, "offers", H100)]   # H100 has no entity → not a node
    view = resolve_view(AssemblyIndex.from_rows(ents, rels), ["g1"])

    node_ids = {n["id"] for n in view["nodes"]}
    assert H100 not in node_ids                   # the endpoint is genuinely un-rendered
    assert _extracted(view) == []                 # dangling edge dropped at the source


def test_guard_drops_only_the_dangler_not_the_valid_sibling():
    """The guard is a filter, not a kill-switch: in a view with one valid extracted edge
    (both endpoints rendered) and one dangling extracted edge (object un-rendered), the
    valid edge survives and only the dangler is dropped."""
    ents = [_ent("g1", NV), _ent("g1", A100)]     # NVIDIA + A100 are nodes; H100 is not
    rels = [
        _rel("g1::r0", "g1", NV, "offers", A100),   # valid — both endpoints rendered
        _rel("g1::r1", "g1", NV, "offers", H100),   # dangling — H100 not a node
    ]
    view = resolve_view(AssemblyIndex.from_rows(ents, rels), ["g1"])

    extracted = _extracted(view)
    assert len(extracted) == 1
    assert extracted[0]["from"] == NV and extracted[0]["to"] == A100


# ── Case B — collapsed endpoint STILL emitted (STANDALONE, load-bearing) ───────
def _snapped_index() -> AssemblyIndex:
    """A COMPANY master (NVDA) + a RESEARCH_LAB surface that snapped onto it, plus an
    extracted RESEARCH_LAB|nvidia→develops→CHIP|h100 edge. With a master_snap policy the
    surface folds onto NVDA, so the edge's subject must re-point to the master node."""
    ents = [
        _ent("edgar:NVDA", NV, canonical_id="NVDA", master_type="company_master"),
        _ent("arxiv:1", "RESEARCH_LAB|nvidia"),
        _ent("arxiv:1", H100),
    ]
    rels = [_rel("r1", "arxiv:1", "RESEARCH_LAB|nvidia", "develops", H100)]
    idx = AssemblyIndex.from_rows(ents, rels)
    idx.snapped_bridge_keys["RESEARCH_LAB|nvidia"] = {
        "canonical_id": "NVDA", "master_type": "company_master",
        "snap_method": "exact:name", "snap_confidence": 0.95,
    }
    return idx


def test_collapsed_endpoint_edge_still_emitted():
    """The ONLY case that could regress into dropping a GOOD edge: an extracted edge whose
    raw endpoint (RESEARCH_LAB|nvidia) COLLAPSES via the cluster map onto a rendered
    representative (the master NVDA). The guard checks the POST-cluster endpoint, so the
    edge survives with ``from`` == the representative id — it is NOT dropped as a dangler."""
    view = resolve_view(_snapped_index(), ["edgar:NVDA", "arxiv:1"],
                        merge_policy=_admit_master_snap())

    node_ids = {n["id"] for n in view["nodes"]}
    assert "NVDA" in node_ids
    assert "RESEARCH_LAB|nvidia" not in node_ids            # folded into the master

    develops = [e for e in _extracted(view) if e["predicate"] == "develops"]
    assert len(develops) == 1
    edge = develops[0]
    assert edge["from"] == "NVDA"                           # endpoint == representative id
    assert edge["to"] == H100
    # the absorbed surface never appears as a live endpoint — the re-point happened, and
    # the re-pointed edge passed the membership guard (not dropped).
    assert not any(e["from"] == "RESEARCH_LAB|nvidia" for e in view["edges"])


# ── Case C — the unkeyed (:867) and snap (:918) loops are unchanged ────────────
def test_unkeyed_and_snap_loops_unchanged():
    """The membership guard was added ONLY to the extracted-edge loop. The unkeyed loop
    still emits a derived edge between two rendered nodes AND still drops one to an
    un-rendered node; the snap loop still emits the same_as identity edge. Behaviour of
    both loops is unchanged."""
    ents = [_ent("g1", NV), _ent("g1", A100)]
    rels = [_rel("g1::r0", "g1", NV, "offers", A100)]
    idx = AssemblyIndex.from_rows(ents, rels)
    # an unkeyed edge between two rendered nodes → still emitted (derived, :867)
    idx.unkeyed_relationships["u0"] = {
        "rel_id": "u0", "source_id": "", "domain": "", "predicate": "peer_of",
        "subject_id": NV, "object_id": A100, "extraction_class": "", "confidence": None,
    }
    # an unkeyed edge to an un-rendered node → still dropped (unchanged, :867)
    idx.unkeyed_relationships["u1"] = {
        "rel_id": "u1", "source_id": "", "domain": "", "predicate": "peer_of",
        "subject_id": NV, "object_id": H100, "extraction_class": "", "confidence": None,
    }
    view = resolve_view(idx, ["g1"])

    derived = [e for e in view["edges"] if e["edge_kind"] == "derived"]
    assert len(derived) == 1
    assert derived[0]["from"] == NV and derived[0]["to"] == A100   # rendered pair kept
    assert not any(e["to"] == H100 for e in view["edges"])          # dangling unkeyed dropped


def test_snap_same_as_edge_unchanged():
    """The snap loop (:918) still joins a snapped surface to its master with a same_as
    identity edge when both endpoints are rendered — unchanged by the extracted-loop guard.
    (Default policy: surfaces stay separate, so both bkey and master are rendered nodes.)"""
    view = resolve_view(_snapped_index(), ["edgar:NVDA", "arxiv:1"])
    node_ids = {n["id"] for n in view["nodes"]}
    assert "NVDA" in node_ids and "RESEARCH_LAB|nvidia" in node_ids  # not merged by default

    snap = [e for e in view["edges"] if e["edge_kind"] == "snap"]
    assert len(snap) == 1
    assert snap[0]["predicate"] == "same_as"
    assert snap[0]["from"] == "RESEARCH_LAB|nvidia" and snap[0]["to"] == "NVDA"


# ── edge_count parity — honest count / client-parity by construction ──
def test_edge_count_parity_excludes_danglers():
    """``stats.edge_count`` equals the emitted edge count AND every emitted endpoint is a
    rendered node — the emitted edge set is client-parity by construction. The dangling
    extracted edge is not counted, so the count directly measures the "dropped rels"
    symptom honestly (matching the already-honest unkeyed/snap loops)."""
    ents = [_ent("g1", NV), _ent("g1", A100)]
    rels = [
        _rel("g1::r0", "g1", NV, "offers", A100),   # valid
        _rel("g1::r1", "g1", NV, "offers", H100),   # dangling — dropped, not counted
    ]
    view = resolve_view(AssemblyIndex.from_rows(ents, rels), ["g1"])

    node_ids = {n["id"] for n in view["nodes"]}
    # every emitted edge is fully node-closed (no endpoint outside the rendered set)
    for e in view["edges"]:
        assert e["from"] in node_ids and e["to"] in node_ids
    # the honest count: edge_count == emitted edges == exactly the one non-dangling edge
    assert view["stats"]["edge_count"] == len(view["edges"]) == 1
