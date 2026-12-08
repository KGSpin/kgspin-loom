"""Surface-complete resolve + type-scoped all-ent dedup (per-node document membership).

Covers:

  * **surface-complete resolve_view.** A relationship-LESS (orphan) entity,
    discovered via the per-node document-membership SET rather than only
    as a relationship endpoint, SURVIVES resolve; a multi-doc union renders EVERY
    contributed company and the shared canonical connects the union into one component.
  * **type-scoped non-master normalized-exact dedup.** Master-less nodes fold by an
    equivalence-class union on the IDENTICAL ``(type, normalized-surface)`` key, admitted
    at PERMISSIVE tiers only (STRICT excludes it); type-scope keeps ``apple``-COMPANY and
    ``apple``-OFFERING distinct; the cluster-size tripwire fires TELEMETRY (never a
    default refuse); the opt-in decline dial can leave an oversized class un-merged.
  * **evidence-completeness.** A merged node exposes EVERY contributing surface's
    span: asserted span-count == cluster members, NO span dropped on collapse.
  * **render-time-collapse + tier monotonicity.** ``cluster_view_by_policy`` returns
    a representative map and NEVER rewrites the store; the new non-master rung does not
    WORSEN tier monotonicity on a non-vacuous multi-doc union.

loom stays DOMAIN-BLIND: the TESTS inject every class, signal kind, and tier — no
stop-words, no fuzzy-in-union, no domain content in the engine.
"""

from __future__ import annotations

import copy

from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.merge_policy import (
    NONMASTER_CLUSTER_TRIPWIRE,
    SIGNAL_NONMASTER_EXACT,
    MergePolicy,
    MergeTier,
    cluster_view_by_policy,
)

from gog_fakes import build_store

MASTER_SNAP = "master_snap"
EXACT_TICKER = "exact:ticker"


# ── policy builders (the caller's domain wiring, injected by the test) ────────────
def _nonmaster_policy(tier=MergeTier.BALANCED, *, decline_over=None, tripwire=None):
    """A policy that admits the non-master normalized-exact rung at BALANCED/AGGRESSIVE
    and EXCLUDES it at STRICT (STRICT's slot is empty)."""
    kw = {}
    if decline_over is not None:
        kw["nonmaster_decline_over"] = decline_over
    if tripwire is not None:
        kw["nonmaster_cluster_tripwire"] = tripwire
    return MergePolicy(
        tier=tier,
        tier_signals={
            MergeTier.STRICT: frozenset(),
            MergeTier.BALANCED: frozenset({SIGNAL_NONMASTER_EXACT}),
            MergeTier.AGGRESSIVE: frozenset({SIGNAL_NONMASTER_EXACT}),
        },
        **kw,
    )


def _rows(*ents_and_rels):
    """Split the interleaved (ent_rows, rel_rows) spec passed to from_rows."""
    ent_rows, rel_rows = ents_and_rels
    return AssemblyIndex.from_rows(ent_rows, rel_rows)


def _ent(eid, sgid, etype, surface, ckey, **extra):
    row = {
        "entity_id": eid, "source_id": sgid, "domain": "",
        "entity_type": etype, "canonical_surface": surface, "canonical_key": ckey,
        "canonical_id": None, "master_type": None,
    }
    row.update(extra)
    return row


# ══════════════════════════════════════════════════════════════════════════════════
# surface-complete resolve_view (the Intel-vanishes coverage hole)
# ══════════════════════════════════════════════════════════════════════════════════
def test_relationship_less_entity_survives_resolve():
    # A document whose ONLY content is a relationship-LESS company. Before L1 it was
    # discovered ONLY as a rel endpoint and so vanished; membership now surfaces it.
    store = build_store({
        "edgar:INTC": {
            "entities": [{"type": "COMPANY", "surface": "Intel"},
                         {"type": "CHIP", "surface": "Xeon"}],
            "rels": [("Intel", "offers", "Xeon", "Intel offers the Xeon.")],
        },
        "edgar:GMAB": {  # a lone orphan company — no relationships at all
            "entities": [{"type": "COMPANY", "surface": "Genmab"}],
            "rels": [],
        },
    })
    idx = AssemblyIndex.from_store(store)
    view = resolve_view(idx, ["edgar:INTC", "edgar:GMAB"])
    ids = {n["id"] for n in view["nodes"]}
    assert "COMPANY|genmab" in ids  # the orphan SURVIVES (the coverage hole)
    genmab = next(n for n in view["nodes"] if n["id"] == "COMPANY|genmab")
    # The orphan carries its doc-id membership SET on the payload.
    assert genmab["source_graph_ids"] == ["edgar:GMAB"]
    # Single-surface — the orphan renders EXACTLY ONCE.
    assert sum(1 for n in view["nodes"] if n["id"] == "COMPANY|genmab") == 1


def test_orphan_document_becomes_a_source_graph_atom():
    # attribution creates the atom for a doc that has entities but no relationships.
    store = build_store({"edgar:GMAB": {
        "entities": [{"type": "COMPANY", "surface": "Genmab"}], "rels": []}})
    idx = AssemblyIndex.from_store(store)
    assert "edgar:GMAB" in idx.source_graphs
    assert idx.by_canonical_key["COMPANY|genmab"] == frozenset({"edgar:GMAB"})


def test_multidoc_union_all_companies_survive_and_connect():
    # docA: Intel --offers--> H100 ; docB: H100 --benchmarks--> MLPerf. The shared
    # canonical CHIP|h100 stitches the union into ONE connected component, and a
    # relationship-less company contributed by docB (AstraZeneca) still survives.
    store = build_store({
        "edgar:INTC": {
            "entities": [{"type": "COMPANY", "surface": "Intel"}, {"type": "CHIP", "surface": "H100"}],
            "rels": [("Intel", "offers", "H100", "Intel offers the H100.")],
        },
        "arxiv:2401": {
            "entities": [{"type": "CHIP", "surface": "H100"}, {"type": "BENCHMARK", "surface": "MLPerf"},
                         {"type": "COMPANY", "surface": "AstraZeneca"}],  # orphan company
            "rels": [("H100", "benchmarks", "MLPerf", "The H100 leads MLPerf.")],
        },
    })
    idx = AssemblyIndex.from_store(store)
    view = resolve_view(idx, ["edgar:INTC", "arxiv:2401"])
    ids = {n["id"] for n in view["nodes"]}
    # every contributed company/entity survives, incl. the orphan
    assert {"COMPANY|intel", "CHIP|h100", "BENCHMARK|mlperf", "COMPANY|astrazeneca"} <= ids
    # the shared H100 is rendered once, referenced by BOTH documents (the stitch)
    h100 = next(n for n in view["nodes"] if n["id"] == "CHIP|h100")
    assert set(h100["source_graph_ids"]) == {"edgar:INTC", "arxiv:2401"}
    assert h100["shared"] is True
    # connect holds cross-doc: Intel—H100—MLPerf is one connected component
    adj = {}
    for e in view["edges"]:
        adj.setdefault(e["from"], set()).add(e["to"])
        adj.setdefault(e["to"], set()).add(e["from"])
    seen, stack = set(), ["COMPANY|intel"]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(adj.get(n, ()))
    assert {"COMPANY|intel", "CHIP|h100", "BENCHMARK|mlperf"} <= seen


def test_membership_light_read_scales_on_10k_store():
    # The whole-graph bulk read opts into membership; doc-id sets are
    # small per node, so the light read still holds on a ~10k-node store.
    docs = {f"doc:{i}": {"entities": [{"type": "COMPANY", "surface": f"Co{i}"}], "rels": []}
            for i in range(10_000)}
    store = build_store(docs)
    idx = AssemblyIndex.from_store(store)
    assert len(idx.source_graphs) == 10_000
    # each node carries exactly its own small membership set (no whole-store fan-out)
    assert idx.by_canonical_key["COMPANY|co0"] == frozenset({"doc:0"})


# ══════════════════════════════════════════════════════════════════════════════════
# type-scoped non-master normalized-exact dedup
# ══════════════════════════════════════════════════════════════════════════════════
def _two_nonmaster_offerings():
    # two OFFERING surfaces that normalize equal ("Acme Widget" ≡ "Acme Widget.") but
    # carry DISTINCT bridge keys — so only the non-master rung (not bridge-key identity)
    # can fold them.
    ents = [
        _ent("a", "d1", "OFFERING", "Acme Widget", "OFFERING|acme-widget-a"),
        _ent("b", "d2", "OFFERING", "Acme Widget.", "OFFERING|acme-widget-b"),
    ]
    return _rows(ents, [])


def test_nonmaster_repeat_hit_folds_at_balanced():
    idx = _two_nonmaster_offerings()
    view = resolve_view(idx, ["d1", "d2"], merge_policy=_nonmaster_policy())
    ids = {n["id"] for n in view["nodes"]}
    # the two surfaces collapse to ONE node (the deterministic min representative)
    assert ids == {"OFFERING|acme-widget-a"}
    node = view["nodes"][0]
    assert set(node["source_graph_ids"]) == {"d1", "d2"}  # both docs fold in


def test_nonmaster_strict_excludes_the_rung():
    idx = _two_nonmaster_offerings()
    # STRICT dials the rung OFF (its tier slot is empty) → identity, no fold.
    view = resolve_view(idx, ["d1", "d2"], merge_policy=_nonmaster_policy(tier=MergeTier.STRICT))
    ids = {n["id"] for n in view["nodes"]}
    assert ids == {"OFFERING|acme-widget-a", "OFFERING|acme-widget-b"}  # both survive separate


def test_nonmaster_strict_excludes_rung_even_when_other_signals_active():
    # a STRICT policy that admits master_snap (so it is NOT identity) still must NOT run
    # the non-master rung — the rung is gated purely on SIGNAL_NONMASTER_EXACT.
    idx = _two_nonmaster_offerings()
    strict_master_only = MergePolicy(
        tier=MergeTier.STRICT,
        tier_signals={t: frozenset({MASTER_SNAP}) for t in MergeTier},
    )
    view = resolve_view(idx, ["d1", "d2"], merge_policy=strict_master_only)
    ids = {n["id"] for n in view["nodes"]}
    assert ids == {"OFFERING|acme-widget-a", "OFFERING|acme-widget-b"}


def test_nonmaster_type_scope_keeps_distinct_types_apart():
    # apple-COMPANY and apple-OFFERING share a normalized surface but DIFFERENT types →
    # different keys → NEVER folded (type-scoped equivalence).
    ents = [
        _ent("c", "d1", "COMPANY", "Apple", "COMPANY|apple-x"),
        _ent("o", "d2", "OFFERING", "Apple", "OFFERING|apple-y"),
    ]
    idx = _rows(ents, [])
    view = resolve_view(idx, ["d1", "d2"], merge_policy=_nonmaster_policy())
    ids = {n["id"] for n in view["nodes"]}
    assert ids == {"COMPANY|apple-x", "OFFERING|apple-y"}  # both survive, unmerged


def test_nonmaster_is_exact_equality_not_transitive_chaining():
    # A~B share a key; C~D share a DIFFERENT key; B and C never chain. Two classes, never
    # one megablob (the no-fuzzy-in-union bound).
    ents = [
        _ent("a", "d", "OFFERING", "Widget One", "OFFERING|w1-a"),
        _ent("b", "d", "OFFERING", "Widget One.", "OFFERING|w1-b"),
        _ent("c", "d", "OFFERING", "Widget Two", "OFFERING|w2-c"),
        _ent("d2", "d", "OFFERING", "Widget Two.", "OFFERING|w2-d"),
    ]
    idx = _rows(ents, [])
    view = resolve_view(idx, ["d"], merge_policy=_nonmaster_policy())
    ids = {n["id"] for n in view["nodes"]}
    assert ids == {"OFFERING|w1-a", "OFFERING|w2-c"}  # exactly two anchors, no blob


def test_default_and_identity_policy_never_run_nonmaster_rung():
    idx = _two_nonmaster_offerings()
    for policy in (None, MergePolicy()):
        view = resolve_view(idx, ["d1", "d2"], merge_policy=policy)
        ids = {n["id"] for n in view["nodes"]}
        assert ids == {"OFFERING|acme-widget-a", "OFFERING|acme-widget-b"}
        assert "cluster_telemetry" not in view["stats"]


# ── tripwire telemetry + decline dial ─────────────────────────────────────────────
def _high_cardinality_collision(n):
    # n OFFERING surfaces that all normalize to the SAME key, each a distinct bridge key.
    ents = [
        _ent(f"e{i}", f"doc{i}", "OFFERING", "Platform", f"OFFERING|plat-{i}")
        for i in range(n)
    ]
    return _rows(ents, []), [f"doc{i}" for i in range(n)]


def test_tripwire_fires_telemetry_on_high_cardinality_collision():
    n = NONMASTER_CLUSTER_TRIPWIRE + 5
    idx, sgids = _high_cardinality_collision(n)
    view = resolve_view(idx, sgids, merge_policy=_nonmaster_policy())
    tel = view["stats"]["cluster_telemetry"]
    assert tel["nonmaster_classes"] == 1
    assert tel["nonmaster_max_class_size"] == n
    assert tel["nonmaster_tripwire_fired"] == 1  # the tripwire fired (measurement)
    # …but the class is STILL merged (telemetry by default, NEVER a refuse).
    assert len(view["nodes"]) == 1
    assert tel["nonmaster_declined_classes"] == 0


def test_decline_dial_leaves_oversized_class_unmerged_when_dialed():
    n = 8
    idx, sgids = _high_cardinality_collision(n)
    view = resolve_view(idx, sgids, merge_policy=_nonmaster_policy(decline_over=5))
    tel = view["stats"]["cluster_telemetry"]
    assert tel["nonmaster_declined_classes"] == 1
    assert tel["nonmaster_merged_members"] == 0
    assert len(view["nodes"]) == n  # every surface survives (declined, un-merged)


def test_decline_is_off_by_default():
    # the default policy tripwire alone NEVER declines — many exact matches ≈ a concept.
    p = _nonmaster_policy()
    assert p.nonmaster_decline_over is None


# ══════════════════════════════════════════════════════════════════════════════════
# all-spans-on-merged-node + evidence-completeness (the honesty guard)
# ══════════════════════════════════════════════════════════════════════════════════
def test_evidence_completeness_span_count_equals_cluster_members():
    # three surfaces fold into one node; the merged node must expose ALL THREE surfaces'
    # spans — span-count == members, NO span dropped on collapse.
    ents = [
        _ent("a", "d1", "OFFERING", "Data Cloud", "OFFERING|dc-a"),
        _ent("b", "d2", "OFFERING", "Data Cloud.", "OFFERING|dc-b"),
        _ent("c", "d3", "OFFERING", "Data Cloud", "OFFERING|dc-c"),
    ]
    idx = _rows(ents, [])
    view = resolve_view(idx, ["d1", "d2", "d3"], merge_policy=_nonmaster_policy())
    assert len(view["nodes"]) == 1
    node = view["nodes"][0]
    assert len(node["member_surfaces"]) == 3  # span-count == cluster members
    folded_keys = {m["bridge_key"] for m in node["member_surfaces"]}
    assert folded_keys == {"OFFERING|dc-a", "OFFERING|dc-b", "OFFERING|dc-c"}
    # every member's own source-graph span reference is preserved (nothing dropped)
    per_member = {m["bridge_key"]: m["source_graph_ids"] for m in node["member_surfaces"]}
    assert per_member["OFFERING|dc-a"] == ["d1"]
    assert per_member["OFFERING|dc-b"] == ["d2"]
    assert per_member["OFFERING|dc-c"] == ["d3"]


def test_no_span_dropped_globally_on_collapse():
    # the sum of exposed member spans across all rendered nodes == the pre-collapse node
    # count: the collapse re-points, it never DROPS a contributing surface.
    ents = [
        _ent("a", "d1", "OFFERING", "Alpha", "OFFERING|alpha-a"),
        _ent("b", "d2", "OFFERING", "Alpha.", "OFFERING|alpha-b"),
        _ent("s", "d1", "SERVICE", "Solo", "SERVICE|solo"),  # unmerged singleton
    ]
    idx = _rows(ents, [])
    view = resolve_view(idx, ["d1", "d2"], merge_policy=_nonmaster_policy())
    total_spans = sum(len(n["member_surfaces"]) for n in view["nodes"])
    assert total_spans == 3  # a(1) + b(1) folded into one node + solo(1)


def test_no_member_surfaces_field_on_noop_path():
    # byte-identical no-op: under identity/None NO member_surfaces field is emitted.
    idx = _two_nonmaster_offerings()
    view = resolve_view(idx, ["d1", "d2"])
    assert all("member_surfaces" not in n for n in view["nodes"])


# ══════════════════════════════════════════════════════════════════════════════════
# render-time-collapse framing + tier monotonicity
# ══════════════════════════════════════════════════════════════════════════════════
def test_cluster_view_returns_representative_map_never_rewrites_store():
    idx = _two_nonmaster_offerings()
    before_entities = copy.deepcopy(idx.entities)
    before_snapped = copy.deepcopy(idx.snapped_bridge_keys)
    node_sources = {"OFFERING|acme-widget-a": ["d1"], "OFFERING|acme-widget-b": ["d2"]}
    ns_before = copy.deepcopy(node_sources)
    rep = cluster_view_by_policy(node_sources, idx, policy=_nonmaster_policy())
    # returns a representative map…
    assert rep["OFFERING|acme-widget-b"] == "OFFERING|acme-widget-a"
    # …and NEVER rewrites the underlying store/index rows (render-time only).
    assert idx.entities == before_entities
    assert idx.snapped_bridge_keys == before_snapped
    assert node_sources == ns_before  # the input map is not mutated in place


def _monotonicity_union():
    """A non-vacuous multi-doc union (EDGAR-shaped) that ACTUALLY admits merges at each
    tier: a master anchor with a snapped subsidiary (folds under master_snap) AND two
    non-master normalized-exact surfaces (fold only under the non-master rung)."""
    ents = [
        # a COMPANY master + a subsidiary surface that snapped to it (pass-1 fodder)
        _ent("nvda", "edgar:NVDA", "COMPANY", "NVIDIA", "COMPANY|nvidia",
             canonical_id="NVDA", master_type="company_master"),
        _ent("sub", "edgar:10Q", "SUBSIDIARY", "NVIDIA Ltd", "SUBSIDIARY|nvidia-ltd"),
        # two non-master OFFERING surfaces that normalize equal (pass-2 fodder)
        _ent("o1", "edgar:NVDA", "OFFERING", "DGX Cloud", "OFFERING|dgx-a"),
        _ent("o2", "edgar:10Q", "OFFERING", "DGX Cloud.", "OFFERING|dgx-b"),
    ]
    idx = AssemblyIndex.from_rows(ents, [])
    # bridge_key for the master row is its canonical_id "NVDA"; snap the subsidiary onto it
    idx.snapped_bridge_keys["SUBSIDIARY|nvidia-ltd"] = {
        "canonical_id": "NVDA", "master_type": "company_master",
        "snap_method": EXACT_TICKER, "snap_confidence": 0.95,
    }
    return idx


def _folded_pairs(idx, policy):
    # build node_sources from the index's source-graphs (what resolve_view would)
    ns: dict[str, list[str]] = {}
    for sgid, sg in idx.source_graphs.items():
        for bkey in sg.canonical_keys:
            ns.setdefault(bkey, [])
            if sgid not in ns[bkey]:
                ns[bkey].append(sgid)
    rep = cluster_view_by_policy(ns, idx, policy=policy)
    return frozenset({(b, r) for b, r in rep.items() if b != r})


def test_tier_monotonicity_not_worsened_on_multidoc_union():
    idx = _monotonicity_union()
    tiers = {
        MergeTier.STRICT: MergePolicy(
            tier=MergeTier.STRICT,
            tier_signals={
                MergeTier.STRICT: frozenset({MASTER_SNAP, EXACT_TICKER}),
                MergeTier.BALANCED: frozenset({MASTER_SNAP, EXACT_TICKER, SIGNAL_NONMASTER_EXACT}),
                MergeTier.AGGRESSIVE: frozenset({MASTER_SNAP, EXACT_TICKER, SIGNAL_NONMASTER_EXACT}),
            },
        ),
    }
    strict_p = tiers[MergeTier.STRICT]
    balanced_p = MergePolicy(tier=MergeTier.BALANCED, tier_signals=strict_p.tier_signals)
    aggressive_p = MergePolicy(tier=MergeTier.AGGRESSIVE, tier_signals=strict_p.tier_signals)

    strict = _folded_pairs(idx, strict_p)
    balanced = _folded_pairs(idx, balanced_p)
    aggressive = _folded_pairs(idx, aggressive_p)

    # NON-VACUOUS at every tier (a ∅⊆∅⊆∅ pass would be INCONCLUSIVE, not a PASS).
    assert strict, "STRICT must admit at least the master-snap merge (non-vacuous gate)"
    assert balanced > strict, "BALANCED must ADD the non-master rung's merges"
    # monotonic: the new non-master rung does not WORSEN monotonicity — each tier's
    # admitted-merge set is a SUPERSET of the tighter tier's (STRICT ⊆ BALANCED ⊆ AGGR).
    assert strict <= balanced <= aggressive
    # structural dial-integrity: the master merge admitted at STRICT still holds at the
    # looser tiers (the non-master rung never removes a master-anchored fold).
    assert strict <= aggressive


def test_monotonicity_gate_would_flag_a_vacuous_union():
    # guard the gate itself: a union with NO admissible merge yields ∅ at every tier —
    # the assertion `strict` (non-empty) is what turns that INCONCLUSIVE case into a fail.
    ents = [_ent("x", "d1", "OFFERING", "Unique One", "OFFERING|u1"),
            _ent("y", "d2", "OFFERING", "Unique Two", "OFFERING|u2")]
    idx = _rows(ents, [])
    strict = _folded_pairs(idx, _nonmaster_policy(tier=MergeTier.STRICT))
    assert strict == frozenset()  # vacuous → a real gate asserts non-emptiness and fails


# ── the no-op fast path stays byte-identical ───────────────────────────────────
def test_none_and_identity_policy_produce_byte_identical_views():
    store = build_store({
        "edgar:INTC": {
            "entities": [{"type": "COMPANY", "surface": "Intel"}, {"type": "CHIP", "surface": "Xeon"}],
            "rels": [("Intel", "offers", "Xeon", "Intel offers the Xeon.")],
        },
    })
    idx = AssemblyIndex.from_store(store)
    none_view = resolve_view(idx, ["edgar:INTC"], merge_policy=None)
    identity_view = resolve_view(idx, ["edgar:INTC"], merge_policy=MergePolicy())
    assert none_view == identity_view
    assert "cluster_telemetry" not in none_view["stats"]
