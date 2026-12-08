"""Tiered-merge clustering engine + policy-interface tests.

Covers the domain-agnostic merge engine:

  * L2 — :class:`MergePolicy` is a frozen, injectable policy whose loom default is
    identity (clusters nothing); the alias-kind→key-type map defaults to the current
    fixture and is caller-overridable.
  * L3 — :func:`cluster_view_by_policy` clusters a fixture graph at
    STRICT/BALANCED/AGGRESSIVE driven by an INJECTED test policy:
      - two surfaces sharing a master merge at BALANCED;
      - conflicting-master endpoints stay split (cannot-link veto);
      - an ``A~B~C~D`` fixture does NOT megablob (not single-linkage);
      - default (no policy) is identity — no behaviour change for existing callers.
  * resolve_view threads the optional policy and collapses snapped surfaces onto their
    master node, folding their source-graph refs in.

No DB, no LLM, no domain content baked into the engine — the TESTS supply every class
and signal kind, exactly as a calling application would.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.merge_policy import (
    IDENTITY_MERGE_POLICY,
    MergePolicy,
    MergeTier,
    cluster_view_by_policy,
    signal_kinds_for,
)
from kgspin_loom.snapping.port_candidates import ALIAS_KIND_TO_KEY_TYPE

# loom's own snap/corroboration signal vocabulary — the kinds a CALLER dials tiers on.
MASTER_SNAP = "master_snap"
RIS = "RIS"
CCA = "CCA"
EXACT_TICKER = "exact:ticker"
FUZZY_NAME = "fuzzy:name"


def _index(snapped, source_meta=None):
    """A minimal stand-in carrying only what the clustering pass reads."""
    return SimpleNamespace(snapped_bridge_keys=snapped, source_meta=source_meta or {})


def _admit(kinds, *, tier=MergeTier.BALANCED):
    """A policy admitting ``kinds`` at every tier up to and including ``tier``."""
    return MergePolicy(
        tier=tier,
        tier_signals={t: frozenset(kinds) for t in MergeTier},
    )


# ── L2: the policy interface ──────────────────────────────────────────────────
def test_merge_policy_is_frozen():
    p = MergePolicy()
    with pytest.raises(Exception):
        p.tier = MergeTier.AGGRESSIVE  # frozen dataclass — no mutation


def test_loom_default_policy_is_identity():
    # the engine ships ZERO domain signal kinds → nothing is admitted at any tier →
    # clustering is the identity map (no merges).
    assert MergePolicy().is_identity()
    assert IDENTITY_MERGE_POLICY.is_identity()
    assert not MergePolicy().admits({MASTER_SNAP, RIS, CCA})


def test_tiers_are_ordinal():
    assert MergeTier.STRICT < MergeTier.BALANCED < MergeTier.AGGRESSIVE


def test_alias_map_defaults_to_current_fixture_and_is_injectable():
    # default = the current ALIAS_KIND_TO_KEY_TYPE map (a fixture, callers unchanged)…
    assert MergePolicy().alias_kind_to_key_type == ALIAS_KIND_TO_KEY_TYPE
    # …but it is a COPY the caller may replace with its own kinds.
    custom = MergePolicy(alias_kind_to_key_type={"isin": "isin"})
    assert custom.alias_kind_to_key_type == {"isin": "isin"}


def test_injected_alias_map_threads_into_candidate_gen():
    from kgspin_loom.snapping.port_candidates import entity_to_master_candidate

    ent = SimpleNamespace(
        entity_id="m:1", name="Acme", master_type="company_master", metadata={},
        alias_entries=[SimpleNamespace(surface="US0001", kind="isin")],
        aliases=(), extraction_method=None, corroboration_status=None,
    )
    # default map: "isin" is not a known exact kind → it lands as a SOFT term.
    default_cand = entity_to_master_candidate(ent)
    assert ("US0001", "isin") not in default_cand.exact_keys
    assert "US0001" in default_cand.soft_terms
    # injected map: the caller licenses "isin" as an exact identity key.
    injected = entity_to_master_candidate(ent, alias_map={"isin": "isin"})
    assert ("US0001", "isin") in injected.exact_keys


# ── L3: signal derivation ─────────────────────────────────────────────────────
def test_signal_kinds_master_snap_and_method():
    snap = {"canonical_id": "M", "snap_method": EXACT_TICKER}
    kinds = signal_kinds_for("s", ["edgar:NVDA"], snap, _index({}), MergePolicy())
    assert MASTER_SNAP in kinds and EXACT_TICKER in kinds


def test_signal_kinds_cca_threshold_override():
    # two distinct corpora (edgar + arxiv). CCA default min is 2 → fires; an override
    # of 3 suppresses it.
    refs = ["edgar:NVDA", "arxiv:2401"]
    snap = {"canonical_id": "M", "snap_method": EXACT_TICKER}
    fires = signal_kinds_for("s", refs, snap, _index({}), MergePolicy())
    assert CCA in fires
    suppressed = signal_kinds_for(
        "s", refs, snap, _index({}), MergePolicy(cca_min_corpora=3)
    )
    assert CCA not in suppressed


# ── L3: two surfaces sharing a master merge at BALANCED ───────────────────────
def test_two_surfaces_sharing_a_master_merge_at_balanced():
    node_sources = {
        "NVDA": ["edgar:NVDA"],
        "RESEARCH_LAB|nvidia": ["arxiv:1"],
        "ISSUER|nvidia": ["sec:8k"],
    }
    snapped = {
        "RESEARCH_LAB|nvidia": {"canonical_id": "NVDA", "snap_method": EXACT_TICKER},
        "ISSUER|nvidia": {"canonical_id": "NVDA", "snap_method": EXACT_TICKER},
    }
    policy = _admit({MASTER_SNAP}, tier=MergeTier.BALANCED)
    cluster = cluster_view_by_policy(node_sources, _index(snapped), policy=policy)
    # both surfaces fold onto the master; the master anchors itself.
    assert cluster["RESEARCH_LAB|nvidia"] == "NVDA"
    assert cluster["ISSUER|nvidia"] == "NVDA"
    assert cluster["NVDA"] == "NVDA"
    assert len(set(cluster.values())) == 1  # one merged cluster


# ── L3: cannot-link veto — conflicting masters stay split ─────────────────────
def test_conflicting_master_endpoints_stay_split():
    node_sources = {
        "NVDA": ["edgar:NVDA"],
        "AMD": ["edgar:AMD"],
        "RESEARCH_LAB|nvidia": ["arxiv:1"],
        "RESEARCH_LAB|amd": ["arxiv:2"],
    }
    snapped = {
        "RESEARCH_LAB|nvidia": {"canonical_id": "NVDA", "snap_method": EXACT_TICKER},
        "RESEARCH_LAB|amd": {"canonical_id": "AMD", "snap_method": EXACT_TICKER},
    }
    cluster = cluster_view_by_policy(
        node_sources, _index(snapped), policy=_admit({MASTER_SNAP})
    )
    # each surface folds onto ITS master; the two masters never co-cluster.
    assert cluster["RESEARCH_LAB|nvidia"] == "NVDA"
    assert cluster["RESEARCH_LAB|amd"] == "AMD"
    assert cluster["NVDA"] != cluster["AMD"]


def test_cannot_link_veto_blocks_master_absorbing_master():
    # a (pathological) snap pointing one MASTER at another must NOT merge them — a
    # node that is itself an authoritative master is hard-vetoed (cannot-link).
    node_sources = {"NVDA": ["edgar:NVDA"], "AMD": ["edgar:AMD"], "RL|amd": ["arxiv:1"]}
    snapped = {
        "RL|amd": {"canonical_id": "AMD", "snap_method": EXACT_TICKER},  # makes AMD a master
        "AMD": {"canonical_id": "NVDA", "snap_method": EXACT_TICKER},     # AMD→NVDA (toxic)
    }
    cluster = cluster_view_by_policy(
        node_sources, _index(snapped), policy=_admit({MASTER_SNAP})
    )
    assert cluster["AMD"] == "AMD"          # vetoed — not absorbed into NVDA
    assert cluster["RL|amd"] == "AMD"       # but the real surface still folds onto AMD

    # …and disabling the veto lets the (toxic) absorption through — proving the veto is
    # the thing doing the protecting, not an accident of structure.
    loose = MergePolicy(
        tier=MergeTier.BALANCED,
        tier_signals={t: frozenset({MASTER_SNAP}) for t in MergeTier},
        cannot_link_distinct_masters=False,
    )
    loose_cluster = cluster_view_by_policy(node_sources, _index(snapped), policy=loose)
    assert loose_cluster["AMD"] == "NVDA"


# ── L3: A~B~C~D does NOT megablob (not single-linkage) ────────────────────────
def test_chain_does_not_megablob():
    # Four surfaces, all carrying the SAME admitted signal kind, all cross-corpus — a
    # single-linkage clusterer would blob them into one. Master-anchored equivalence
    # splits them by their master: {A,B}->M_AB, {C,D}->M_CD. Two clusters, never one.
    node_sources = {
        "M_AB": ["edgar:1"],
        "M_CD": ["edgar:2"],
        "A": ["edgar:1", "arxiv:1"],
        "B": ["edgar:1", "news:1"],
        "C": ["edgar:2", "arxiv:2"],
        "D": ["edgar:2", "news:2"],
    }
    snapped = {
        "A": {"canonical_id": "M_AB", "snap_method": EXACT_TICKER},
        "B": {"canonical_id": "M_AB", "snap_method": EXACT_TICKER},
        "C": {"canonical_id": "M_CD", "snap_method": EXACT_TICKER},
        "D": {"canonical_id": "M_CD", "snap_method": EXACT_TICKER},
    }
    # admit master_snap AND CCA at AGGRESSIVE — even maximal signal must not megablob.
    cluster = cluster_view_by_policy(
        node_sources, _index(snapped), policy=_admit({MASTER_SNAP, CCA}, tier=MergeTier.AGGRESSIVE)
    )
    reps = set(cluster.values())
    assert reps == {"M_AB", "M_CD"}  # exactly two anchors — no transitive blob
    assert cluster["A"] == cluster["B"] == "M_AB"
    assert cluster["C"] == cluster["D"] == "M_CD"
    assert cluster["A"] != cluster["C"]


# ── L3: tier differentiation STRICT vs AGGRESSIVE ─────────────────────────────
def test_tier_dial_changes_what_merges():
    node_sources = {"M": ["edgar:1"], "X": ["arxiv:1"], "Y": ["news:1"]}
    snapped = {
        "X": {"canonical_id": "M", "snap_method": EXACT_TICKER},  # exact snap
        "Y": {"canonical_id": "M", "snap_method": FUZZY_NAME},    # fuzzy snap
    }
    idx = _index(snapped)
    # STRICT admits only the exact snap method → X merges, Y does not.
    strict = MergePolicy(
        tier=MergeTier.STRICT,
        tier_signals={
            MergeTier.STRICT: frozenset({EXACT_TICKER}),
            MergeTier.BALANCED: frozenset({EXACT_TICKER}),
            MergeTier.AGGRESSIVE: frozenset({EXACT_TICKER, FUZZY_NAME}),
        },
    )
    c_strict = cluster_view_by_policy(node_sources, idx, policy=strict)
    assert c_strict["X"] == "M"
    assert c_strict["Y"] == "Y"  # fuzzy not admitted at STRICT

    # same policy dialed to AGGRESSIVE → the fuzzy surface merges too.
    aggressive = MergePolicy(tier=MergeTier.AGGRESSIVE, tier_signals=strict.tier_signals)
    c_aggr = cluster_view_by_policy(node_sources, idx, policy=aggressive)
    assert c_aggr["X"] == "M"
    assert c_aggr["Y"] == "M"


# ── default (no policy) is identity ───────────────────────────────────────────
def test_default_no_policy_is_identity():
    node_sources = {"M": ["edgar:1"], "X": ["arxiv:1"]}
    snapped = {"X": {"canonical_id": "M", "snap_method": EXACT_TICKER}}
    idx = _index(snapped)
    assert cluster_view_by_policy(node_sources, idx, policy=None) == {"M": "M", "X": "X"}
    assert (
        cluster_view_by_policy(node_sources, idx, policy=IDENTITY_MERGE_POLICY)
        == {"M": "M", "X": "X"}
    )


# ── resolve_view threads the optional policy ──────────────────────────────────
def _snap_rows():
    """A COMPANY master (NVDA) + an unresolved RESEARCH_LAB surface that snapped to it."""
    ents = [
        {"entity_id": "edgar::COMPANY|nvidia", "source_id": "edgar:NVDA", "domain": "financial",
         "entity_type": "COMPANY", "canonical_surface": "NVIDIA", "canonical_key": "COMPANY|nvidia",
         "canonical_id": "NVDA", "master_type": "company_master"},
        {"entity_id": "arxiv::RESEARCH_LAB|nvidia", "source_id": "arxiv:1", "domain": "research",
         "entity_type": "RESEARCH_LAB", "canonical_surface": "NVIDIA",
         "canonical_key": "RESEARCH_LAB|nvidia", "canonical_id": None, "master_type": None},
        {"entity_id": "arxiv::CHIP|h100", "source_id": "arxiv:1", "domain": "research",
         "entity_type": "CHIP", "canonical_surface": "H100", "canonical_key": "CHIP|h100",
         "canonical_id": None, "master_type": None},
    ]
    rels = [
        {"rel_id": "r1", "source_id": "arxiv:1", "domain": "research", "predicate": "develops",
         "subject_id": "RESEARCH_LAB|nvidia", "object_id": "CHIP|h100"},
    ]
    return ents, rels


def _snapped_index():
    ents, rels = _snap_rows()
    idx = AssemblyIndex.from_rows(ents, rels)
    idx.snapped_bridge_keys["RESEARCH_LAB|nvidia"] = {
        "canonical_id": "NVDA", "master_type": "company_master",
        "snap_method": "exact:name", "snap_confidence": 0.95,
    }
    return idx


def test_resolve_view_default_keeps_surfaces_separate():
    view = resolve_view(_snapped_index(), ["edgar:NVDA", "arxiv:1"])
    ids = {n["id"] for n in view["nodes"]}
    assert "NVDA" in ids and "RESEARCH_LAB|nvidia" in ids  # NOT merged by default
    nvda = next(n for n in view["nodes"] if n["id"] == "NVDA")
    assert set(nvda["source_graph_ids"]) == {"edgar:NVDA"}


def test_resolve_view_with_policy_collapses_surface_onto_master():
    policy = _admit({MASTER_SNAP}, tier=MergeTier.BALANCED)
    view = resolve_view(_snapped_index(), ["edgar:NVDA", "arxiv:1"], merge_policy=policy)
    ids = {n["id"] for n in view["nodes"]}
    assert "NVDA" in ids
    assert "RESEARCH_LAB|nvidia" not in ids  # folded into the master
    nvda = next(n for n in view["nodes"] if n["id"] == "NVDA")
    assert set(nvda["source_graph_ids"]) == {"edgar:NVDA", "arxiv:1"}  # refs folded in
    # the arxiv edge now hangs off the merged master node, not the absorbed surface.
    assert any(e["from"] == "NVDA" and e["to"] == "CHIP|h100" and e["predicate"] == "develops"
               for e in view["edges"])
    assert not any(e["from"] == "RESEARCH_LAB|nvidia" for e in view["edges"])
