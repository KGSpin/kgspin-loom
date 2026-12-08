"""Cross-type entity-resolution regression tests.

Covers the full conservative-cross-type contract offline (no DB, no LLM):
  * The data-driven type-compatibility policy gates merges (ORG class
    allows COMPANY↔RESEARCH_LAB; FOOD↔COMPANY rejected; offerings stay permissive).
  * The snapper merges the NVDA cross-type case and rejects the poison hub.
  * Merge lineage is reversible (drop payload → distinct canonical_id back).
  * Snapped master ids feed bridge_key: the AssemblyIndex renders ONE
    NVIDIA node and bridges the arXiv research-lab source-graph into the NVDA graph.
  * The corrected precision gate (point ≥0.98 AND Wilson LB ≥0.95 at n≥100),
    underpowered→HITL, gold-density, and normalization-artifact checks.
"""

from __future__ import annotations

from pathlib import Path

import pathlib

import pytest

from kgspin_loom.snapping import normalize as loom_normalize

from kgspin_loom.engine.assembly import AssemblyIndex, bridge_key, resolve_view
from kgspin_loom.snapping import type_policy
from kgspin_loom.snapping.models.resolution import AuditResult
from kgspin_loom.snapping.type_policy import load_type_compatibility

# loom ships ZERO domain content: default_policy() is the
# EMPTY policy unless the CALLER injects one. These tests inject the realistic ORG /
# CLINICAL / FOOD policy the way a calling application does — via the
# $LOOM_TYPE_COMPAT_CONFIG env override pointed at the test fixture. Exercising the
# override here doubles as coverage that the caller-injection path works.
_FIXTURE = (
    Path(__file__).resolve().parents[3] / "fixtures" / "type_compatibility.fixture.yaml"
)


@pytest.fixture(autouse=True)
def _inject_type_compat_policy(monkeypatch):
    monkeypatch.setenv(type_policy._ENV_OVERRIDE, str(_FIXTURE))
    type_policy._load_cached.cache_clear()
    yield
    type_policy._load_cached.cache_clear()
from kgspin_loom.stitch.er import (
    AuditedSnap,
    CrossTypeSnapper,
    GateVerdict,
    MergeLineageLog,
    PeerSurface,
    apply_snaps,
    build_dual_corpus_worklist,
    default_policy,
    evaluate_gate,
    gold_density_readout,
    normalization_artifact_scan,
    revert_snaps,
)


# ── fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def policy():
    return default_policy()


@pytest.fixture
def nvda_peers():
    """The NVDA demo case + the Apple poison hub, as lake peer surfaces.

    COMPANY|nvidia is already resolved to NVDA (a peer master); RESEARCH_LAB|nvidia
    is unresolved (the cross-type candidate). COMPANY|apple is resolved to AAPL;
    FOOD|apple is the unresolved poison-hub candidate that must NOT snap.
    """
    return [
        PeerSurface("NVIDIA", "COMPANY", canonical_id="NVDA", source_graph_id="edgar10q:NVDA"),
        PeerSurface("NVIDIA", "RESEARCH_LAB", canonical_id=None, source_graph_id="arxiv:2401.00001"),
        PeerSurface("Apple", "COMPANY", canonical_id="AAPL", source_graph_id="edgar10q:AAPL"),
        PeerSurface("apple", "FOOD", canonical_id=None, source_graph_id="recipes:pie"),
    ]


# ── data-driven type-compatibility policy ─────────────────────────────────────
def test_policy_is_config_driven_no_hardcoded_branches(policy):
    assert policy.version == 1
    # the policy is INJECTED (env override → fixture), never a loom-shipped product
    # config: loom's own default_policy() with no override is the EMPTY policy.
    assert policy.source_path.endswith("type_compatibility.fixture.yaml")
    # ORG class members all eligible for org masters
    for t in ("COMPANY", "RESEARCH_LAB", "ISSUER", "INSTITUTION"):
        assert policy.compatible(t, "company_master")
        assert policy.compatible(t, "unicorn_master")


def test_policy_rejects_incompatible_class(policy):
    assert not policy.compatible("FOOD", "company_master")
    assert not policy.compatible("PERSON", "company_master")
    assert not policy.compatible("LOCATION", "unicorn_master")


def test_policy_clinical_isolated(policy):
    assert policy.compatible("CLINICAL_TRIAL", "clinical_master")
    assert not policy.compatible("CLINICAL_TRIAL", "company_master")
    assert not policy.compatible("COMPANY", "clinical_master")


def test_policy_unknown_and_offering_types_stay_permissive(policy):
    # preserve the pre-cross-type contract: unknown/empty → permissive, and
    # COMMERCIAL_OFFERING is rejected STRUCTURALLY by the identity test, not here.
    assert policy.compatible("", "company_master")
    assert policy.compatible("WIDGET_TYPE_NOBODY_DEFINED", "company_master")
    assert policy.compatible("COMMERCIAL_OFFERING", "company_master")


def test_policy_same_class_and_shared_name(policy):
    assert policy.same_class("RESEARCH_LAB", "COMPANY")
    assert policy.shared_class_name("RESEARCH_LAB", "COMPANY") == "ORG"
    assert not policy.same_class("FOOD", "COMPANY")


def test_policy_loads_from_explicit_path():
    # injectability (revision D): a caller may load + inject a specific config.
    pol = load_type_compatibility()
    assert "ORG" in pol.as_dict()["classes"]
    assert "FOOD" in pol.as_dict()["incompatible"]


# ── conservative cross-type snapper ───────────────────────────────────────────
def test_nvda_cross_type_merge(nvda_peers):
    snaps, rejections = CrossTypeSnapper().propose(nvda_peers)
    by_surface = {(s.surface, s.surface_type): s for s in snaps}
    snap = by_surface[("NVIDIA", "RESEARCH_LAB")]
    assert snap.canonical_id == "NVDA"
    assert snap.master_type_native == "COMPANY"
    assert snap.shared_class == "ORG"
    assert snap.snap_method.startswith("exact:")
    assert snap.snap_confidence >= 0.95


def test_apple_poison_hub_rejected(nvda_peers):
    snaps, rejections = CrossTypeSnapper().propose(nvda_peers)
    assert ("apple", "FOOD") not in {(s.surface, s.surface_type) for s in snaps}
    food = next(r for r in rejections if r.surface == "apple" and r.surface_type == "FOOD")
    assert "type_incompatible" in food.reason


def _decision(snap):
    """A snap's decision fields, excluding the wall-clock lineage timestamp."""
    d = snap.as_dict()
    d["lineage"] = {k: v for k, v in d["lineage"].items() if k != "snapped_at"}
    return d


def test_snapper_is_deterministic_no_llm(nvda_peers):
    # bright-line: exact-tier deterministic — the DECISION (sans timestamp) is
    # byte-identical across runs. No LLM, no network, no randomness in the verdict.
    a, _ = CrossTypeSnapper().propose(nvda_peers)
    b, _ = CrossTypeSnapper().propose(nvda_peers)
    assert [_decision(s) for s in a] == [_decision(s) for s in b]


def test_ambiguous_cross_type_collision_rejected():
    # two DISTINCT masters share the surface "acme" → toxic collision → no snap.
    peers = [
        PeerSurface("Acme", "COMPANY", canonical_id="acme:1"),
        PeerSurface("Acme", "COMPANY", canonical_id="acme:2"),
        PeerSurface("Acme", "RESEARCH_LAB", canonical_id=None),
    ]
    snaps, rejections = CrossTypeSnapper().propose(peers)
    assert snaps == []
    assert any("ambiguous_identity_collision" in r.reason for r in rejections)


def test_resolved_denylisted_peer_is_not_a_master():
    # A RESOLVED denylisted-type peer must NOT become a master.
    # Otherwise RESEARCH_LAB|apple would snap onto a FOOD entity's id.
    peers = [
        PeerSurface("apple", "FOOD", canonical_id="food:apple"),     # resolved, denylisted
        PeerSurface("apple", "RESEARCH_LAB", canonical_id=None),     # org-class candidate
    ]
    snaps, rejections = CrossTypeSnapper().propose(peers)
    assert snaps == []
    assert all(s.canonical_id != "food:apple" for s in snaps)
    r = next(x for x in rejections if x.surface == "apple" and x.surface_type == "RESEARCH_LAB")
    assert "no_eligible_master" in r.reason  # the FOOD entity is not a legitimate master


def test_native_type_derived_from_peer_not_defaulted():
    # A CLINICAL_TRIAL peer routes to clinical_master via policy,
    # not a default-COMPANY guess — so an ORG surface can't snap onto a clinical id.
    peers = [
        PeerSurface("A Study of X", "CLINICAL_TRIAL", canonical_id="clinical_master:NCT1"),
        PeerSurface("A Study of X", "RESEARCH_LAB", canonical_id=None),
    ]
    snaps, rejections = CrossTypeSnapper().propose(peers)
    # RESEARCH_LAB (ORG) is NOT compatible with clinical_master → no snap
    assert all(s.canonical_id != "clinical_master:NCT1" for s in snaps)


def test_ambiguous_suffix_difference_refused():
    # A cross-type merge must not hinge on peeling an identity-bearing
    # suffix. "Liberty Group" and "Liberty" are distinct legal entities → REFUSED.
    peers = [
        PeerSurface("Liberty Group", "COMPANY", canonical_id="LIBG"),
        PeerSurface("Liberty", "RESEARCH_LAB", canonical_id=None),
    ]
    snaps, rejections = CrossTypeSnapper().propose(peers)
    assert snaps == []
    r = next(x for x in rejections if x.surface == "Liberty")
    assert "ambiguous_suffix_difference" in r.reason


def test_safe_legal_suffix_still_snaps_cross_type():
    # the guard must NOT over-block: "NVIDIA Corp" (Corp = safe legal-form boilerplate)
    # still cross-snaps onto "NVIDIA" — only AMBIGUOUS suffixes are refused.
    peers = [
        PeerSurface("NVIDIA", "COMPANY", canonical_id="NVDA"),
        PeerSurface("NVIDIA Corp", "RESEARCH_LAB", canonical_id=None),
    ]
    snaps, _ = CrossTypeSnapper().propose(peers)
    assert len(snaps) == 1 and snaps[0].canonical_id == "NVDA"


def test_same_type_snap_not_claimed_as_cross_type():
    # a COMPANY surface resolving to a COMPANY master is out of scope for the cross-type snapper.
    peers = [
        PeerSurface("Globex", "COMPANY", canonical_id="GBX"),
        PeerSurface("Globex", "COMPANY", canonical_id=None),
    ]
    snaps, rejections = CrossTypeSnapper().propose(peers)
    assert snaps == []
    assert any("same_type_snap" in r.reason for r in rejections)


# ── reversible merge lineage ──────────────────────────────────────────────────
def test_lineage_reverses_to_distinct_canonical_id(nvda_peers):
    snaps, _ = CrossTypeSnapper().propose(nvda_peers)
    snap = next(s for s in snaps if s.surface_type == "RESEARCH_LAB")
    lin = snap.lineage
    # the pre-snap identity was its own distinct key (unresolved → None canonical_id)
    assert lin.original_canonical_id is None
    assert lin.restored_canonical_id is None
    assert lin.restored_bridge_key == "RESEARCH_LAB|nvidia"


def test_lineage_log_undo_is_idempotent(nvda_peers):
    snaps, _ = CrossTypeSnapper().propose(nvda_peers)
    log = MergeLineageLog()
    for s in snaps:
        log.record(s.lineage)
    n = len(log)
    undo = log.undo("NVIDIA", "RESEARCH_LAB")
    assert undo["restored_bridge_key"] == "RESEARCH_LAB|nvidia"
    assert len(log) == n - 1
    assert log.undo("NVIDIA", "RESEARCH_LAB") is None  # second undo is a no-op


def test_lineage_round_trips_rows(nvda_peers):
    snaps, _ = CrossTypeSnapper().propose(nvda_peers)
    rows = [
        {"entity_id": "e2", "entity_type": "RESEARCH_LAB", "canonical_key": "RESEARCH_LAB|nvidia",
         "canonical_surface": "NVIDIA", "canonical_id": None, "source_id": "arxiv:2401.00001"},
    ]
    applied = apply_snaps(rows, snaps)
    assert applied[0]["canonical_id"] == "NVDA"
    reverted = revert_snaps(applied, snaps)
    assert reverted[0]["canonical_id"] is None
    assert "_cross_type_snapped" not in reverted[0]


# ── snapped ids feed bridge_key → single node + bridged arxiv ──────────
def _ai_rows():
    """Minimal lake rows mirroring the live world NVDA topology."""
    ents = [
        # COMPANY|nvidia already resolved to NVDA (edgar + technews)
        {"entity_id": "edgar::COMPANY|nvidia", "source_id": "edgar10q:NVDA", "domain": "financial",
         "entity_type": "COMPANY", "canonical_surface": "NVIDIA", "canonical_key": "COMPANY|nvidia",
         "canonical_id": "NVDA", "master_type": None},
        {"entity_id": "news::COMPANY|nvidia", "source_id": "technews:nvda", "domain": "news",
         "entity_type": "COMPANY", "canonical_surface": "NVIDIA", "canonical_key": "COMPANY|nvidia",
         "canonical_id": "NVDA", "master_type": None},
        # RESEARCH_LAB|nvidia unresolved (arxiv) — the cross-type candidate
        {"entity_id": "arxiv::RESEARCH_LAB|nvidia", "source_id": "arxiv:2401.00001", "domain": "research",
         "entity_type": "RESEARCH_LAB", "canonical_surface": "NVIDIA", "canonical_key": "RESEARCH_LAB|nvidia",
         "canonical_id": None, "master_type": None},
        # an arxiv-only entity so the source-graph has its own content
        {"entity_id": "arxiv::CHIP|h100", "source_id": "arxiv:2401.00001", "domain": "research",
         "entity_type": "CHIP", "canonical_surface": "H100", "canonical_key": "CHIP|h100",
         "canonical_id": None, "master_type": None},
    ]
    rels = [
        {"rel_id": "r1", "source_id": "arxiv:2401.00001", "domain": "research", "predicate": "develops",
         "subject_id": "RESEARCH_LAB|nvidia", "object_id": "CHIP|h100"},
    ]
    return ents, rels


def test_bridge_key_prefers_master_id():
    assert bridge_key("NVDA", "RESEARCH_LAB|nvidia") == "NVDA"
    assert bridge_key(None, "RESEARCH_LAB|nvidia") == "RESEARCH_LAB|nvidia"
    assert bridge_key("", "COMPANY|nvidia") == "COMPANY|nvidia"


def test_assembly_collapses_to_single_nvidia_node_after_snap():
    ents, rels = _ai_rows()
    sgids = ["edgar10q:NVDA", "technews:nvda", "arxiv:2401.00001"]

    # BEFORE: two separate nvidia nodes; arxiv NOT bridged to the NVDA graph.
    before = resolve_view(AssemblyIndex.from_rows(ents, rels), sgids)
    node_ids = {n["id"] for n in before["nodes"]}
    assert "NVDA" in node_ids and "RESEARCH_LAB|nvidia" in node_ids
    nvda_refs = next(n for n in before["nodes"] if n["id"] == "NVDA")["source_graph_ids"]
    assert "arxiv:2401.00001" not in nvda_refs

    # snap RESEARCH_LAB|nvidia → NVDA, stamp ids, re-assemble.
    peers = [PeerSurface.from_row(r) for r in ents]
    snaps, _ = CrossTypeSnapper().propose(peers)
    snapped_ents = apply_snaps(ents, snaps)
    after = resolve_view(AssemblyIndex.from_rows(snapped_ents, rels), sgids)
    after_ids = {n["id"] for n in after["nodes"]}

    # AFTER: ONE nvidia node (NVDA), the RESEARCH_LAB key is gone, arxiv bridged in.
    assert "NVDA" in after_ids
    assert "RESEARCH_LAB|nvidia" not in after_ids
    nvda_node = next(n for n in after["nodes"] if n["id"] == "NVDA")
    assert "arxiv:2401.00001" in nvda_node["source_graph_ids"]
    assert set(nvda_node["source_graph_ids"]) == set(sgids)


def test_merged_node_label_prefers_master_surface_even_folded_first():
    # Even when the FOLDED RESEARCH_LAB row is indexed first, the
    # merged node's representative label is the master (COMPANY / NVIDIA), not the
    # absorbed surface.
    ents, rels = _ai_rows()
    peers = [PeerSurface.from_row(r) for r in ents]
    snaps, _ = CrossTypeSnapper().propose(peers)
    snapped = apply_snaps(ents, snaps)
    # put a folded RESEARCH_LAB row FIRST to exercise the upgrade path
    folded_first = sorted(snapped, key=lambda r: 0 if r.get("merge_lineage") else 1)
    view = resolve_view(AssemblyIndex.from_rows(folded_first, rels),
                        ["edgar10q:NVDA", "technews:nvda", "arxiv:2401.00001"])
    node = next(n for n in view["nodes"] if n["id"] == "NVDA")
    assert node["label"] == "NVIDIA"
    assert node["node_type"] == "COMPANY"


# ── corrected precision gate + methodology checks ─────────────────────────────
def _synthetic_snaps(n):
    peers = []
    for i in range(n):
        peers.append(PeerSurface(f"Entity{i}", "COMPANY", canonical_id=f"M{i}"))
        peers.append(PeerSurface(f"Entity{i}", "RESEARCH_LAB", canonical_id=None))
    snaps, _ = CrossTypeSnapper().propose(peers)
    assert len(snaps) == n
    return snaps


def test_gate_underpowered_below_100():
    snaps = _synthetic_snaps(50)
    audited = [AuditedSnap(s, AuditResult.AGREED) for s in snaps]
    res = evaluate_gate(audited)
    assert res.verdict is GateVerdict.UNDERPOWERED_HITL
    assert res.n_graded == 50


def test_gate_passes_at_100_perfect():
    snaps = _synthetic_snaps(100)
    audited = [AuditedSnap(s, AuditResult.AGREED) for s in snaps]
    res = evaluate_gate(audited)
    assert res.verdict is GateVerdict.PASS
    assert res.point_precision == 1.0
    assert res.wilson_lb >= 0.95
    assert not res.strict_lb_available  # LB≥0.98 needs n≥190


def test_gate_strict_lb_available_at_190():
    snaps = _synthetic_snaps(190)
    res = evaluate_gate([AuditedSnap(s, AuditResult.AGREED) for s in snaps])
    assert res.verdict is GateVerdict.PASS
    assert res.strict_lb_available
    assert res.wilson_lb >= 0.98


def test_gate_fails_on_low_precision():
    snaps = _synthetic_snaps(100)
    # 10 false merges → point 0.90 < 0.98 → FAIL (not a silent pass).
    verdicts = [AuditResult.DISAGREED] * 10 + [AuditResult.AGREED] * 90
    res = evaluate_gate([AuditedSnap(s, v) for s, v in zip(snaps, verdicts)])
    assert res.verdict is GateVerdict.FAIL
    assert res.point_precision == 0.9


def test_gate_ambiguous_excluded_from_denominator():
    snaps = _synthetic_snaps(102)
    verdicts = [AuditResult.AMBIGUOUS] * 2 + [AuditResult.AGREED] * 100
    res = evaluate_gate([AuditedSnap(s, v) for s, v in zip(snaps, verdicts)])
    assert res.n_graded == 100
    assert res.ambiguous == 2
    assert res.verdict is GateVerdict.PASS


def test_gold_density_empty_vs_active(policy, nvda_peers):
    snaps, _ = CrossTypeSnapper().propose(nvda_peers)
    active = gold_density_readout(nvda_peers, snaps, policy)
    assert active.cross_type_opportunities >= 1
    assert active.status == "Active"
    # a slice with no cross-type opportunity → Empty-slice (not a confirmed null)
    lonely = [PeerSurface("Solo", "COMPANY", canonical_id="S1")]
    empty = gold_density_readout(lonely, [], policy)
    assert empty.cross_type_opportunities == 0
    assert empty.status == "Empty-slice"


def test_normalization_artifact_flagged():
    # "NVIDIA Corp" surface vs "NVIDIA" master → normalized-equal but raw-distinct.
    peers = [
        PeerSurface("NVIDIA", "COMPANY", canonical_id="NVDA"),
        PeerSurface("NVIDIA Corp", "RESEARCH_LAB", canonical_id=None),
    ]
    snaps, _ = CrossTypeSnapper().propose(peers)
    assert len(snaps) == 1
    artifacts = normalization_artifact_scan(snaps)
    assert artifacts
    assert "normalized-equal but raw-distinct" in artifacts[0].concern


def test_dual_corpus_worklist_names_both_entities(nvda_peers):
    snaps, _ = CrossTypeSnapper().propose(nvda_peers)
    work = build_dual_corpus_worklist(snaps)
    assert len(work) == 1
    item = work[0]
    assert item["surface"] == "NVIDIA" and item["surface_type"] == "RESEARCH_LAB"
    assert item["master_canonical_id"] == "NVDA"
    assert "BOTH" in item["instruction"]
    assert item["verdict"] is None


# Suffix normalization is CALLER-INJECTED: loom's snapping.normalize ships an EMPTY suffix policy, so
# these tests inject the realistic entity-form suffix tiers the way a real
# deployment does — via the $LOOM_NORMALIZATION_POLICY_CONFIG env override
# pointed at the test fixture. Exercising the override doubles as coverage that
# the caller-injection path works.
_NORMALIZATION_FIXTURE = (
    pathlib.Path(__file__).resolve().parents[3] / "fixtures" / "normalization_policy.fixture.json"
)


@pytest.fixture(autouse=True)
def _inject_normalization_policy(monkeypatch):
    monkeypatch.setenv(loom_normalize._ENV_OVERRIDE, str(_NORMALIZATION_FIXTURE))
    loom_normalize._load_cached.cache_clear()
    yield
    loom_normalize._load_cached.cache_clear()
