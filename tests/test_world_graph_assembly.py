"""World-graph assembly capabilities.

Covers the three foundational, domain-agnostic capabilities:

  1. **Focus-narrowing** — bounded BFS subgraph assembly from a caller ``focus``,
     with a per-hop ``node_cap`` applied after a deterministic sort (reproducible),
     and a first-class ``status`` / ``audit_log`` (honest empty on an invalid seed,
     never a crash).
  2. **Entity canonicalization** — conservative (Tier-0 EXACT) dedup that folds
     duplicate surfaces onto one canonical master with ``canonical_id`` +
     ``merge_lineage`` (reversible), plus the pairwise merge-precision gate.
  3. **Domain-agnostic membership gate** — an arbitrary ticker never hard-fails;
     results are structurally labeled (``match_type``); no ``HEALTHCARE_SIC`` residue.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kgspin_loom.build.entity_resolution import (
    build_pairs_from_groups,
    canonicalize_world,
    pairwise_merge_precision,
)
from kgspin_loom.build.world_graph import World, node_id
from kgspin_loom.build.world_graph import serialize_world as struct_serialize
from kgspin_loom.gates import (
    MATCH_EXACT,
    MATCH_FALLBACK,
    MATCH_NONE,
    MembershipGate,
    MembershipSpec,
)
from kgspin_loom.snapping import (
    InMemoryCandidateProvider,
    MasterCandidate,
    SnappingEngine,
)

FIX = Path(__file__).resolve().parent / "fixtures" / "er_ambiguous_pairs.json"
SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "kgspin_loom"

_FIN = {"financial"}  # all assembly tests use a single self-contained lens


def _edge(world: World, s: str, o: str, *, conf: float = 1.0, src: str = "src1",
          ecls: str = "deterministic", s_type: str = "COMPANY", o_type: str = "COMPANY") -> None:
    world.add_edge_record("financial", src, ecls, "m", {
        "subject": s, "subject_type": s_type, "predicate": "links",
        "object": o, "object_type": o_type, "confidence": conf,
        "doc_id": "d", "doc_path": "p", "evidence_text": "",
    })


def _serialize(world: World, **kw) -> dict:
    return struct_serialize(world, lenses=_FIN, valid_lenses=_FIN, **kw)


def _chain() -> World:
    """A → B → C → D linear chain (all financial / deterministic)."""
    w = World()
    _edge(w, "A", "B")
    _edge(w, "B", "C")
    _edge(w, "C", "D")
    return w


def _hub(n_leaves: int = 6) -> World:
    """HUB joined to n leaves with strictly descending edge confidence."""
    w = World()
    for i in range(n_leaves):
        _edge(w, "HUB", f"L{i}", conf=0.9 - i * 0.1)
    return w


# ── focus-narrowing / bounded BFS ─────────────────────────────────────────────
def test_focus_none_returns_full_graph():
    payload = _serialize(_chain(), focus=None)
    assert payload["status"] == "full"
    served = {n["id"] for n in payload["nodes"]}
    assert served == {node_id("COMPANY", s) for s in ("A", "B", "C", "D")}


def test_empty_focus_returns_empty_graph():
    payload = _serialize(_chain(), focus=[])
    assert payload["status"] == "empty"
    assert payload["nodes"] == []
    assert any("honest empty" in line for line in payload["audit_log"])


def test_invalid_seed_is_honest_empty_not_crash():
    payload = _serialize(_chain(), focus=["NO SUCH ENTITY"])
    assert payload["status"] == "empty"
    assert payload["nodes"] == []
    assert payload["stats"]["focus"]["unresolved"] == ["NO SUCH ENTITY"]
    assert any("honest empty" in line for line in payload["audit_log"])


def test_bfs_hop_distance_is_bounded_by_max_hops():
    served1 = {n["id"] for n in _serialize(_chain(), focus=["A"], max_hops=1)["nodes"]}
    assert served1 == {node_id("COMPANY", s) for s in ("A", "B")}
    assert node_id("COMPANY", "C") not in served1  # 2 hops away — excluded
    served2 = {n["id"] for n in _serialize(_chain(), focus=["A"], max_hops=2)["nodes"]}
    assert served2 == {node_id("COMPANY", s) for s in ("A", "B", "C")}


def test_per_hop_node_cap_changes_structure_on_dense_node():
    uncapped = _serialize(_hub(), focus=["HUB"], max_hops=1)
    capped = _serialize(_hub(), focus=["HUB"], max_hops=1, node_cap=2)
    # the cap must change the OUTPUT STRUCTURE, not merely be accepted
    assert len(uncapped["nodes"]) == 7              # HUB + 6 leaves
    assert len(capped["nodes"]) == 3                # HUB + top-2 leaves
    assert capped["stats"]["cap"]["truncated"] is True
    assert capped["stats"]["cap"]["node_cap"] == 2


def test_deterministic_truncation_keeps_highest_confidence_and_is_reproducible():
    a = _serialize(_hub(), focus=["HUB"], max_hops=1, node_cap=2)
    b = _serialize(_hub(), focus=["HUB"], max_hops=1, node_cap=2)
    ids_a = [n["id"] for n in a["nodes"]]
    assert ids_a == [n["id"] for n in b["nodes"]]   # reproducible re-run
    # L0 (conf .9) and L1 (conf .8) are the two highest-confidence neighbors
    assert set(ids_a) == {node_id("COMPANY", s) for s in ("HUB", "L0", "L1")}


def test_focus_accepts_explicit_node_id_and_type_pair():
    by_id = _serialize(_chain(), focus=[node_id("COMPANY", "A")], max_hops=1)
    by_pair = _serialize(_chain(), focus=[("COMPANY", "A")], max_hops=1)
    assert {n["id"] for n in by_id["nodes"]} == {n["id"] for n in by_pair["nodes"]}


# ── entity canonicalization (conservative, reversible) ────────────────────────
def _nvidia_engine() -> SnappingEngine:
    nvidia = MasterCandidate(
        canonical_id="company_master:0001045810", master_type="company_master",
        canonical_surface="NVIDIA Corporation",
        exact_keys=[("NVIDIA Corporation", "name"), ("NVDA", "ticker"),
                    ("0001045810", "cik"), ("NVIDIA GPU", "strong_alias"),
                    ("Team Green Labs", "strong_alias")],
        search_terms=["NVIDIA Corporation", "NVDA", "0001045810", "NVIDIA GPU", "Team Green Labs"],
        variant={"name": "NVIDIA Corporation", "ticker": "NVDA"},
    )
    apple = MasterCandidate(
        canonical_id="company_master:0000320193", master_type="company_master",
        canonical_surface="Apple Inc",
        exact_keys=[("Apple Inc", "name"), ("AAPL", "ticker")],
        search_terms=["Apple Inc", "AAPL", "Apple Corps"],
    )
    return SnappingEngine(InMemoryCandidateProvider([nvidia, apple]))


def test_five_nvidia_duplicates_collapse_to_one_with_full_lineage():
    """5 NVIDIA surfaces from 5 sources → ONE canonical node, 5-id merge_lineage."""
    w = World()
    variants = ["NVIDIA Corporation", "NVDA", "0001045810", "NVIDIA GPU", "Team Green Labs"]
    for i, surface in enumerate(variants):
        _edge(w, surface, "H100", src=f"src{i}", s_type="COMPANY", o_type="COMMERCIAL_OFFERING")
    assert sum(1 for n in w.nodes.values() if n["node_type"] == "COMPANY") == 5

    report = canonicalize_world(w, _nvidia_engine())

    companies = [n for n in w.nodes.values() if n["node_type"] == "COMPANY"]
    assert len(companies) == 1                       # five → one logical NVIDIA
    nv = companies[0]
    assert nv["canonical_id"] == "company_master:0001045810"
    assert nv["label"] == "NVIDIA Corporation"       # canonical surface wins
    assert len(nv["merge_lineage"]) == 5             # ALL source ids retained (reversible)
    assert nv["merge_lineage"] == sorted(nv["merge_lineage"])
    # provenance preserved: one edge per source survives the remap
    assert len(w.edges) == 5
    assert report.merged_away == 4 and report.snapped_nodes == 5


def test_canonicalization_is_conservative_no_false_merge():
    """A soundalike that is not an exact identity key is NEVER merged."""
    w = World()
    _edge(w, "Apple Inc", "iPhone", o_type="COMMERCIAL_OFFERING")
    _edge(w, "Apple Corps", "Records", o_type="COMMERCIAL_OFFERING")
    canonicalize_world(w, _nvidia_engine())
    companies = {n["label"]: n for n in w.nodes.values() if n["node_type"] == "COMPANY"}
    assert set(companies) == {"Apple Inc", "Apple Corps"}      # NOT merged
    assert companies["Apple Inc"]["canonical_id"] == "company_master:0000320193"
    assert companies["Apple Corps"]["canonical_id"] is None    # stayed itself
    assert companies["Apple Corps"]["merge_lineage"] == []


def test_canonicalized_nodes_serialize_with_schema_fields():
    w = World()
    for i, s in enumerate(["NVIDIA Corporation", "NVDA"]):
        _edge(w, s, "H100", src=f"s{i}", o_type="COMMERCIAL_OFFERING")
    canonicalize_world(w, _nvidia_engine())
    payload = _serialize(w, focus=None)
    nv = next(n for n in payload["nodes"] if n["node_type"] == "COMPANY")
    assert nv["canonical_id"] == "company_master:0001045810"
    assert isinstance(nv["merge_lineage"], list) and len(nv["merge_lineage"]) == 2


# ── pairwise merge-precision gate (≥0.98, n + 95% CI, 0 false) ────────────────
def _audit_fixture():
    data = json.loads(FIX.read_text())
    masters = [MasterCandidate(
        canonical_id=m["canonical_id"], master_type=m["master_type"],
        canonical_surface=m["canonical_surface"],
        exact_keys=[tuple(k) for k in m["exact_keys"]],
        search_terms=m["search_terms"], variant=m.get("variant", {}),
    ) for m in data["masters"]]
    return SnappingEngine(InMemoryCandidateProvider(masters)), data["groups"]


def test_merge_precision_meets_gate_on_held_out_ambiguous_sample():
    engine, groups = _audit_fixture()
    pairs = build_pairs_from_groups(groups)
    assert len(pairs) >= 100                          # audit power (n ≥ 100)
    assert any(p["should_merge"] for p in pairs) and any(not p["should_merge"] for p in pairs)
    audit = pairwise_merge_precision(engine, pairs)
    assert audit.precision is not None and audit.precision >= 0.98     # the gate
    assert audit.false_positives == 0 and audit.false_merges == []     # 0 false merges
    assert audit.ci_low is not None and audit.ci_high is not None      # reported with CI
    assert audit.predicted_merges >= 1


def test_pair_generator_is_reproducible():
    _, groups = _audit_fixture()
    assert build_pairs_from_groups(groups) == build_pairs_from_groups(groups)


# ── domain-agnostic membership gate ───────────────────────────────────────────
# Class-code ranges are injected DATA — loom ships no classification
# table; the class NAMES here are the test's own labels.
_CODE_RANGES = {"class_a": ("2830", "2839"), "class_b": ("3841", "3851"),
                "class_c": ("8000", "8099")}


@pytest.fixture
def gate():
    return MembershipGate(MembershipSpec(
        admitted_classes=("class_a", "class_b", "class_c"), code_ranges=_CODE_RANGES))


def test_arbitrary_key_does_not_hard_fail(gate):
    # AAPL: the lake holds a class code (3571) outside the admitted classes. The gate
    # returns an honest non-member verdict, NEVER raising a domain refusal.
    dec = gate.decide("AAPL", lake_lookup=lambda t: {"class_code": "3571", "span_id": "s1", "doc_id": "d1"})
    assert dec.member is False and dec.in_lake is True
    assert dec.match_type == MATCH_EXACT              # exact lake hit, structurally labeled


def test_honest_empty_is_first_class_labeled(gate):
    dec = gate.decide("ZZZZ", lake_lookup=lambda t: None)
    assert dec.member is False and dec.match_type == MATCH_NONE
    assert "fails closed" in dec.reason                # honest empty, not a swallowed None


def test_soft_lead_fallback_is_distinguished_from_exact(gate):
    dec = gate.decide("PFE", lake_lookup=lambda t: None, class_code_fallback=lambda t: "2834")
    assert dec.member is True and dec.class_name == "class_a"
    assert dec.match_type == MATCH_FALLBACK            # soft/fallback lead, not exact


def test_no_healthcare_sic_residue_in_loom_core():
    """AC: grep confirms zero HEALTHCARE_SIC / hardcoded-domain constant in core."""
    offenders = [
        str(p.relative_to(SRC_ROOT))
        for p in SRC_ROOT.rglob("*.py")
        if "HEALTHCARE_SIC" in p.read_text()
    ]
    assert offenders == [], f"HEALTHCARE_SIC residue in: {offenders}"
