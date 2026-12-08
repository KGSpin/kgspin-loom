"""Regression tests for a set of code-review fixes (L1-L5).

One failing-on-old test per fix:

* **L1** — ``build_world_graph`` can read WITH ``include_membership=True`` so a
  relationship-LESS (orphan) entity survives resolve on the fresh-build path (not just
  ``AssemblyIndex.from_store``). On the light ``GraphQuery()`` read the fake strips
  membership → the orphan vanishes. The
  heavy read is CALLER OPT-IN (``include_membership`` parameter, default off/light —
  the byte-identical default); these tests pin both sides of the flag.
* **L2** — ``InMemoryCandidateProvider`` resolves surfaces off a once-built inverted
  token→master index (shared by the production ``PortCandidateProvider`` path), NOT a
  per-surface whole-store scan. Recall parity is EXACT vs the old blocking predicate; the
  candidate-comparison count drops ≥100x on a ~10k-master synthetic.
* **L3** — a re-dialed ``nonmaster_cluster_tripwire`` changes the merge-policy
  fingerprint (so the snapshot cache does not serve stale telemetry), while the DEFAULT
  tripwire keys the cache byte-identically to before.
* **L4** — a master no longer self-snaps: its own name is its own identity key, and that
  self-referential match must not promote it to CORROBORATED.
* **L5** — an extracted edge whose endpoints fold into the SAME cluster has its evidence
  folded onto the merged node (and counted in stats), not silently dropped.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pathlib

import pytest

from kgspin_loom.snapping import normalize as loom_normalize

sys.path.insert(0, str(Path(__file__).parent))

from kgspin_interface.graph_store import Entity, GraphQuery

from gog_fakes import InMemoryGraphStore, build_store
from kgspin_loom.engine import service
from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.merge_policy import (
    NONMASTER_CLUSTER_TRIPWIRE,
    MergePolicy,
    MergeTier,
    SIGNAL_MASTER_SNAP,
    SIGNAL_NONMASTER_EXACT,
)
from kgspin_loom.snapping.candidates import InMemoryCandidateProvider
from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.models.resolution import MasterCandidate
from kgspin_loom.snapping.normalize import normalize_for_match
from kgspin_loom.snapping.readtime import ReadTimeSnapper


# ── L1 — orphan survives the BUILD path (include_membership on the fresh build) ──
_L1_LAKE = {
    "d1": {
        "entities": [
            {"type": "COMPANY", "surface": "Acme"},
            {"type": "CHIP", "surface": "Widget"},
            {"type": "PERSON", "surface": "Zoe"},  # ORPHAN: listed, never in a rel
        ],
        "rels": [("Acme", "makes", "Widget", "Acme makes the Widget.")],
    },
}


def test_l1_orphan_entity_survives_build_world_graph():
    """The orphan (relationship-less) node renders when the caller OPTS IN to
    membership surfacing (the formerly hard-coded
    heavy read became the caller-facing ``include_membership`` parameter, default
    off). On the default light read it vanishes — pinned below."""
    store = build_store(_L1_LAKE)
    result = service.build_world_graph(
        store, seed="Acme", lens="", n=2, k=5, include_membership=True
    )
    node_ids = {n["id"] for n in result["view"]["nodes"]}
    assert "PERSON|zoe" in node_ids  # attributed via membership, survives resolve


def test_l1_default_build_stays_endpoint_only():
    """The DEFAULT build (no flag) keeps the light ``GraphQuery()`` read — endpoint-only
    attribution, orphan dropped, no membership fields emitted (the byte-identical
    default)."""
    store = build_store(_L1_LAKE)
    result = service.build_world_graph(store, seed="Acme", lens="", n=2, k=5)
    node_ids = {n["id"] for n in result["view"]["nodes"]}
    assert "PERSON|zoe" not in node_ids


def test_l1_regression_guard_light_read_would_drop_the_orphan():
    """Pins the seam the flag toggles: under the light read (no membership) the fake
    strips ``source_doc_ids`` and the orphan is NOT a canonical key of its doc, so it
    never renders; the membership read attributes it."""
    store = build_store(_L1_LAKE)
    light = AssemblyIndex.from_graph_view(store.query(GraphQuery()))
    assert "PERSON|zoe" not in light.source_graphs["d1"].canonical_keys
    heavy = AssemblyIndex.from_graph_view(store.query(GraphQuery(include_membership=True)))
    assert "PERSON|zoe" in heavy.source_graphs["d1"].canonical_keys


# ── L2 — inverted-index candidate-gen: exact recall parity + perf ───────────────
def _old_blocking_reference(masters, surface, surface_type=""):
    """The PRE-L2 linear-scan blocking predicate, verbatim — the parity oracle."""
    from kgspin_loom.snapping.matchers.base import type_compatible

    raw = (surface or "").strip()
    norm = normalize_for_match(raw)
    surface_tokens = set(norm.split())
    out = []
    for m in masters:
        norm_terms = {normalize_for_match(t) for t in m.search_terms}
        toks: set[str] = set()
        for nt in norm_terms:
            toks.update(nt.split())
        seen = (
            raw in m.search_terms
            or (norm and norm in norm_terms)
            or bool(surface_tokens & toks)
        )
        if seen and type_compatible(surface_type, m.master_type):
            out.append(m)
    return out


def _synthetic_masters(n: int) -> list[MasterCandidate]:
    """``n`` company masters. Most carry a UNIQUE name token plus the shared generic
    ``inc`` token — reproducing the pathology (``inc`` blocking admits everyone) AND
    the common case (a distinctive surname touches ~1 master)."""
    out = []
    for i in range(n):
        name = f"Zeta{i} Inc"
        out.append(MasterCandidate(
            canonical_id=f"company_master:{i}",
            master_type="company_master",
            canonical_surface=name,
            exact_keys=[(name, "name")],
            search_terms=[name, f"ZT{i}"],
        ))
    return out


def test_l2_recall_parity_exact_vs_old_predicate():
    """The inverted index returns the EXACT same candidate list (identity + order) as the
    old linear-scan blocking, across distinctive, shared-token, raw, and miss probes."""
    masters = _synthetic_masters(500)
    # add a whitespace-only search term (norm → empty): only the RAW rung can match it,
    # so this exercises the raw-term index the token index cannot represent.
    masters.append(MasterCandidate(
        canonical_id="company_master:ws", master_type="company_master",
        canonical_surface="Space Co", exact_keys=[("Space Co", "name")],
        search_terms=["Space Co", "   "],
    ))
    provider = InMemoryCandidateProvider(masters)
    probes = ["Zeta7 Inc", "ZT42", "inc", "Nonexistent", "zeta7", "   ", "Space Co", ""]
    for surface in probes:
        got = [c.canonical_id for c in provider.candidates(surface)]
        exp = [c.canonical_id for c in _old_blocking_reference(masters, surface)]
        assert got == exp, f"recall parity broke for {surface!r}: {got} != {exp}"


def test_l2_type_filter_parity():
    """Type-incompatible masters are still filtered identically to the old path."""
    masters = [
        MasterCandidate(canonical_id="c:1", master_type="company_master",
                        canonical_surface="Vertex", exact_keys=[("Vertex", "name")],
                        search_terms=["Vertex"]),
        MasterCandidate(canonical_id="k:1", master_type="clinical_master",
                        canonical_surface="Vertex", exact_keys=[("Vertex", "name")],
                        search_terms=["Vertex"]),
    ]
    provider = InMemoryCandidateProvider(masters)
    got = [c.canonical_id for c in provider.candidates("Vertex", surface_type="COMPANY")]
    exp = [c.canonical_id for c in _old_blocking_reference(masters, "Vertex", "COMPANY")]
    assert got == exp


def test_l2_production_port_provider_uses_inverted_index():
    """The production ``PortCandidateProvider`` path delegates to the same
    ``InMemoryCandidateProvider`` — so it inherits the inverted index and returns the
    exact candidate set the old blocking predicate would (brief: 'the production
    PortCandidateProvider path must use it')."""
    from kgspin_loom.snapping.port_candidates import PortCandidateProvider

    store = build_store(_L1_LAKE)
    view = store.query(GraphQuery(include_membership=True))
    # add a master node so there is a real candidate to retrieve
    master = Entity(
        entity_id="company_master:ACME", entity_type="COMPANY", name="Acme",
        master_type="company_master", source_doc_ids=frozenset({"m"}),
    )
    store2 = InMemoryGraphStore(
        list(store._entities.values()) + [master], list(store._details.values())
    )
    view2 = store2.query(GraphQuery(include_membership=True))
    provider = PortCandidateProvider.from_view(view2)
    # the inverted index is the delegated inner provider (production path uses it)
    assert isinstance(provider._inner, InMemoryCandidateProvider)
    assert provider._inner._token_index  # built once, non-empty
    got = [c.canonical_id for c in provider.candidates("Acme", surface_type="COMPANY")]
    exp = [c.canonical_id for c in _old_blocking_reference(provider.masters, "Acme", "COMPANY")]
    assert got == exp == ["company_master:ACME"]


def test_l2_candidate_comparisons_drop_at_least_100x_on_10k():
    """~10k-master synthetic: the old scan does ``surfaces × masters`` candidate
    comparisons; the inverted index examines only the token-sharing masters. Assert a
    ≥100x reduction AND identical snap-candidate sets, plus a wall-clock speedup."""
    N = 10_000
    masters = _synthetic_masters(N)
    provider = InMemoryCandidateProvider(masters)
    # distinctive probes (each touches ~1 master) — the whole-master-build workload
    probes = [f"Zeta{i} Inc" for i in range(0, N, 100)]  # 100 surfaces

    # OLD comparison count = surfaces × masters (one set-intersection per master).
    old_comparisons = len(probes) * N
    # NEW comparison count = masters actually examined (the inverted-index hit set).
    new_comparisons = sum(len(provider.candidates(p)) for p in probes)
    assert new_comparisons > 0
    reduction = old_comparisons / max(new_comparisons, 1)
    assert reduction >= 100, f"only {reduction:.1f}x reduction (need ≥100x)"

    # identical results vs the oracle on the same probes (snap-parity contract)
    for p in probes[:20]:
        got = [c.canonical_id for c in provider.candidates(p)]
        exp = [c.canonical_id for c in _old_blocking_reference(masters, p)]
        assert got == exp

    # wall-clock: the inverted index is materially faster than the linear scan.
    t0 = time.perf_counter()
    for p in probes:
        _old_blocking_reference(masters, p)
    old_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    for p in probes:
        provider.candidates(p)
    new_wall = time.perf_counter() - t1
    # store the numbers on the test for the dev-report capture
    print(f"\n[L2] old_comparisons={old_comparisons} new_comparisons={new_comparisons} "
          f"reduction={reduction:.0f}x | old_wall={old_wall*1e3:.1f}ms new_wall={new_wall*1e3:.1f}ms "
          f"speedup={old_wall/max(new_wall,1e-9):.0f}x")
    assert new_wall < old_wall


# ── L3 — tripwire folds into the cache fingerprint (only when re-dialed) ─────────
def _policy(tier=MergeTier.BALANCED, tripwire=None) -> MergePolicy:
    kw = {"tier_signals": {tier: frozenset({SIGNAL_NONMASTER_EXACT})}, "tier": tier}
    if tripwire is not None:
        kw["nonmaster_cluster_tripwire"] = tripwire
    return MergePolicy(**kw)


def test_l3_default_tripwire_keys_cache_byte_identically():
    """A policy that leaves the tripwire at the module default fingerprints IDENTICALLY
    to one that never touches it — no cache-wide cold-miss."""
    a = _policy()
    b = _policy(tripwire=NONMASTER_CLUSTER_TRIPWIRE)
    assert a.fingerprint() == b.fingerprint()


def test_l3_redialed_tripwire_changes_fingerprint_cross_dial_miss():
    """Re-dialing the tripwire on the SAME view changes the fingerprint, so the snapshot
    cache MISSES across the dial (no stale ``cluster_telemetry`` served) — the shared
    contract test with demo D5."""
    base = _policy()
    redialed = _policy(tripwire=3)
    assert base.fingerprint() != redialed.fingerprint()
    # and re-building the same re-dialed policy HITS (deterministic fingerprint)
    assert redialed.fingerprint() == _policy(tripwire=3).fingerprint()


def test_l3_identity_policy_still_empty_fingerprint():
    """An identity/no-op policy keys the cache with the empty string regardless of the
    tripwire (the byte-identical no-op floor)."""
    ident = MergePolicy(nonmaster_cluster_tripwire=3)  # empty tier_signals → identity
    assert ident.is_identity()
    assert ident.fingerprint() == ""


# ── L4 — a master no longer self-snaps to CORROBORATED ──────────────────────────
def _master_only_store(born=None) -> InMemoryGraphStore:
    master = Entity(
        entity_id="company_master:PFE", entity_type="COMPANY", name="PFIZER INC",
        master_type="company_master", corroboration_status=born,
        source_doc_ids=frozenset({"masters"}),
    )
    return InMemoryGraphStore(entities=[master], details=[])


def test_l4_master_self_snap_is_not_recorded():
    """The master's own name is its own identity key; that self-referential match must
    NOT be recorded as a snap (its ``canonical_id == bridge_key``)."""
    store = _master_only_store()
    view = store.query(GraphQuery(include_membership=True))
    index = AssemblyIndex.from_graph_view(view)
    snapper = ReadTimeSnapper.from_view(view, config=SnapConfig())
    service.snap_world(index, snapper)
    assert "company_master:PFE" not in index.snapped_bridge_keys


def test_l4_born_uncorroborated_master_stays_uncorroborated():
    """A master born UNCORROBORATED must not be inflated to CORROBORATED by self-snap —
    the uniform-trust defect. (On the old code this rendered 'corroborated'.)"""
    store = _master_only_store(born=None)
    view = store.query(GraphQuery(include_membership=True))
    index = AssemblyIndex.from_graph_view(view)
    snapper = ReadTimeSnapper.from_view(view, config=SnapConfig())
    service.snap_world(index, snapper)
    out = resolve_view(index, ["masters"])
    pfe = next(n for n in out["nodes"] if n["id"] == "company_master:PFE")
    assert "master_snap" not in pfe["corroboration_signals"]
    assert pfe["corroboration_status"] == "uncorroborated"


def test_l4_extracted_snap_to_a_different_master_still_records():
    """The narrow criterion (canonical_id == own bridge key) leaves a REAL snap — an
    extracted surface snapping to a DIFFERENT master — untouched."""
    master = Entity(
        entity_id="company_master:PFE", entity_type="COMPANY", name="PFIZER INC",
        master_type="company_master", corroboration_status="authoritative",
        source_doc_ids=frozenset({"masters"}),
    )
    extracted = Entity(
        entity_id="COMPANY|pfizer inc", entity_type="COMPANY", name="PFIZER INC",
        source_doc_ids=frozenset({"edgar:doc1"}),
    )
    store = InMemoryGraphStore(entities=[master, extracted], details=[])
    view = store.query(GraphQuery(include_membership=True))
    index = AssemblyIndex.from_graph_view(view)
    snapper = ReadTimeSnapper.from_view(view, config=SnapConfig())
    service.snap_world(index, snapper)
    # the extracted node snapped to the master (a real cross-node signal) — recorded;
    # the master itself (self-snap) — not.
    assert "COMPANY|pfizer inc" in index.snapped_bridge_keys
    assert index.snapped_bridge_keys["COMPANY|pfizer inc"]["canonical_id"] == "company_master:PFE"
    assert "company_master:PFE" not in index.snapped_bridge_keys


# ── L5 — intra-cluster edge evidence is folded onto the merged node, not dropped ─
def test_l5_intra_cluster_edge_evidence_folded_not_dropped():
    from kgspin_interface.graph_store import (
        EvidenceProvenance,
        RelationshipDetail,
        SourceSpan,
    )

    master = Entity(
        entity_id="company_master:ACME", entity_type="COMPANY", name="Acme",
        master_type="company_master", corroboration_status="authoritative",
        source_doc_ids=frozenset({"m"}),
    )
    a = Entity(entity_id="COMPANY|acme", entity_type="COMPANY", name="Acme",
               source_doc_ids=frozenset({"d1"}))
    b = Entity(entity_id="COMPANY|acme corp", entity_type="COMPANY", name="Acme Corp",
               source_doc_ids=frozenset({"d2"}))
    # an extracted edge BETWEEN the two surfaces of the same company
    rel = RelationshipDetail(
        rel_id="d1::REL::0", subject_id="COMPANY|acme", predicate="rebrands_to",
        object_id="COMPANY|acme corp",
        provenance=EvidenceProvenance(
            source_span=SourceSpan(char_start=0, char_end=10),
            source_sentence="Acme rebrands to Acme Corp.", source_doc_id="d1",
        ),
    )
    store = InMemoryGraphStore(entities=[master, a, b], details=[rel])
    view = store.query(GraphQuery(include_membership=True))
    index = AssemblyIndex.from_graph_view(view)
    snapper = ReadTimeSnapper.from_view(view, config=SnapConfig())
    service.snap_world(index, snapper)

    # BALANCED admits master-snap folds → both extracted surfaces collapse onto the master.
    policy = MergePolicy(
        tier_signals={MergeTier.BALANCED: frozenset({SIGNAL_MASTER_SNAP})},
        tier=MergeTier.BALANCED,
    )
    out = resolve_view(index, ["m", "d1", "d2"], merge_policy=policy)

    # both surfaces collapsed onto the master → the rebrands_to edge became frm == to and
    # is not emitted as an edge...
    edge_keys = {(e["from"], e["predicate"], e["to"]) for e in out["edges"]}
    assert ("company_master:ACME", "rebrands_to", "company_master:ACME") not in edge_keys
    # ...but its evidence is FOLDED onto the merged node and counted in stats (no span lost)
    assert out["stats"].get("intra_cluster_edges_folded", 0) >= 1
    merged = next(n for n in out["nodes"] if n["id"] == "company_master:ACME")
    folded = merged.get("intra_cluster_evidence", [])
    assert any(ev["rel_id"] == "d1::REL::0" for ev in folded)


def test_l5_identity_policy_leaves_view_byte_identical():
    """Under identity/None the intra-cluster fold never fires — no ``intra_cluster_evidence``
    on nodes, no ``intra_cluster_edges_folded`` in stats (byte-identical no-op)."""
    store = build_store(_L1_LAKE)
    idx = AssemblyIndex.from_store(store)
    none_view = resolve_view(idx, list(idx.source_graphs))
    ident_view = resolve_view(idx, list(idx.source_graphs), merge_policy=None)
    assert none_view == ident_view
    assert "intra_cluster_edges_folded" not in none_view["stats"]
    assert all("intra_cluster_evidence" not in n for n in none_view["nodes"])


# Suffix normalization is CALLER-INJECTED: loom's snapping.normalize ships an EMPTY suffix policy, so
# these tests inject the realistic entity-form suffix tiers the way a real
# deployment does — via the $LOOM_NORMALIZATION_POLICY_CONFIG env override
# pointed at the test fixture. Exercising the override doubles as coverage that
# the caller-injection path works.
_NORMALIZATION_FIXTURE = (
    pathlib.Path(__file__).resolve().parents[0] / "fixtures" / "normalization_policy.fixture.json"
)


@pytest.fixture(autouse=True)
def _inject_normalization_policy(monkeypatch):
    monkeypatch.setenv(loom_normalize._ENV_OVERRIDE, str(_NORMALIZATION_FIXTURE))
    loom_normalize._load_cached.cache_clear()
    yield
    loom_normalize._load_cached.cache_clear()
