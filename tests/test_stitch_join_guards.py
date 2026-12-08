"""Unit tests for the world-graph join guards.

Pure / offline. Covers the earned-evidence rule (local mirror of core 788b49e's
rule shape), the provenance-allowlist path, the cross-issuer frequency guard
(boundary K vs K+1, single-pre-pass counts), guard threading through
``join_statistics`` and ``stitch_two_hop``, and the reference-image
re-verify (the pfizer—offers→paxlovid—treats→covid-19 image must survive the
guards on the real fixture set).
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest

from kgspin_loom.stitch.naive_join import (
    Graph,
    JoinGuard,
    JoinPolicy,
    has_intrinsic_casing_evidence,
    join_statistics,
    stitch_two_hop,
    surface_graph_frequency,
)

REPO = Path(__file__).resolve().parents[1]
FIN_FIXTURE = REPO / "tests/fixtures/world_graph_reference/g_PFE-roundF-c5f9968.json"
CORPUS = REPO / "tests/fixtures/clinical"

# A deployment's stitch vocabulary — injected fixture DATA
# (loom ships none of it).
BRIDGE_TYPE = "COMMERCIAL_OFFERING"
FIN_PRED = "offers"
CLIN_PRED = "treats"
GUARD_TYPES = frozenset({"COMMERCIAL_OFFERING"})
PREDICATE_MAPPING = {
    "offers": "offers", "develops": "offers", "sponsors": "offers",
    "markets": "offers", "manufactures": "offers", "funds": "offers",
    "produces": "offers",
}


def _policy(**kw) -> JoinPolicy:
    """JoinPolicy with a deployment's guarded types injected (loom's
    own default is frozenset() — the frequency guard applies to nothing)."""
    kw.setdefault("frequency_guard_types", GUARD_TYPES)
    return JoinPolicy(**kw)


def _stitch(fin, clin, **kw):
    return stitch_two_hop(
        fin, clin,
        bridge_type=BRIDGE_TYPE,
        left_predicate=FIN_PRED,
        right_predicate=CLIN_PRED,
        predicate_mapping=PREDICATE_MAPPING,
        **kw,
    )


# ── earned-evidence rule (T1) ────────────────────────────────────────────────

@pytest.mark.parametrize("surface", [
    "iPhone",                   # camelCase transition
    "AirPods Pro",              # camelCase on a token
    "EPYC",                     # ALLCAPS >= 3
    "REMICADE",                 # ALLCAPS >= 3
    "Paxlovid",                 # single token, capitalized
    "Comirnaty",                # single token, capitalized
    "Biologics",                # single token, capitalized (T2's job, not T1's)
    "Prolene Hernia System",    # capitalized NON-initial tokens
    "DARZALEX FASPRO",          # ALLCAPS tokens
])
def test_casing_evidence_earned(surface):
    assert has_intrinsic_casing_evidence(surface)


@pytest.mark.parametrize("surface", [
    "biologics",                  # lowercase generic
    "equity securities",          # lowercase multi-token generic
    "Equity securities",          # cap-initial-only multi-token: fail CLOSED
    "Cash and cash equivalents",  # the real cross-issuer residue shape
    "Other corporate assets",     # sentence-positional capitalization
    "rsus",                       # lowercase (normalized) generic
    "",                           # empty
    "   ",                        # whitespace only
])
def test_casing_evidence_not_earned(surface):
    assert not has_intrinsic_casing_evidence(surface)


# ── graph builders ───────────────────────────────────────────────────────────

def _financial_graph(issuer: str, offering_text: str) -> Graph:
    return Graph(
        domain=f"financial:{issuer}",
        entities=[
            {"text": issuer, "entity_type": "COMPANY"},
            {"text": offering_text, "entity_type": "COMMERCIAL_OFFERING"},
        ],
        relationships=[
            {"subject": issuer, "predicate": "offers", "object": offering_text},
        ],
    )


def _clinical_graph(drug: str, condition: str) -> Graph:
    return Graph(
        domain="clinical",
        entities=[
            {"text": drug, "entity_type": "COMMERCIAL_OFFERING"},
            {"text": condition, "entity_type": "CONDITION"},
        ],
        relationships=[
            {"subject": drug, "predicate": "treats", "object": condition},
        ],
    )


# ── generic bridge killed (T1 + T2) ──────────────────────────────────────────

def test_generic_bridge_killed_by_earned_evidence():
    """jnj+pfe sharing lowercase 'biologics' — no casing evidence anywhere, so
    the surface may not act as a join key. The node still exists per graph; it
    just doesn't MERGE (reported in blocked_merges, not silently dropped).

    'biologics' folds to 'biologic' under the deterministic plural fold
    (naive_join.py's non-master normalize applies it) — the guard's evidence/frequency lookups
    fold identically, so the block reason is unaffected; only the reported
    bucket LABEL changed from 'biologics' to its folded form.
    """
    jnj = _financial_graph("jnj", "biologics")
    pfe = _financial_graph("pfizer inc.", "biologics")
    guard = JoinGuard.build([jnj, pfe], policy=_policy(), frequency_sources=[jnj, pfe])

    stats = join_statistics(jnj, pfe, guard=guard)
    assert stats.merges_by_type.get("COMMERCIAL_OFFERING") is None
    blocked = dict(stats.blocked_merges["COMMERCIAL_OFFERING"])
    assert "biologic" in blocked
    assert "earned-evidence" in blocked["biologic"]
    # Unguarded legacy call still merges — the guard is the only difference.
    assert join_statistics(jnj, pfe).merges_by_type["COMMERCIAL_OFFERING"] == 1


def test_generic_bridge_killed_by_frequency_despite_casing():
    """'Biologics' (capitalized → casing evidence) in 3 pharma graphs at the
    default K=2 is category vocabulary — excluded regardless of casing.

    Folds to 'biologic' (deterministic plural fold) — see the earned-evidence test
    above for why the bucket LABEL changed but the block LOGIC did not.
    """
    jnj = _financial_graph("jnj", "Biologics")
    pfe = _financial_graph("pfizer inc.", "Biologics")
    mrk = _financial_graph("merck", "Biologics")
    guard = JoinGuard.build(
        [jnj, pfe, mrk], policy=_policy(), frequency_sources=[jnj, pfe, mrk]
    )

    assert guard.generic_exclusions == {"biologic": 3}
    stats = join_statistics(jnj, pfe, guard=guard)
    assert stats.total_merges == 0
    blocked = dict(stats.blocked_merges["COMMERCIAL_OFFERING"])
    assert "frequency-guard" in blocked["biologic"]


def test_mixed_case_generic_bridge_killed_with_tightened_k():
    """jnj 'biologics' + pfe 'Biologics': the capitalized occurrence earns
    casing evidence for the pooled surface, so at K=1 the frequency guard is
    what kills the 2-issuer bridge.

    Folds to 'biologic' (deterministic plural fold) — see the earned-evidence test
    above for why the bucket LABEL changed but the block LOGIC did not.
    """
    jnj = _financial_graph("jnj", "biologics")
    pfe = _financial_graph("pfizer inc.", "Biologics")
    guard = JoinGuard.build(
        [jnj, pfe],
        policy=_policy(frequency_k=1),
        frequency_sources=[jnj, pfe],
    )
    stats = join_statistics(jnj, pfe, guard=guard)
    assert stats.total_merges == 0
    assert guard.generic_exclusions == {"biologic": 2}


# ── legitimate brand join survives ───────────────────────────────────────────

def test_paxlovid_brand_join_survives():
    """Financial side stores 'paxlovid' lowercase (casing destroyed at
    extraction); the clinical 'Paxlovid' occurrence earns the evidence for the
    pooled surface — the legitimate brand join survives both guards."""
    fin = _financial_graph("pfizer inc.", "paxlovid")
    clin = _clinical_graph("Paxlovid", "COVID-19")
    guard = JoinGuard.build([fin, clin], policy=_policy(), frequency_sources=[fin])

    paths = _stitch(fin, clin, guard=guard)
    assert len(paths) == 1
    assert paths[0].render() == "pfizer inc —offers→ paxlovid —treats→ covid-19"

    stats = join_statistics(fin, clin, guard=guard)
    assert stats.merges_by_type["COMMERCIAL_OFFERING"] == 1


def test_guarded_stitch_blocks_evidence_less_bridge():
    """An all-lowercase shared offering does NOT stitch under the guard (and
    does without it — the guard is the only difference)."""
    fin = _financial_graph("pfizer inc.", "vaccines")
    clin = _clinical_graph("vaccines", "influenza")
    assert len(_stitch(fin, clin)) == 1
    guard = JoinGuard.build([fin, clin], policy=_policy(), frequency_sources=[fin])
    assert _stitch(fin, clin, guard=guard) == []


# ── provenance allowlist path ────────────────────────────────────────────────

def test_provenance_allowlist_admits_evidence_less_surface():
    """A gazetteer surface joins without casing evidence; matching is on the
    normalized surface (caller may pass cased gazetteer entries)."""
    fin = _financial_graph("pfizer inc.", "xyzal")
    clin = _clinical_graph("xyzal", "allergic rhinitis")
    blocked = JoinGuard.build([fin, clin], policy=_policy(), frequency_sources=[fin])
    assert _stitch(fin, clin, guard=blocked) == []

    guard = JoinGuard.build(
        [fin, clin],
        policy=_policy(provenance_allowlist=frozenset({"Xyzal"})),
        frequency_sources=[fin],
    )
    paths = _stitch(fin, clin, guard=guard)
    assert len(paths) == 1
    assert paths[0].bridge == "xyzal"


def test_provenance_allowlist_beats_frequency_guard():
    """Curated provenance outranks the frequency heuristic: a real product
    named in many issuers' filings is still one real product."""
    sources = [_financial_graph(i, "iPhone") for i in ("aapl", "foxconn", "qcom")]
    guard = JoinGuard.build(
        sources,
        policy=_policy(provenance_allowlist=frozenset({"iPhone"})),
        frequency_sources=sources,
    )
    assert guard.generic_exclusions == {"iphone": 3}
    assert guard.allows("COMMERCIAL_OFFERING", "iPhone")
    assert guard.block_reason("COMMERCIAL_OFFERING", "iphone") is None


# ── frequency-guard boundary (K vs K+1) ──────────────────────────────────────

def test_frequency_guard_boundary_default_k():
    """Default K=2: a surface in exactly K graphs joins; in K+1 it is excluded."""
    g1 = _financial_graph("a", "Vortexin")
    g2 = _financial_graph("b", "Vortexin")
    g3 = _financial_graph("c", "Vortexin")

    at_k = JoinGuard.build([g1, g2], policy=_policy(), frequency_sources=[g1, g2])
    assert at_k.generic_exclusions == {}
    assert at_k.allows("COMMERCIAL_OFFERING", "Vortexin")

    over_k = JoinGuard.build(
        [g1, g2, g3], policy=_policy(), frequency_sources=[g1, g2, g3]
    )
    assert over_k.generic_exclusions == {"vortexin": 3}
    assert not over_k.allows("COMMERCIAL_OFFERING", "Vortexin")


def test_frequency_guard_k_is_caller_tunable():
    g1 = _financial_graph("a", "Vortexin")
    g2 = _financial_graph("b", "Vortexin")
    strict = JoinGuard.build(
        [g1, g2], policy=_policy(frequency_k=1), frequency_sources=[g1, g2]
    )
    assert strict.generic_exclusions == {"vortexin": 2}
    relaxed = JoinGuard.build(
        [g1, g2], policy=_policy(frequency_k=5), frequency_sources=[g1, g2]
    )
    assert relaxed.generic_exclusions == {}


def test_frequency_guard_applies_only_to_guarded_types():
    """The frequency guard is typed (INJECTED guard types — loom's default is
    empty): a COMPANY surface in many graphs is the same
    real-world company, not category vocabulary."""
    sources = [_financial_graph("Pfizer Inc.", f"Drug{i}") for i in range(3)]
    guard = JoinGuard.build(sources, policy=_policy(), frequency_sources=sources)
    assert "pfizer inc" not in guard.generic_exclusions
    assert guard.allows("COMPANY", "Pfizer Inc.")


def test_surface_graph_frequency_counts_distinct_graphs_once():
    """Duplicate occurrences within one graph count that graph once.

    'biologics'/'Biologics' fold to 'biologic' (deterministic plural fold).
    """
    g = Graph("financial:a", entities=[
        {"text": "Biologics", "entity_type": "COMMERCIAL_OFFERING"},
        {"text": "biologics", "entity_type": "COMMERCIAL_OFFERING"},
        {"text": "jnj", "entity_type": "COMPANY"},
    ])
    counts = surface_graph_frequency(
        [g, _financial_graph("b", "Biologics")], guard_types=GUARD_TYPES
    )
    assert counts["biologic"] == 2
    assert "jnj" not in counts  # COMPANY not a guarded type


def test_frequency_guard_off_without_sources():
    """No frequency_sources → frequency guard disabled (evidence still applies)."""
    fin = _financial_graph("a", "Biologics")
    guard = JoinGuard.build([fin], policy=_policy())
    assert guard.generic_exclusions == {}
    assert guard.allows("COMMERCIAL_OFFERING", "Biologics")
    assert not guard.allows("COMMERCIAL_OFFERING", "biologics-only-lowercase")


# ── reference-image re-verify (optional fixture set, guarded) ────────────────

def _load_w1_fixture_set() -> tuple[Graph, Graph]:
    financial = Graph.from_dict(json.loads(FIN_FIXTURE.read_text()), "financial")
    ents, rels, seen = [], [], set()
    for gp in sorted(glob.glob(str(CORPUS / "*.gold.json"))):
        for t in json.loads(Path(gp).read_text())["mvp_collapsed_triples"]:
            rels.append({"subject": t["subject_text"], "predicate": t["predicate"],
                         "object": t["object_text"]})
            for txt, ty in [(t["subject_text"], t["subject_type"]),
                            (t["object_text"], t["object_type"])]:
                if (ty, txt.lower()) not in seen:
                    seen.add((ty, txt.lower()))
                    ents.append({"text": txt, "entity_type": ty})
    return financial, Graph("clinical", entities=ents, relationships=rels)


@pytest.mark.skipif(not FIN_FIXTURE.exists(), reason="optional reference graph fixture (tests/fixtures/world_graph_reference/) is not present")
@pytest.mark.skipif(not list(CORPUS.glob("*.gold.json")), reason="optional clinical fixture set (tests/fixtures/clinical/) is not present")
def test_acceptance_image_survives_guards():
    """The reference join image (pfizer—offers→paxlovid—treats→covid-19) still
    stitches on the optional reference fixture set with both guards active."""
    financial, clinical = _load_w1_fixture_set()
    guard = JoinGuard.build(
        [financial, clinical], policy=_policy(), frequency_sources=[financial]
    )
    rendered = {p.render() for p in _stitch(financial, clinical, guard=guard)}
    assert any(r.startswith("pfizer inc —offers→ paxlovid —treats→ covid") for r in rendered)


@pytest.mark.skipif(not FIN_FIXTURE.exists(), reason="optional reference graph fixture (tests/fixtures/world_graph_reference/) is not present")
@pytest.mark.skipif(not list(CORPUS.glob("*.gold.json")), reason="optional clinical fixture set (tests/fixtures/clinical/) is not present")
def test_guarded_paths_subset_of_unguarded():
    """Guards only remove paths, never add them; surviving paths are identical
    objects of the unguarded run (O(N) shape unchanged, filter-only)."""
    financial, clinical = _load_w1_fixture_set()
    guard = JoinGuard.build(
        [financial, clinical], policy=_policy(), frequency_sources=[financial]
    )
    unguarded = {p.render() for p in _stitch(financial, clinical)}
    guarded = {p.render() for p in _stitch(financial, clinical, guard=guard)}
    assert guarded <= unguarded
