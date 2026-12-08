"""Holistic confidence scorer — Layer-A composition, independence-dedup, invariants.

Covers:

  * corroboration independence-dedup (3 syndicated copies → 1 corroborator) feeding
    noisy-OR over INDEPENDENT sources;
  * the entity composition ``P_entity = P_exists × P_snap_chain`` (snap-chain decay,
    alias hop ≈0.99 not 1.0);
  * the relationship hard weakest-link cap ``rel ≤ min(endpoint scores)`` (invariant);
  * NULL/missing factor ⇒ conservative (never 1.0);
  * identity-axis only (``verification_status`` never a parameter);
  * compute-once at ``resolve_view`` (score + factors carried) + the reconciliation
    sweep ``stored_score == scorer(stored_factors)``.
"""

from __future__ import annotations

import inspect

import pytest
from gog_fakes import build_index

from kgspin_loom.corroboration import (
    Corroborator,
    dedupe_independent,
    noisy_or,
)
from kgspin_loom.engine import holistic_scorer as hs
from kgspin_loom.engine.assembly import resolve_view
from kgspin_loom.engine.holistic_scorer import (
    ALIAS_SNAP_CONFIDENCE,
    DEFAULT_SOURCE_PRIOR,
    SCORER_VERSION,
    reconcile_view,
    recompute_score,
    score_entity,
    score_relationship,
    snap_chain_confidence,
)


# ---------------------------------------------------------------------------
# Independence-deduplication + noisy-OR
# ---------------------------------------------------------------------------
def test_three_syndicated_copies_collapse_to_one_corroborator():
    """3 syndicated copies (same independence key) → ONE corroborator, max(pᵢ)."""
    copies = [
        Corroborator(independence_key="wire:reuters-q3", p=0.6, label="news:a"),
        Corroborator(independence_key="wire:reuters-q3", p=0.8, label="news:b"),
        Corroborator(independence_key="wire:reuters-q3", p=0.7, label="news:c"),
    ]
    independent = dedupe_independent(copies)
    assert len(independent) == 1
    assert independent[0].p == 0.8  # the strongest single copy (max), not the product


def test_independent_sources_combine_by_noisy_or():
    """Distinct independence keys are independent — noisy-OR raises the combined p."""
    corr = [
        Corroborator(independence_key="edgar:nvda", p=0.5),
        Corroborator(independence_key="arxiv:2401", p=0.5),
        Corroborator(independence_key="ctgov:nct", p=0.5),
    ]
    independent = dedupe_independent(corr)
    assert len(independent) == 3
    # 1 − (1−.5)^3 = 0.875
    assert noisy_or([c.p for c in independent]) == pytest.approx(0.875)


def test_noisy_or_empty_is_zero_and_monotone():
    assert noisy_or([]) == 0.0
    assert noisy_or([0.4]) == pytest.approx(0.4)
    assert noisy_or([0.4, 0.4]) > noisy_or([0.4])  # an extra independent source only raises


def test_syndication_does_not_inflate_existence_vs_one_source():
    """FP-reinforcement guard: 3 copies of one wire story ≯ a single source's score."""
    one = score_entity(corroborators=[Corroborator("wire:x", DEFAULT_SOURCE_PRIOR)])
    three = score_entity(corroborators=[
        Corroborator("wire:x", DEFAULT_SOURCE_PRIOR),
        Corroborator("wire:x", DEFAULT_SOURCE_PRIOR),
        Corroborator("wire:x", DEFAULT_SOURCE_PRIOR),
    ])
    assert one.confidence_score == three.confidence_score
    assert one.factors["independent_corroborator_count"] == 1


# ---------------------------------------------------------------------------
# Entity composition (P_exists × P_snap_chain), snap-chain decay
# ---------------------------------------------------------------------------
def test_entity_no_snap_is_pure_p_exists():
    s = score_entity(corroborators=[Corroborator("edgar:nvda", 0.5), Corroborator("arxiv:1", 0.5)])
    assert s.factors["p_snap_chain"] == 1.0  # no snap → owns its identity directly
    assert s.confidence_score == pytest.approx(0.75)  # noisy-OR(.5,.5), ×1.0


def test_alias_snap_hop_is_099_not_1():
    """An exact/alias identity snap contributes ≈0.99, not 1.0 (borrow across ER bridge)."""
    p, factors = snap_chain_confidence(snap_method="exact:ticker", snap_confidence=1.0)
    assert p == pytest.approx(ALIAS_SNAP_CONFIDENCE)
    assert factors["hops"] == 1
    # the whole entity score is decayed by the snap chain.
    s = score_entity(
        corroborators=[Corroborator("edgar:nvda", 0.5)],
        snap_method="exact:ticker",
        snap_confidence=1.0,
    )
    assert s.confidence_score == pytest.approx(0.5 * ALIAS_SNAP_CONFIDENCE)


def test_fuzzy_snap_hop_is_its_similarity():
    p, _ = snap_chain_confidence(snap_method="fuzzy:name", snap_confidence=0.82)
    assert p == pytest.approx(0.82)


def test_no_corroborator_is_conservative_never_one():
    """NULL/missing factor ⇒ conservative neutral prior, never 1.0 (the rail)."""
    s = score_entity(corroborators=[])
    assert s.confidence_score == DEFAULT_SOURCE_PRIOR
    assert s.confidence_score < 1.0


# ---------------------------------------------------------------------------
# Relationship hard weakest-link cap (the invariant)
# ---------------------------------------------------------------------------
def test_rel_score_never_exceeds_min_endpoint():
    """rel ≤ min(endpoint scores) — the hard weakest-link cap, even with perfect corrob."""
    s = score_relationship(
        endpoint_a_score=0.9,
        endpoint_b_score=0.4,
        corroborators=[Corroborator("a", 1.0), Corroborator("b", 1.0)],
        extraction_confidence=1.0,
    )
    assert s.confidence_score <= min(0.9, 0.4)
    assert s.factors["endpoint_cap"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    "pa,pb,corr,ext",
    [
        (1.0, 1.0, 1.0, 1.0),
        (0.7, 0.3, 0.9, 0.8),
        (0.0, 0.9, 1.0, 1.0),
        (0.5, 0.5, 0.0, 0.0),
        (0.99, 0.01, 1.0, 1.0),
    ],
)
def test_rel_cap_invariant_holds_across_inputs(pa, pb, corr, ext):
    s = score_relationship(
        endpoint_a_score=pa, endpoint_b_score=pb,
        corroborators=[Corroborator("x", corr)],
        extraction_confidence=ext,
    )
    assert s.confidence_score <= min(pa, pb) + 1e-12


def test_rel_missing_extraction_conf_is_conservative():
    s = score_relationship(endpoint_a_score=1.0, endpoint_b_score=1.0)
    assert s.confidence_score < 1.0  # no corrob, no ext conf → conservative default


# ---------------------------------------------------------------------------
# Identity axis ONLY — verification_status is NOT a parameter
# ---------------------------------------------------------------------------
def test_scorer_signatures_exclude_verification_status():
    for fn in (score_entity, score_relationship):
        params = set(inspect.signature(fn).parameters)
        assert "verification_status" not in params, fn.__name__
        assert "verified" not in params, fn.__name__


def test_verification_status_does_not_leak_into_factors():
    s = score_entity(corroborators=[Corroborator("a", 0.5)], born_status="AUTHORITATIVE")
    # born corroboration tier IS recorded as the identity-axis 'authority' factor…
    assert s.factors["authority"] == "authoritative"
    # …but no edge-CLAIM verification axis appears anywhere in the breakdown.
    assert "verification_status" not in s.factors


# ---------------------------------------------------------------------------
# Compute-once at resolve_view + reconciliation sweep
# ---------------------------------------------------------------------------
def _two_doc_index():
    return build_index({
        "edgar:NVDA": {
            "lens": "financial",
            "entities": [
                {"type": "COMPANY", "surface": "NVIDIA", "master_type": "company_master"},
                {"type": "CHIP", "surface": "H100"},
            ],
            "rels": [("NVIDIA", "offers", "H100")],
        },
        "arxiv:1": {
            "lens": "research",
            "entities": [
                {"type": "RESEARCH_LAB", "surface": "NVIDIA"},
                {"type": "CHIP", "surface": "H100"},
            ],
            "rels": [("NVIDIA", "uses", "H100")],
        },
    })


def test_resolve_view_carries_score_and_factors_on_every_node_and_edge():
    view = resolve_view(_two_doc_index(), ["edgar:NVDA", "arxiv:1"])
    assert view["nodes"] and view["edges"]
    for n in view["nodes"]:
        assert 0.0 <= n["confidence_score"] <= 1.0
        assert n["score_factors"]["scorer_version"] == SCORER_VERSION
        assert n["score_factors"]["kind"] == "entity"
        # the discrete tier is KEPT alongside the continuous score (don't replace).
        assert "corroboration_status" in n
    for e in view["edges"]:
        assert 0.0 <= e["confidence_score"] <= 1.0
        assert e["score_factors"]["kind"] == "relationship"


def test_resolve_view_edges_respect_endpoint_cap():
    view = resolve_view(_two_doc_index(), ["edgar:NVDA", "arxiv:1"])
    score_by_id = {n["id"]: n["confidence_score"] for n in view["nodes"]}
    for e in view["edges"]:
        cap = min(score_by_id.get(e["from"], 0.0), score_by_id.get(e["to"], 0.0))
        assert e["confidence_score"] <= cap + 1e-12


def test_reconciliation_sweep_passes_on_fresh_view():
    """stored_score == scorer(stored_factors) for every scored node + edge (no drift)."""
    view = resolve_view(_two_doc_index(), ["edgar:NVDA", "arxiv:1"])
    report = reconcile_view(view)
    assert report["checked"] == len(view["nodes"]) + len(view["edges"])
    assert report["drift_count"] == 0, report["drifts"]


def test_reconciliation_detects_tampered_score_and_audits():
    view = resolve_view(_two_doc_index(), ["edgar:NVDA", "arxiv:1"])
    view["nodes"][0]["confidence_score"] = 0.123456  # tamper

    class _Sink:
        def __init__(self):
            self.records = []

        def append(self, rec):
            self.records.append(rec)

    sink = _Sink()
    report = reconcile_view(view, audit_sink=sink, run_id="run-1")
    assert report["drift_count"] == 1
    assert sink.records and sink.records[0]["kind"] == "score_drift"
    assert sink.records[0]["run_id"] == "run-1"


def test_recompute_score_matches_stored_for_both_kinds():
    ent = score_entity(corroborators=[Corroborator("a", 0.5), Corroborator("b", 0.6)],
                        snap_method="exact:name", snap_confidence=1.0)
    assert recompute_score(ent.factors) == pytest.approx(ent.confidence_score)
    rel = score_relationship(endpoint_a_score=0.8, endpoint_b_score=0.7,
                             corroborators=[Corroborator("a", 0.9)], extraction_confidence=0.85)
    assert recompute_score(rel.factors) == pytest.approx(rel.confidence_score)


def test_calibration_hook_is_pass_through_in_phase1():
    s = score_entity(corroborators=[Corroborator("a", 0.5)], extraction_method="llm")
    assert s.confidence_score == pytest.approx(s.raw_score)  # identity map
    assert s.factors["calibration"]["applied"] == "identity"
    key = s.factors["calibration"]["key"]
    assert set(key) == {"extraction_method", "pipeline_version", "predicate"}
    assert key["extraction_method"] == "llm"
