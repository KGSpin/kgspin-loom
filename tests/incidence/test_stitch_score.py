"""Handler 3, ``stitch-score/1``, the scoring contract.

Covers the exact statistic (a hand-checked score = 1/3 with a mega-cap discounted
to zero), the recompute-exact payload, byte-order determinism, the content-keyed
total order with equal-rank ties, and the §4.3.4 prohibitions.
"""

from __future__ import annotations

import math

import pytest

from kgspin_interface.graph_store import (
    MentionIncidence,
    MentionOccurrence,
    SourceSpan,
)

from kgspin_loom.incidence.stitch_payload import (
    CONTRACT_VERSION,
    Diagnostics,
    GraphStat,
    Stamp,
    StitchScorePayload,
)
from kgspin_loom.incidence.stitch_score import (
    GraphRef,
    RankedCandidate,
    graph_content_key,
    pair_content_key,
    rank_candidates,
    stitch_score,
)
from _fake_store import FakeIncidenceStore


def _inc(doc_id: str, canonical_id: str) -> MentionIncidence:
    return MentionIncidence(
        doc_id=doc_id,
        canonical_id=canonical_id,
        occurrences=(
            MentionOccurrence(
                surface=canonical_id.title(),
                span=SourceSpan(char_start=0, char_end=1),
                entity_type="ORG",
            ),
        ),
        resolution_universe_fingerprint="fp-1",
    )


def _hand_check_store() -> FakeIncidenceStore:
    """Store with N=4 reference docs: a niche 'rare' (df=2), a mega-cap 'mega'
    (df=4=N ⇒ idf 0), and a one-sided 'solo' (df=1, only in A)."""
    store = FakeIncidenceStore()
    store.materialize_incidences("d1", (_inc("d1", "rare"), _inc("d1", "mega")))
    store.materialize_incidences("d2", (_inc("d2", "mega"), _inc("d2", "solo")))
    store.materialize_incidences("d3", (_inc("d3", "rare"), _inc("d3", "mega")))
    store.materialize_incidences("d4", (_inc("d4", "mega"),))
    return store


A = GraphRef("A", frozenset({"d1", "d2"}))
B = GraphRef("B", frozenset({"d3", "d4"}))


# --------------------------------------------------------------------------- #
# the exact statistic — a hand-checked score of 1/3                           #
# --------------------------------------------------------------------------- #
def test_hand_checked_score_is_one_third():
    p = stitch_score(A, B, _hand_check_store(), resolution_universe_fingerprint="fp-1")
    # score = (ln2/2) / ( (ln2+ln4)/2 + ln2/2 − ln2/2 ) = ln2 / (3·ln2) = 1/3.
    assert p.score == pytest.approx(1.0 / 3.0)
    assert p.stamp.n == 4
    assert p.stamp.contract_version == CONTRACT_VERSION
    assert p.stamp.store_revision  # non-empty


def test_only_rare_is_a_positive_term_mega_is_discounted_to_zero():
    p = stitch_score(A, B, _hand_check_store())
    # 'mega' is shared but df = N ⇒ idf = 0 ⇒ zero contribution: never a term,
    # shown in zero_weight_shared (the honesty half of the mega-cap discount).
    assert [t.canonical_id for t in p.terms] == ["rare"]
    assert p.terms[0].df == 2
    assert p.terms[0].idf == pytest.approx(math.log(2))
    assert p.terms[0].n_a == 1 and p.terms[0].n_b == 1
    assert p.terms[0].contributing_docs_a == ("d1",)
    assert p.terms[0].contributing_docs_b == ("d3",)
    assert [z.canonical_id for z in p.zero_weight_shared] == ["mega"]
    assert p.zero_weight_shared[0].df == 4


def test_comparator_keys_match_hand_computation():
    p = stitch_score(A, B, _hand_check_store())
    assert p.shared_positive_count == 1  # |S⁺| = {rare}
    # U = Σ_{e∈S} min(n_A, n_B) = mega:min(2,2)=2 + rare:min(1,1)=1 = 3
    assert p.corroborated_support == 3
    assert p.shared_docs == ()  # D(A) ∩ D(B) is empty


def test_symmetric():
    s_ab = stitch_score(A, B, _hand_check_store()).score
    s_ba = stitch_score(B, A, _hand_check_store()).score
    assert s_ab == s_ba


def test_no_positive_overlap_scores_zero():
    store = FakeIncidenceStore()
    store.materialize_incidences("d1", (_inc("d1", "onlyA"),))
    store.materialize_incidences("d9", (_inc("d9", "onlyB"),))
    p = stitch_score(GraphRef("A", frozenset({"d1"})),
                     GraphRef("B", frozenset({"d9"})), store)
    assert p.score == 0.0
    assert p.terms == ()


# --------------------------------------------------------------------------- #
# recompute-exact (the R8 verification contract, §4.3.3)                       #
# --------------------------------------------------------------------------- #
def test_payload_recomputes_the_score_exactly():
    p = stitch_score(A, B, _hand_check_store())
    # An auditor recomputes Σmin from the term contributions and the identity.
    sum_min = sum(t.contribution for t in p.terms)
    assert sum_min == pytest.approx(p.sum_min)
    sum_max = p.sum_x_a + p.sum_x_b - p.sum_min
    recomputed = (sum_min / sum_max) if sum_max > 0 else 0.0
    assert recomputed == pytest.approx(p.score)
    # And term-level: x_a = idf · n_a / |D(A)|, exactly.
    t = p.terms[0]
    assert t.x_a == pytest.approx(t.idf * t.n_a / p.diagnostics.d_size_a)


# --------------------------------------------------------------------------- #
# determinism — byte-order summation, stable across runs (§4.3.2)             #
# --------------------------------------------------------------------------- #
def test_score_is_bit_identical_across_runs():
    p1 = stitch_score(A, B, _hand_check_store())
    p2 = stitch_score(A, B, _hand_check_store())
    assert p1.score == p2.score
    assert repr(p1.score) == repr(p2.score)  # identical bits
    assert p1.pair_content_key == p2.pair_content_key


def test_pair_content_key_is_order_independent_and_content_derived():
    assert pair_content_key(A.doc_ids, B.doc_ids) == pair_content_key(B.doc_ids, A.doc_ids)
    assert graph_content_key(frozenset({"d1", "d2"})) == graph_content_key(
        frozenset({"d2", "d1"})
    )


# --------------------------------------------------------------------------- #
# the total order + equal-rank ties (§4.3.2)                                   #
# --------------------------------------------------------------------------- #
def _payload(score, sp, u, key) -> StitchScorePayload:
    g = GraphStat("g", "k", 1, 0.0)
    return StitchScorePayload(
        stamp=Stamp(CONTRACT_VERSION, 1, "r", "fp"),
        graphs=(g, g),
        shared_docs=(),
        score=score,
        sum_min=0.0,
        sum_x_a=0.0,
        sum_x_b=0.0,
        terms=(),
        zero_weight_shared=(),
        diagnostics=Diagnostics(0.0, 0.0, 1, 1),
        shared_positive_count=sp,
        corroborated_support=u,
        pair_content_key=key,
    )


def test_ranking_orders_by_semantic_keys_then_presentation():
    hi = _payload(0.9, 3, 5, "k-z")
    mid = _payload(0.5, 2, 4, "k-a")
    lo = _payload(0.1, 1, 1, "k-a")
    ranked = rank_candidates([lo, hi, mid])
    assert [r.payload.score for r in ranked] == [0.9, 0.5, 0.1]
    assert [r.rank for r in ranked] == [1, 2, 3]


def test_semantic_ties_share_a_rank_key4_is_presentation_only():
    # Equal through keys 1–3 (score, |S⁺|, U) but different pair content keys ⇒
    # SAME displayed rank; key 4 only orders presentation (never a winner).
    t1 = _payload(0.5, 2, 4, "k-zzz")
    t2 = _payload(0.5, 2, 4, "k-aaa")
    below = _payload(0.5, 2, 3, "k-000")  # lower U ⇒ a new tier
    ranked = rank_candidates([t1, t2, below])
    ranks = {r.payload.pair_content_key: r.rank for r in ranked}
    assert ranks["k-aaa"] == ranks["k-zzz"] == 1  # tied ⇒ equal rank
    assert ranks["k-000"] == 2
    # presentation order among the tie is key-4 ascending, deterministic.
    top_two = [r.payload.pair_content_key for r in ranked if r.rank == 1]
    assert top_two == ["k-aaa", "k-zzz"]


# --------------------------------------------------------------------------- #
# §4.3.4 prohibitions (structural guards)                                     #
# --------------------------------------------------------------------------- #
def test_score_is_bounded_never_a_probability_shape():
    p = stitch_score(A, B, _hand_check_store())
    assert 0.0 <= p.score <= 1.0  # a bounded similarity RANK, not "% related"


def test_payload_carries_no_connection_or_edge_surface():
    # Never renders as connection (§4.3.4.1): the payload has no edge/node/connect
    # field, and the discounted-mega note uses reference language, not connection.
    d = stitch_score(A, B, _hand_check_store()).as_dict()
    flat = repr(d).lower()
    assert "edge" not in flat and "connect" not in flat
    assert "draw" not in flat


def test_no_threshold_or_autostitch_surface_exists():
    # Never auto-stitch (§4.3.4.2): there is no threshold parameter and the ranked
    # result exposes only (rank, payload) — no "accept"/"stitch"/"join" action.
    import inspect

    assert "threshold" not in inspect.signature(stitch_score).parameters
    assert set(RankedCandidate.__dataclass_fields__) == {"rank", "payload"}
