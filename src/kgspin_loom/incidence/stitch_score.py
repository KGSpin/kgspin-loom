"""Handler 3 — stitch-candidate scoring, ``stitch-score/1``.

The contract, implemented exactly: a weighted (generalized) Jaccard
similarity over idf-weighted document-support-rate vectors, a content-keyed total
order, and a recompute-exact explanation payload. Incidence RANKS candidates; only
extracted edges ever render as connections (the badge law). Everything here is
pair-scoped and doc-scoped; no threshold triggers any auto-stitch.

Statistic (§4.3.1), for an unordered graph pair (A, B) over ``e ∈ E(A) ∪ E(B)``::

    idf(e)  = ln( N / df(e) )                 # N, df over the SAME membership∪incidence pop.
    x_G(e)  = idf(e) · n_G(e) / |D(G)|        # idf-weighted document-support RATE
    score   = Σ min(x_A, x_B) / Σ max(x_A, x_B)   # Σmax = Σx_A + Σx_B − Σmin

- **df(e)** = ``len(referencing_documents({e}).document_ids)`` — the sanctioned
  membership∪incidence accessor, store-wide, per-request-scoped to the candidate
  set (indexed, never a collection scan).
- **N** = ``incidence_store_stats().n_reference_docs`` — the maintained store-wide
  aggregate over the SAME population (⇒ ``df ≤ N`` ⇒ ``idf ≥ 0``).
- **n_G(e)** = distinct docs in ``D(G)`` referencing ``e`` via the sanctioned
  surface = ``|referencing_documents({e}).document_ids ∩ D(G)|`` — so edged
  entities are NOT a biased sample (§4.3.0).

Read surface: three sanctioned port reads per pair — one
``incidences_by_documents(D(A) ∪ D(B))`` (candidate discovery), one
``referencing_documents(candidates)`` (df + support), one ``incidence_store_stats()``
(N + revision). All indexed and per-request-scoped — never a scan (§4.3.4.5).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

from kgspin_loom.incidence.stitch_payload import (
    CONTRACT_VERSION,
    Diagnostics,
    GraphStat,
    Stamp,
    StitchScorePayload,
    TermRow,
    ZeroWeightShared,
)


@dataclass(frozen=True)
class GraphRef:
    """A world graph as handler 3 needs it: its id, its doc set ``D(G)``, and its
    in-graph canonical entities (the membership seed for candidate discovery — the
    entities the graph knows via extracted edges, which never enter the incidence
    collection and would otherwise be a biased omission)."""

    graph_id: str
    doc_ids: frozenset[str]
    entity_ids: frozenset[str] = field(default_factory=frozenset)


def _byte_key(canonical_id: str) -> bytes:
    """Ascending **canonical_id byte order** — the fixed, content-keyed summation /
    tie evaluation order (§4.3.2). Byte order (UTF-8), not code-point order, so the
    order is identical to a byte-sorted store index."""
    return canonical_id.encode("utf-8")


def graph_content_key(doc_ids: frozenset[str]) -> str:
    """``graph_key(G)`` — a content hash over the byte-sorted distinct doc_id list of
    ``D(G)`` (§4.3.2 key 4). Derived from doc membership only; independent of
    iteration/insertion/id order."""
    joined = "\n".join(sorted(doc_ids, key=lambda d: d.encode("utf-8")))
    return "gk:" + hashlib.sha256(joined.encode("utf-8")).hexdigest()


def pair_content_key(a_docs: frozenset[str], b_docs: frozenset[str]) -> str:
    """The pair key — the two graph keys sorted and concatenated (§4.3.2 key 4).
    Makes the order total without ever fabricating a semantic distinction."""
    keys = sorted([graph_content_key(a_docs), graph_content_key(b_docs)])
    return f"{keys[0]}|{keys[1]}"


def _idf(n: int, df: int) -> float:
    """``ln(N / df)`` — non-negative on its whole domain because ``df ≤ N``.
    The ``max(0.0, …)`` is belt-and-suspenders: at ``df = N`` it is exactly 0 (the
    desired mega-cap discount, not a hazard); a ``df > N`` could only arise from an
    aggregate-maintenance bug and is floored to a non-negative weight rather than
    silently producing a malformed (negative) contribution."""
    if n <= 0 or df <= 0:
        return 0.0
    return max(0.0, math.log(n / df))


def stitch_score(
    a: GraphRef,
    b: GraphRef,
    store,
    *,
    computed_at: str | None = None,
    resolution_universe_fingerprint: str = "",
    entity_display: dict[str, tuple[str, str]] | None = None,
) -> StitchScorePayload:
    """Score one unordered candidate pair and emit its recompute-exact payload.

    :param store: a ``GraphStore`` exposing ``incidences_by_documents``,
        ``referencing_documents`` and ``incidence_store_stats`` (0.30.0).
    :param entity_display: optional ``canonical_id -> (surface, entity_type)`` for
        the payload's display columns; falls back to the surfaces/types carried on
        the fetched incidences, then to the canonical_id itself.
    """
    d_a, d_b = a.doc_ids, b.doc_ids

    # --- one candidate-discovery read: incidences in either graph's docs -------
    scoped_incidences = store.incidences_by_documents(d_a | d_b)
    display: dict[str, tuple[str, str]] = dict(entity_display or {})
    incidence_ids: set[str] = set()
    for inc in scoped_incidences:
        incidence_ids.add(inc.canonical_id)
        # A best-effort display surface/type from the occurrence payload (the
        # first occurrence is representative; the grain is the pair, not the span).
        if inc.canonical_id not in display and inc.occurrences:
            occ = inc.occurrences[0]
            display.setdefault(inc.canonical_id, (occ.surface, occ.entity_type))

    candidate_ids = frozenset(a.entity_ids | b.entity_ids | incidence_ids)

    # --- one df/support read: the sanctioned membership∪incidence accessor -----
    refs = {
        drs.canonical_id: set(drs.document_ids)
        for drs in store.referencing_documents(candidate_ids)
    }

    # --- one store-aggregate read: N + revision (maintained, O(1), never a scan) -
    stats = store.incidence_store_stats()
    n_total = int(stats.n_reference_docs)
    store_revision = stats.store_revision

    # E(G) = {e : n_G(e) ≥ 1}. Evaluate over E(A) ∪ E(B).
    evaluated: list[str] = []
    for cid in candidate_ids:
        docs = refs.get(cid, set())
        if (docs & d_a) or (docs & d_b):
            evaluated.append(cid)
    evaluated.sort(key=_byte_key)  # ascending canonical_id byte order (§4.3.2)

    size_a = max(len(d_a), 1)  # |D(G)| ≥ 1 by construction; guard div-by-zero
    size_b = max(len(d_b), 1)

    sum_min = 0.0
    sum_x_a = 0.0
    sum_x_b = 0.0
    terms: list[TermRow] = []
    zero_weight: list[ZeroWeightShared] = []
    shared_positive = 0
    corroborated_support = 0

    # Accumulate in the fixed byte order so identical inputs on the same build
    # produce identical bits (§4.3.2 determinism requirement).
    for cid in evaluated:
        docs = refs.get(cid, set())
        df = len(docs)
        docs_a = docs & d_a
        docs_b = docs & d_b
        n_a = len(docs_a)
        n_b = len(docs_b)
        idf = _idf(n_total, df)
        x_a = idf * n_a / size_a
        x_b = idf * n_b / size_b
        sum_x_a += x_a
        sum_x_b += x_b

        is_shared = n_a >= 1 and n_b >= 1
        if is_shared:
            # U (comparator key 3) — raw corroborated doc-support, ALL shared e.
            corroborated_support += min(n_a, n_b)
            contribution = min(x_a, x_b)  # min(·,·) is corroboration (§4.3.1 prop 5)
            sum_min += contribution
            surface, etype = display.get(cid, (cid, ""))
            if idf > 0.0:
                shared_positive += 1  # |S⁺| (comparator key 2)
                terms.append(
                    TermRow(
                        canonical_id=cid,
                        surface=surface,
                        entity_type=etype,
                        df=df,
                        idf=idf,
                        n_a=n_a,
                        n_b=n_b,
                        x_a=x_a,
                        x_b=x_b,
                        contribution=contribution,
                        contributing_docs_a=tuple(
                            sorted(docs_a, key=lambda d: d.encode("utf-8"))
                        ),
                        contributing_docs_b=tuple(
                            sorted(docs_b, key=lambda d: d.encode("utf-8"))
                        ),
                    )
                )
            elif df == n_total and n_total > 0:
                # Shared but ubiquitous: df = N ⇒ idf = 0 ⇒ contributes exactly 0.
                zero_weight.append(
                    ZeroWeightShared(
                        canonical_id=cid, surface=surface, df=df, n_a=n_a, n_b=n_b
                    )
                )

    sum_max = sum_x_a + sum_x_b - sum_min  # the load-bearing identity (§4.3.1)
    score = (sum_min / sum_max) if sum_max > 0.0 else 0.0

    # terms sorted by contribution desc, then canonical_id asc (§4.3.3).
    terms.sort(key=lambda t: (-t.contribution, t.canonical_id.encode("utf-8")))
    zero_weight.sort(key=lambda z: z.canonical_id.encode("utf-8"))

    shared_docs = tuple(sorted(d_a & d_b, key=lambda d: d.encode("utf-8")))

    return StitchScorePayload(
        stamp=Stamp(
            contract_version=CONTRACT_VERSION,
            n=n_total,
            store_revision=store_revision,
            resolution_universe_fingerprint=resolution_universe_fingerprint,
            computed_at=computed_at,
        ),
        graphs=(
            GraphStat(a.graph_id, graph_content_key(d_a), len(d_a), sum_x_a),
            GraphStat(b.graph_id, graph_content_key(d_b), len(d_b), sum_x_b),
        ),
        shared_docs=shared_docs,
        score=score,
        sum_min=sum_min,
        sum_x_a=sum_x_a,
        sum_x_b=sum_x_b,
        terms=tuple(terms),
        zero_weight_shared=tuple(zero_weight),
        diagnostics=Diagnostics(
            containment_a=(sum_min / sum_x_a) if sum_x_a > 0.0 else 0.0,
            containment_b=(sum_min / sum_x_b) if sum_x_b > 0.0 else 0.0,
            d_size_a=len(d_a),
            d_size_b=len(d_b),
        ),
        shared_positive_count=shared_positive,
        corroborated_support=corroborated_support,
        pair_content_key=pair_content_key(d_a, d_b),
    )


# --------------------------------------------------------------------------- #
# The deterministic total order over candidate pairs (§4.3.2).                 #
# --------------------------------------------------------------------------- #
def _order_key(p: StitchScorePayload) -> tuple:
    """Keys 1–3 semantic (score↓, |S⁺|↓, U↓); key 4 (pair content key↑) makes the
    order total. Negated numerics for ascending-sort-to-descending."""
    return (
        -p.score,
        -p.shared_positive_count,
        -p.corroborated_support,
        p.pair_content_key,
    )


def _semantic_key(p: StitchScorePayload) -> tuple:
    """Keys 1–3 only — two payloads equal here are **semantically tied** (§4.3.2):
    they MUST share a displayed rank; key 4 is presentation order, never a winner."""
    return (p.score, p.shared_positive_count, p.corroborated_support)


@dataclass(frozen=True)
class RankedCandidate:
    """A scored pair with its DISPLAYED rank. Ties (equal through semantic keys 1–3)
    share a rank (dense, 1-based); key 4 orders presentation only — never fabricates
    a distinction (the §4.1 residual-guard philosophy: ties are ties)."""

    rank: int
    payload: StitchScorePayload


def rank_candidates(payloads: list[StitchScorePayload]) -> list[RankedCandidate]:
    """Order candidate pairs by the §4.3.2 total order and assign equal-rank to
    semantic ties. Deterministic: same inputs on the same build ⇒ identical output,
    byte for byte."""
    ordered = sorted(payloads, key=_order_key)
    ranked: list[RankedCandidate] = []
    prev_semantic: tuple | None = None
    rank = 0
    for p in ordered:
        sem = _semantic_key(p)
        if sem != prev_semantic:
            rank += 1  # dense rank: a new semantic tier advances the displayed rank
            prev_semantic = sem
        ranked.append(RankedCandidate(rank=rank, payload=p))
    return ranked
