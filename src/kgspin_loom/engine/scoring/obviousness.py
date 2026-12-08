"""Non-obviousness scorer for breadth-K ranking.

Breadth-K dictates the discovery outcome (it picks which adjacent source-graphs
get stitched), so a miscalibrated scorer would make the world-graph an artifact of
the scorer's failure modes rather than the data's topology. This module makes the
scorer **falsifiable**:

* **The numeric metric** is :func:`score_bridge` — a deterministic, no-LLM
  weighted sum over four signals (defined below). Higher = more worth surfacing.
* **The baseline to beat** is **random-K selection** (not "the scorer vs itself",
  which is circular). The headline metric is **pairwise discovery accuracy**: over
  a labeled set of (discovery, obvious) candidate pairs, the fraction where the
  scorer ranks the discovery bridge above the obvious one. Random selection scores
  ~0.5 in expectation; the scorer must beat that by a practically-significant
  margin (:func:`scorer_baseline_report`). Breadth-K may NOT become the live
  discovery gate until this passes — the engine accepts an injected scorer so a
  failing baseline can fall back to a documented default.

The four signals (each in [0,1], deterministic):

1. **cross_lens** — the candidate source-graph is a *different lens* than the one
   we bridge from (financial→research is THE discovery; same-lens is obvious). The
   dominant signal, by design.
2. **bridge_specificity** — ``1/document_frequency`` of the bridge entity. A rare
   shared entity is discriminating; a giant hub (in many graphs) is obvious/noisy
   and is also the poison-hub risk — so it is *down*-weighted, not up.
3. **novelty** — the fraction of the candidate's canonical entities not already in
   the assembled world (it brings genuinely new information).
4. **technical_bridge** — the bridge is a non-master technical entity (a CHIP, a
   METHOD) rather than a registered master (a COMPANY). Bridging two filings on
   the same company is obvious; bridging a filing to a paper through a shared chip
   is not.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class ScorerWeights:
    """Signal weights (config, not magic numbers in the loop). cross_lens dominates."""

    cross_lens: float = 4.0
    technical_bridge: float = 1.5
    specificity: float = 2.0
    novelty: float = 1.5


DEFAULT_WEIGHTS = ScorerWeights()


@dataclass
class BridgeCandidate:
    """A scored candidate: stitch ``to_source_graph_id`` via ``canonical_key``."""

    from_source_graph_id: str
    to_source_graph_id: str
    canonical_key: str
    depth: int
    score: float
    signals: dict
    reason: str


def _specificity(document_frequency: int) -> float:
    """Rarity of the bridge entity → [0,1]; rarer (lower df) scores higher.

    ``1/df`` smoothed: a bridge by definition has df ≥ 2 (it is shared). df=2 →
    0.5, df=5 → 0.2, a 50-graph hub → 0.02 (down-weighted as obvious/noisy).
    """
    df = max(2, int(document_frequency))
    return 1.0 / df


def score_bridge(
    index,
    from_source_graph_id: str,
    to_source_graph_id: str,
    canonical_key: str,
    *,
    depth: int = 1,
    known_keys: frozenset[str] | set[str] | None = None,
    weights: ScorerWeights = DEFAULT_WEIGHTS,
) -> BridgeCandidate:
    """Score one bridge candidate (the numeric non-obviousness metric).

    ``known_keys`` is the canonical-key set already in the assembled world (for
    the novelty signal); ``index`` is the :class:`~kgspin_loom.engine.assembly.AssemblyIndex`.
    """
    known = set(known_keys or ())
    from_sg = index.source_graphs.get(from_source_graph_id)
    to_sg = index.source_graphs.get(to_source_graph_id)
    from_lens = from_sg.lens if from_sg else ""
    to_lens = to_sg.lens if to_sg else ""

    cross_lens = 1.0 if (from_lens and to_lens and from_lens != to_lens) else 0.0

    df = index.document_frequency(canonical_key)
    specificity = _specificity(df)

    to_keys = to_sg.canonical_keys if to_sg else frozenset()
    novelty = (len(set(to_keys) - known) / len(to_keys)) if to_keys else 0.0

    meta = index.key_meta.get(canonical_key, {})
    technical = 1.0 if not meta.get("master_type") else 0.0

    signals = {
        "cross_lens": cross_lens,
        "bridge_specificity": round(specificity, 4),
        "novelty": round(novelty, 4),
        "technical_bridge": technical,
        "document_frequency": df,
    }
    score = (
        weights.cross_lens * cross_lens
        + weights.specificity * specificity
        + weights.novelty * novelty
        + weights.technical_bridge * technical
    )
    fired = []
    if cross_lens:
        fired.append(f"cross-lens ({from_lens}→{to_lens})")
    if technical:
        fired.append(f"technical bridge ({meta.get('entity_type', '?')})")
    fired.append(f"specificity df={df}")
    fired.append(f"novelty={signals['novelty']}")
    reason = "non-obvious: " + " + ".join(fired)
    return BridgeCandidate(
        from_source_graph_id=from_source_graph_id,
        to_source_graph_id=to_source_graph_id,
        canonical_key=canonical_key,
        depth=depth,
        score=round(score, 4),
        signals=signals,
        reason=reason,
    )


def default_scorer(
    index,
    from_source_graph_id: str,
    to_source_graph_id: str,
    canonical_key: str,
    *,
    depth: int = 1,
    known_keys: frozenset[str] | set[str] | None = None,
    weights: ScorerWeights = DEFAULT_WEIGHTS,
) -> BridgeCandidate:
    """The documented FALLBACK scorer used when the non-obviousness baseline has
    NOT passed the gate.

    Breadth-K may not go live on the non-obviousness scorer until its baseline
    passes; until then the engine ranks by **bridge specificity (rarity) only** —
    deterministic and defensible, but explicitly NOT a discovery gate (it claims
    no cross-lens / novelty signal). Same signature as :func:`score_bridge` so the
    engine swaps them transparently.
    """
    df = index.document_frequency(canonical_key)
    spec = _specificity(df)
    return BridgeCandidate(
        from_source_graph_id=from_source_graph_id,
        to_source_graph_id=to_source_graph_id,
        canonical_key=canonical_key,
        depth=depth,
        score=round(spec, 4),
        signals={"bridge_specificity": round(spec, 4), "document_frequency": df,
                 "fallback": 1.0},
        reason=f"default fallback (non-obviousness gate not passed): specificity df={df}",
    )


def rank_bridge_candidates(candidates: list[BridgeCandidate]) -> list[BridgeCandidate]:
    """Rank candidates by score desc, deterministic tiebreak (stable, reproducible).

    Tiebreak order: score desc, then canonical_key, then to_source_graph_id — a
    total order, so the breadth-K cut is never DB/index-return-order dependent
    (a capped frontier must be a deterministic ranking).
    """
    return sorted(
        candidates,
        key=lambda c: (-c.score, c.canonical_key, c.to_source_graph_id),
    )


# ---------------------------------------------------------------------------
# Falsifiable baseline harness: scorer vs random-K.
# ---------------------------------------------------------------------------


def pairwise_discovery_accuracy(pairs: list[tuple[float, float]]) -> float:
    """Fraction of (discovery_score, obvious_score) pairs where discovery > obvious.

    The headline metric. 1.0 = the scorer always ranks the discovery bridge above
    the obvious one; 0.5 = no better than chance. A tie counts as 0.5 (no credit).
    """
    if not pairs:
        return 0.0
    wins = 0.0
    for discovery, obvious in pairs:
        if discovery > obvious:
            wins += 1.0
        elif discovery == obvious:
            wins += 0.5
    return round(wins / len(pairs), 4)


def random_baseline_accuracy(n_pairs: int, *, seed: int = 13, trials: int = 200) -> float:
    """Empirical pairwise accuracy of RANDOM-K selection over ``n_pairs`` pairs.

    Random selection assigns each candidate a uniform score; averaged over
    ``trials`` seeded draws this converges to ~0.5. Computed (not assumed) so the
    baseline is reproducible and the margin is honest.
    """
    if n_pairs <= 0:
        return 0.0
    rng = random.Random(seed)
    total = 0.0
    for _ in range(trials):
        pairs = [(rng.random(), rng.random()) for _ in range(n_pairs)]
        total += pairwise_discovery_accuracy(pairs)
    return round(total / trials, 4)


# Power floor: the baseline cannot PASS on too few pairs —
# n=1 would otherwise self-pass. Mirrors the audit's MIN_AUDIT_N discipline: about
# 20 obvious-vs-discovery pairs.
MIN_BASELINE_PAIRS = 20


@dataclass
class ScorerBaselineReport:
    """The falsifiable baseline readout (written to disk by the Task-7 benchmark)."""

    n_pairs: int
    scorer_accuracy: float
    random_baseline: float
    margin: float
    passes: bool
    min_margin: float
    underpowered: bool = False
    min_pairs: int = MIN_BASELINE_PAIRS
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "n_pairs": self.n_pairs,
            "scorer_accuracy": self.scorer_accuracy,
            "random_baseline": self.random_baseline,
            "margin": self.margin,
            "min_margin": self.min_margin,
            "min_pairs": self.min_pairs,
            "underpowered": self.underpowered,
            "passes": self.passes,
            "note": self.note,
        }


def scorer_baseline_report(
    pairs: list[tuple[float, float]], *, min_margin: float = 0.25, seed: int = 13
) -> ScorerBaselineReport:
    """Compare the scorer's pairwise accuracy to the random-K baseline.

    ``passes`` iff ``scorer_accuracy - random_baseline >= min_margin`` **and** the
    sample meets the :data:`MIN_BASELINE_PAIRS` power floor — a practical-
    significance gate with a minimum-n guard (so n=1 cannot self-pass). Breadth-K
    stays gated on this until it passes.
    """
    scorer_acc = pairwise_discovery_accuracy(pairs)
    baseline = random_baseline_accuracy(len(pairs), seed=seed)
    margin = round(scorer_acc - baseline, 4)
    underpowered = len(pairs) < MIN_BASELINE_PAIRS
    passes = (margin >= min_margin) and not underpowered
    if underpowered:
        note = (f"UNDERPOWERED: {len(pairs)} pairs < {MIN_BASELINE_PAIRS} — the gate "
                "cannot pass; collect more labeled pairs.")
    else:
        note = (
            "pairwise discovery accuracy vs random-K baseline over labeled "
            "obvious-vs-discovery pairs; passes = margin >= min_margin AND "
            f"n >= {MIN_BASELINE_PAIRS} (practical significance + power floor)"
        )
    return ScorerBaselineReport(
        n_pairs=len(pairs),
        scorer_accuracy=scorer_acc,
        random_baseline=baseline,
        margin=margin,
        passes=passes,
        min_margin=min_margin,
        underpowered=underpowered,
        note=note,
    )
