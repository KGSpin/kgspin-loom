"""Non-obviousness scoring for breadth-K ranking.

K (per-level breadth) is ranked by the non-obviousness scorer so a hub entity
that bridges to many source-graphs surfaces the *non-obvious* ones (the discovery
value), not earnings-style noise. See :mod:`kgspin_loom.engine.scoring.obviousness`.
"""

from kgspin_loom.engine.scoring.obviousness import (
    MIN_BASELINE_PAIRS,
    BridgeCandidate,
    ScorerBaselineReport,
    ScorerWeights,
    default_scorer,
    pairwise_discovery_accuracy,
    random_baseline_accuracy,
    rank_bridge_candidates,
    score_bridge,
    scorer_baseline_report,
)

__all__ = [
    "MIN_BASELINE_PAIRS",
    "BridgeCandidate",
    "ScorerBaselineReport",
    "ScorerWeights",
    "default_scorer",
    "pairwise_discovery_accuracy",
    "random_baseline_accuracy",
    "rank_bridge_candidates",
    "score_bridge",
    "scorer_baseline_report",
]
