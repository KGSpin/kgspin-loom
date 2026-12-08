"""Tier-1 FUZZY-NAME matcher — opt-in, gated, DETERMINISTIC, calibrated.

Fuzzy uses DETERMINISTIC string algorithms
only (Levenshtein edit distance + Jaro-Winkler similarity) — **NO LLM
dependency**, and no project-management term ("RICE") as a runtime bound. The
bounds are real, deterministic limits: ``Levenshtein ≤ 2`` AND
``Jaro-Winkler ≥ threshold``, with a length floor and a candidate-collision cap.

Thresholds are derived from a CALIBRATION SET (:data:`CALIBRATION_PAIRS`) — the
distribution of similarity scores for true-positive snap pairs (typos / suffix
noise of a real master) vs known-negative collisions (distinct masters with similar
names) — NOT intuition. :func:`calibrate` reports those distributions for the dev
report so the chosen ``fuzzy_min_jaro_winkler`` is auditable.

Tier-1 is GATED: off by default, and its proposed mutations
must pass the Dry-Run Blast-Radius gate before any live-graph write. Fuzzy
only ever *proposes*.
"""

from __future__ import annotations

from kgspin_loom.snapping.config import SNAP_FUZZY_NAME, SnapConfig
from kgspin_loom.snapping.matchers.base import MatchOutcome
from kgspin_loom.snapping.models.resolution import MasterCandidate
from kgspin_loom.snapping.normalize import normalize_for_match


# ── deterministic string metrics (stdlib only) ────────────────────────────────
def levenshtein(a: str, b: str) -> int:
    """Classic edit distance (insert/delete/substitute), iterative two-row DP."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(
                prev[j] + 1,        # deletion
                cur[j - 1] + 1,     # insertion
                prev[j - 1] + (ca != cb),  # substitution
            ))
        prev = cur
    return prev[-1]


def jaro(a: str, b: str) -> float:
    """Jaro similarity in [0, 1]."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    window = max(len(a), len(b)) // 2 - 1
    window = max(window, 0)
    a_match = [False] * len(a)
    b_match = [False] * len(b)
    matches = 0
    for i, ca in enumerate(a):
        lo = max(0, i - window)
        hi = min(i + window + 1, len(b))
        for j in range(lo, hi):
            if not b_match[j] and b[j] == ca:
                a_match[i] = b_match[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    # transpositions
    t = 0
    k = 0
    for i in range(len(a)):
        if a_match[i]:
            while not b_match[k]:
                k += 1
            if a[i] != b[k]:
                t += 1
            k += 1
    t //= 2
    m = matches
    return (m / len(a) + m / len(b) + (m - t) / m) / 3.0


def jaro_winkler(a: str, b: str, *, prefix_scale: float = 0.1, max_prefix: int = 4) -> float:
    """Jaro-Winkler similarity in [0, 1] (Jaro + common-prefix boost)."""
    j = jaro(a, b)
    prefix = 0
    for ca, cb in zip(a[:max_prefix], b[:max_prefix]):
        if ca == cb:
            prefix += 1
        else:
            break
    return j + prefix * prefix_scale * (1.0 - j)


class FuzzyMatcher:
    """Bounded deterministic fuzzy-name matcher (Tier 1, opt-in & gated)."""

    def __init__(self, config: SnapConfig | None = None) -> None:
        self.config = config or SnapConfig()

    def match(self, surface: str, candidates: list[MasterCandidate]) -> MatchOutcome:
        cfg = self.config
        norm = normalize_for_match(surface)
        if len(norm) < cfg.fuzzy_min_surface_len:
            return MatchOutcome(False, reason="fuzzy_surface_too_short")

        # score every exact-key + soft term of every candidate; keep best per master
        best: dict[str, tuple[MasterCandidate, float, int]] = {}
        for cand in candidates:
            terms = [t for t, _ in cand.exact_keys] + list(cand.soft_terms)
            for term in terms:
                nt = normalize_for_match(term)
                if not nt:
                    continue
                dist = levenshtein(norm, nt)
                sim = jaro_winkler(norm, nt)
                if dist <= cfg.fuzzy_max_levenshtein and sim >= cfg.fuzzy_min_jaro_winkler:
                    prior = best.get(cand.canonical_id)
                    if prior is None or sim > prior[1]:
                        best[cand.canonical_id] = (cand, sim, dist)

        if not best:
            return MatchOutcome(
                False,
                reason="fuzzy_below_threshold" if candidates else "no_candidates",
            )
        # frequency cap: ≥2 distinct masters within bound → collision, no snap
        if len(best) > cfg.fuzzy_max_candidate_collision:
            return MatchOutcome(False, reason="fuzzy_ambiguous_collision")

        cand, sim, dist = next(iter(best.values()))
        confidence = round(min(sim, cfg.fuzzy_max_confidence), 4)
        return MatchOutcome(
            True,
            reason=f"fuzzy_name lev={dist} jw={round(sim, 4)}",
            candidate=cand,
            snap_method=SNAP_FUZZY_NAME,
            confidence=confidence,
            similarity=round(sim, 4),
        )


# ── calibration set (thresholds from data, not intuition) ─────────────────────
# (surface, master_name, is_true_positive). TPs: a real typo / suffix-noise of the
# master that SHOULD snap. Negatives: distinct masters with deceptively close names
# that must NOT snap (the false-bridge risk fuzzy introduces).
CALIBRATION_PAIRS: list[tuple[str, str, bool]] = [
    # true positives — same entity, lexical noise
    ("Zephyr Dynmaics", "Zephyr Dynamics", True),   # transposition typo
    ("Helios Therapuetics", "Helios Therapeutics", True),  # transposition
    ("Nimbus Compute Inc.", "Nimbus Compute", True),  # legal suffix (normalizes out)
    ("Acme Robotcs", "Acme Robotics", True),         # deletion typo
    ("Vertex Anaytics", "Vertex Analytics", True),   # deletion typo
    # known negatives — distinct entities, similar surfaces (must stay apart)
    ("Helios Energy", "Helios Therapeutics", False),  # shared first token only
    ("Acme Logistics", "Acme Robotics", False),
    ("Vertex Pharmaceuticals", "Vertex Analytics", False),
    ("Northwind Capital", "Northwind Compute", False),
    ("Apex Bio", "Apex Robotics", False),
]


def calibrate(pairs: list[tuple[str, str, bool]] | None = None) -> dict:
    """Score the calibration set → JW/Levenshtein distributions for TP vs negative.

    Returns the min/mean/max JW for true positives and the max JW among negatives,
    and a *suggested* JW threshold that separates them (mid-gap). The dev report
    quotes this so :data:`SnapConfig.fuzzy_min_jaro_winkler` is justified by data.
    """
    pairs = pairs if pairs is not None else CALIBRATION_PAIRS
    tp, neg = [], []
    for surface, name, is_tp in pairs:
        a, b = normalize_for_match(surface), normalize_for_match(name)
        rec = {"surface": surface, "name": name, "jw": round(jaro_winkler(a, b), 4),
               "lev": levenshtein(a, b)}
        (tp if is_tp else neg).append(rec)
    tp_jw = [r["jw"] for r in tp]
    neg_jw = [r["jw"] for r in neg]
    tp_min = min(tp_jw) if tp_jw else 0.0
    neg_max = max(neg_jw) if neg_jw else 0.0
    suggested = round((tp_min + neg_max) / 2, 4) if tp_jw and neg_jw else None
    return {
        "true_positive": {
            "n": len(tp), "jw_min": tp_min,
            "jw_mean": round(sum(tp_jw) / len(tp_jw), 4) if tp_jw else None,
            "jw_max": max(tp_jw) if tp_jw else None,
            "lev_max": max((r["lev"] for r in tp), default=None),
            "pairs": tp,
        },
        "negative": {
            "n": len(neg), "jw_max": neg_max,
            "jw_mean": round(sum(neg_jw) / len(neg_jw), 4) if neg_jw else None,
            "pairs": neg,
        },
        "separable": (tp_min > neg_max) if (tp_jw and neg_jw) else None,
        "suggested_jw_threshold": suggested,
    }
