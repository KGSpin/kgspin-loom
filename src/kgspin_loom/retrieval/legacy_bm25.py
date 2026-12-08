"""Legacy in-memory rank-bm25 index — the PARITY BASELINE only.

Ported from an internal prototype (an in-memory retrieval: ``BM25Okapi`` over per-node profile tokens, the
same regex tokenizer + stopword list). It is retained ONLY so the engine-
parity proof can compare it against the SurrealDB BM25 engine before it is
discarded. New retrieval runs on SurrealDB (:mod:`surreal_retrieval`).
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by does do for from has have how in is it its of on"
    " or that the their this to was were what when where which who with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class LegacyBM25Index:
    """In-memory BM25Okapi over per-node profile text (the swap-point baseline)."""

    backend = "in-memory rank-bm25 (legacy parity baseline)"

    def __init__(self, profiles: list[dict]) -> None:
        from rank_bm25 import BM25Okapi

        self.node_ids = [p["node_id"] for p in profiles]
        self._by_id = {p["node_id"]: p for p in profiles}
        self._corpus_tokens = [tokenize(p["profile"]) for p in profiles]
        self.bm25 = BM25Okapi(self._corpus_tokens) if self._corpus_tokens else None

    def query(self, text: str, k: int = 10) -> list[tuple[str, float]]:
        """Top-k ``(node_id, score)`` for ``text``. Ties break on node_id."""
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(text))
        ranked = sorted(zip(self.node_ids, scores), key=lambda p: (-p[1], p[0]))
        return [(nid, float(s)) for nid, s in ranked if s > 0.0][:k]
