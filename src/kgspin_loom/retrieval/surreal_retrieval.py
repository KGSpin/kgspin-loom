"""Unified SurrealDB retrieval — BM25 + vector + RRF hybrid over the span table.

Deprecated; kept for the parity test. A SurQL-emitting retrieval layer that is
NOT part of the store-backed engine; it remains wired into the legacy search
facade ``LoomAPI`` (``_api_loom``). Do NOT build new code against it; new graph
reads go through the GraphStore port.

The node profiles (:mod:`profiles`) are written as ``span`` rows (sentence_text =
profile, embedding = vector, node_id back-ref). Query syntax mirrors spanlake:
the FULLTEXT ``@i@`` match operator + ``search::score`` for BM25, the HNSW
``<|k,ef|>`` knn operator + ``vector::distance::knn()`` for vectors, and
reciprocal-rank fusion to combine them. One substrate; LanceDB not used.
"""

from __future__ import annotations

import hashlib
import math

from kgspin_loom.schemas.contracts import EMBED_DIM, RRF_K


def _span_id(node_id: str) -> str:
    return "prof_" + hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:20]


def hash_embedder(texts: list[str], dim: int = EMBED_DIM) -> list[list[float]]:
    """Deterministic offline embedder (token-hash bag-of-words, L2-normalized).

    For tests + offline demo runs — no model download, fully reproducible. A real
    SentenceTransformer (``real_embedder``) swaps in behind the same signature.
    """
    out: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        for tok in text.lower().split():
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        out.append([x / norm for x in vec])
    return out


def real_embedder(texts: list[str]) -> list[list[float]]:
    """The production embedder — sentence-transformers all-MiniLM-L6-v2 (384-d)."""
    from sentence_transformers import SentenceTransformer

    global _MODEL
    try:
        _MODEL
    except NameError:
        _MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return [[float(x) for x in v] for v in _MODEL.encode(texts, show_progress_bar=False)]


def rrf_fuse(ranked_lists, *, k: int, rrf_k: int = RRF_K):
    """Reciprocal-rank fusion over ranked id lists (ported from spanlake)."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (rrf_k + rank)
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return fused[:k]


class SurrealRetrieval:
    """Retrieval over the loom ``span`` table: BM25, vector, and hybrid."""

    def __init__(self, client, embed_fn=hash_embedder) -> None:
        self.client = client
        self.embed_fn = embed_fn

    # -- index ------------------------------------------------------------
    def index_profiles(self, profiles: list[dict]) -> int:
        """Write one span row per node profile (idempotent on span_id)."""
        texts = [p["profile"] for p in profiles]
        embeddings = self.embed_fn(texts) if texts else []
        rows = []
        for p, emb in zip(profiles, embeddings):
            rows.append({
                "span_id": _span_id(p["node_id"]),
                "doc_id": p["node_id"],
                "node_id": p["node_id"],
                "sentence_text": p["profile"],
                "embedding": [float(x) for x in emb],
                "domains": p.get("domains", []),
                "entity_surfaces": [p["label"]],
                "extraction_method": "world-graph-node-profile",
            })
        return self.client.upsert_spans(rows)

    # -- BM25 -------------------------------------------------------------
    def bm25_search(self, query: str, k: int = 10) -> list[str]:
        terms = list(dict.fromkeys(query.lower().split()))[:8]
        if not terms:
            return []
        match_conds = " OR ".join(f"sentence_text @{i}@ $q{i}" for i in range(len(terms)))
        score_sum = " + ".join(f"(search::score({i}) ?? 0)" for i in range(len(terms)))
        binds = {f"q{i}": t for i, t in enumerate(terms)}
        sql = (
            f"SELECT node_id, {score_sum} AS bm25 FROM span WHERE ({match_conds}) "
            f"ORDER BY bm25 DESC, node_id ASC LIMIT {int(k)};"
        )
        rows = self.client.query(sql, binds)
        return [r["node_id"] for r in rows]

    # -- vector -----------------------------------------------------------
    def vector_search(self, query: str, k: int = 10, *, ef: int = 80) -> list[str]:
        vec = self.embed_fn([query])[0]
        sql = (
            f"SELECT node_id, vector::distance::knn() AS dist FROM span "
            f"WHERE embedding <|{int(k)},{int(ef)}|> $vec ORDER BY dist ASC, node_id ASC;"
        )
        rows = self.client.query(sql, {"vec": [float(x) for x in vec]})
        return [r["node_id"] for r in rows]

    # -- hybrid (RRF) -----------------------------------------------------
    def hybrid_search(self, query: str, k: int = 10, *, overfetch: int = 5, ef: int = 80) -> list[str]:
        fetch = k * overfetch
        bm25 = self.bm25_search(query, fetch)
        vec = self.vector_search(query, fetch, ef=ef)
        fused = rrf_fuse([bm25, vec], k=k)
        return [nid for nid, _ in fused]
