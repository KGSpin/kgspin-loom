"""Unified retrieval, emitting SurrealQL through an injected store client.

An in-memory rank-bm25 retrieval moves onto the store: one
substrate (BM25 + vector, the lake already has both indexes). The legacy
in-memory index is kept ONLY as the parity baseline (:mod:`legacy_bm25`); the
"swap point: SurrealDB/LanceDB" placeholder dies — LanceDB is not used.

Two isolated proofs, never two variables at once:
  (a) ENGINE PARITY  — legacy rank-bm25 vs SurrealDB BM25-only on a fixed query
      set (Recall@10/@50 delta; catalog any tokenization difference).
  (b) ALGORITHMIC LIFT — SurrealDB BM25-only vs SurrealDB hybrid (BM25+vector),
      isolating the vector contribution.
See :mod:`kgspin_loom.retrieval.benchmark`.
"""

from kgspin_loom.retrieval.profiles import build_node_profiles
from kgspin_loom.retrieval.legacy_bm25 import LegacyBM25Index
from kgspin_loom.retrieval.surreal_retrieval import SurrealRetrieval, hash_embedder

__all__ = [
    "build_node_profiles",
    "LegacyBM25Index",
    "SurrealRetrieval",
    "hash_embedder",
]
