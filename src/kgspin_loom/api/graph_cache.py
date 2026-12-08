"""Public graph-cache existence API.

loom's PUBLIC surface for "is this source-graph already in the lake for this
artifact identity?" — the provenance-keyed presence check a live-mode client runs
BEFORE fetching + extracting, so it never re-extracts a document loom already
holds (the query is on the public surface, not internal). The engine logic lives in :func:`kgspin_loom.engine.cache.graph_cache_presence`;
this is the stable, dependency-light entry point (it does not pull the SSE/engine
expansion stack).

Contract:

* in — the cache KEY is the SHARED cross-repo shape
  :class:`kgspin_interface.grow_live.GraphCacheKey` (the tier-2 identity
  triple ``{code_sha, bundle_version, pipeline_version}``), plus a locator
  (``source_graph_id`` and/or ``canonical_key``).
* out — :class:`kgspin_loom.engine.cache.GraphCachePresence` (loom's API response:
  hit/miss + the matched source-graph atoms).

This is a READ. loom performs no fetch/extraction.
"""

from __future__ import annotations

from kgspin_interface.grow_live import GraphCacheKey

from kgspin_loom.engine.cache import GraphCachePresence, graph_cache_presence


class GraphCacheQuery:
    """Public, stateless facade over the provenance-keyed presence query.

    Bind it once to a lake ``client`` (anything exposing ``query(surql, binds)``)
    and call :meth:`presence` / :meth:`exists` per lookup.
    """

    def __init__(self, client) -> None:
        self.client = client

    def presence(
        self,
        key: GraphCacheKey,
        *,
        source_graph_id: str | None = None,
        canonical_key: str | None = None,
    ) -> GraphCachePresence:
        """Full presence result for a :class:`GraphCacheKey` + locator (hit/miss + atoms)."""
        return graph_cache_presence(
            self.client, key,
            source_graph_id=source_graph_id, canonical_key=canonical_key,
        )

    def exists(
        self,
        key: GraphCacheKey,
        *,
        source_graph_id: str | None = None,
        canonical_key: str | None = None,
    ) -> bool:
        """Convenience boolean — True iff a matching source-graph is materialized."""
        return self.presence(
            key, source_graph_id=source_graph_id, canonical_key=canonical_key
        ).exists


__all__ = ["GraphCacheQuery", "GraphCacheKey", "GraphCachePresence", "graph_cache_presence"]
