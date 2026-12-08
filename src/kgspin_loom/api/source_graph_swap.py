"""Public manifest source-graph SWAP API.

loom's PUBLIC surface for "supersede a bridge's source-graph in a world-graph
manifest" — the op a live-mode client calls AFTER it re-extracts a bridge's
document under a new provenance triple. The new extraction is a NEW source-graph
for a bridge that already has a materialized one (the OLD pipeline's). Without this
op the view would compose BOTH and show duplicated nodes/edges; with it the manifest
references only the new atom, so :func:`~kgspin_loom.engine.assembly.resolve_view`
composes ONLY the new extraction (no dup, no orphan).

Contract:

* in — ``wg_id`` (the world-graph), ``bridge_key`` (the opaque bridge identity the
  re-extraction targeted), and the ``old`` / ``new`` source-graph ids.
* out — a :class:`SwapResult` receipt (the bridge identity + the manifest's
  superseded ``source_graph_ids``).

This is a WRITE to the manifest store, NOT to the lake: the OLD source-graph stays
in the lake as immutable provenance — it is dropped from THIS
manifest's references, never deleted. loom performs no fetch/extraction here;
the op moves opaque ids/keys only. The atomic read-modify-write
and the fail-fast-on-missing-old contract live in
:meth:`kgspin_loom.engine.manifest_store.ManifestStore.swap_source_graph`; this is
the stable, dependency-light entry point (it does not pull the SSE/engine expansion
stack).
"""

from __future__ import annotations

from dataclasses import dataclass

from kgspin_loom.engine.manifest_store import ManifestStore, SourceGraphSwapError

__all__ = ["SourceGraphSwap", "SwapResult", "SourceGraphSwapError"]


@dataclass(frozen=True)
class SwapResult:
    """The receipt :meth:`SourceGraphSwap.swap` returns — what the manifest now references."""

    wg_id: str
    bridge_key: str
    old_source_graph_id: str
    new_source_graph_id: str
    source_graph_ids: tuple[str, ...]

    def as_dict(self) -> dict:
        return {
            "wg_id": self.wg_id,
            "bridge_key": self.bridge_key,
            "old_source_graph_id": self.old_source_graph_id,
            "new_source_graph_id": self.new_source_graph_id,
            "source_graph_ids": list(self.source_graph_ids),
        }


class SourceGraphSwap:
    """Public, stateless facade over the manifest source-graph supersede op.

    Bind it once to a lake ``client`` (anything exposing the loom client surface
    :meth:`ManifestStore` uses — ``query`` / ``get``) and call :meth:`swap` per
    re-extraction supersede.
    """

    def __init__(self, client) -> None:
        self.store = ManifestStore(client)

    def swap(
        self,
        wg_id: str,
        bridge_key: str,
        old_source_graph_id: str,
        new_source_graph_id: str,
    ) -> SwapResult:
        """Supersede ``old`` with ``new`` for ``bridge_key`` in world-graph ``wg_id``.

        Atomic + fail-fast (see
        :meth:`ManifestStore.swap_source_graph`): a missing world-graph or an
        ``old_source_graph_id`` the manifest does not reference raises
        :class:`SourceGraphSwapError` rather than silently no-op'ing, and the
        manifest is never left torn (old removed, new not added) on failure.
        """
        manifest = self.store.swap_source_graph(
            wg_id, bridge_key, old_source_graph_id, new_source_graph_id
        )
        return SwapResult(
            wg_id=wg_id,
            bridge_key=bridge_key,
            old_source_graph_id=old_source_graph_id,
            new_source_graph_id=new_source_graph_id,
            source_graph_ids=tuple(manifest.source_graph_ids),
        )
