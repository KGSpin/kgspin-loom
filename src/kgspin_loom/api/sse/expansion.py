"""Stateless, resumable SSE expansion stream.

Expansion is incremental and streamed by level. The stream itself is **stateless**
because the frontier (``unexpanded_bridges``) lives IN the manifest record
(no in-memory expansion cursor): the server
streams a level, persists the manifest, and can pause between levels; **any worker
resumes** a build by reading the frontier from the database (survives restarts /
rolling deploys). "Expand one more level" (N+1) is the same code path against the
persisted frontier.

This module is framework-agnostic: :meth:`ResumableExpansionStream.stream` yields
SSE-formatted strings (``event:``/``data:`` frames). A caller wires it to any
streaming HTTP response. The connection-lifecycle requirement is
honored two ways: the generator releases its work immediately on
``GeneratorExit`` (a dropped client → no orphaned worker), and because the
frontier is persisted the dropped build is *resumable, not lost*.

Serving config: SSE connections live
for minutes. The local serving stack must keep them open:

* uvicorn: ``--timeout-keep-alive`` ≥ :data:`SSE_IDLE_TIMEOUT_SECONDS` so an idle
  long-lived stream is not reaped between levels.
* emit a keep-alive comment (:func:`keepalive_comment`) every
  :data:`KEEPALIVE_INTERVAL_SECONDS` so proxies / the browser ``EventSource`` see
  traffic during a slow level.
* the route MUST send ``Content-Type: text/event-stream`` and
  ``Cache-Control: no-cache`` and disable response buffering.

Full ALB/ingress/K8s idle-timeout + connection-draining topology is **not
implemented** here (the requirement is recorded; production infrastructure is
not built in this package).
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import AsyncIterator, Iterator

from kgspin_interface.grow_live import FrontierToken, NeedsFetchEvent
from kgspin_interface.provenance import ProvenanceTriple

from kgspin_loom.engine.cache import materialize_snapshot
from kgspin_loom.engine.expansion import ExpansionEngine
from kgspin_loom.engine.manifest_store import ManifestStore
from kgspin_loom.models.manifest import STATUS_BOUNDED, STATUS_COMPLETE

logger = logging.getLogger("kgspin_loom.api.sse.expansion")

# loom-local SSE stream-control event names (the start/level/done/paused/error
# frames are loom's OWN stream protocol — distinct from the cross-repo grow-live
# CONTENT events, which are discriminated on ``event_type`` and defined once in
# kgspin-interface). ``needs_fetch`` IS a grow-live content event (NeedsFetchEvent).
EVENT_NEEDS_FETCH = "needs_fetch"
EVENT_PAUSED = "paused"

# Keep-alive cadence + idle timeout the local serving stack must honor (config,
# not magic literals — a caller's uvicorn/EventSource settings reference these).
KEEPALIVE_INTERVAL_SECONDS = 15
SSE_IDLE_TIMEOUT_SECONDS = 120


def sse_event(data: dict, *, event: str | None = None, event_id: str | None = None) -> str:
    """Format one SSE frame: optional ``id:``/``event:`` + a JSON ``data:`` line."""
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    if event is not None:
        lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(data, separators=(',', ':'), sort_keys=True)}")
    return "\n".join(lines) + "\n\n"


def keepalive_comment() -> str:
    """An SSE comment frame — keeps proxies/EventSource alive during a slow level."""
    return ": keepalive\n\n"


def _frontier_digest(manifest) -> str:
    """Deterministic, server-minted opaque cursor over the persisted frontier.

    Pure over the frontier content (no wall-clock) so it is stable across
    workers/restarts. The client treats it as a black box and echoes it back; the
    server always resumes from its OWN persisted frontier (the server
    owns the cursor, the digest is integrity metadata — never a client instruction).
    """
    f = manifest.frontier
    payload = json.dumps(
        {
            "wg_id": manifest.wg_id,
            "unexpanded": sorted(
                (
                    b.get("canonical_key", ""),
                    int(b.get("depth", 0)),
                    b.get("from_source_graph_id", ""),
                )
                for b in f.unexpanded_bridges
            ),
            "expanded": sorted(f.expanded_keys),
            "depth_reached": f.depth_reached,
        },
        sort_keys=True, separators=(",", ":"),
    )
    return "ft" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def mint_frontier_token(
    manifest, *, origin_bridge_key: str | None = None, pending: int | None = None
) -> FrontierToken:
    """Mint the shared :class:`~kgspin_interface.grow_live.FrontierToken` for a manifest.

    The opaque ``token`` is the server-minted frontier digest; ``depth`` /
    ``pending`` / ``origin_bridge_key`` are the advisory display context the calling
    application renders. ``pending`` defaults to the live unexpanded-queue size.
    """
    f = manifest.frontier
    return FrontierToken(
        token=_frontier_digest(manifest),
        depth=f.depth_reached,
        pending=len(f.unexpanded_bridges) if pending is None else pending,
        origin_bridge_key=origin_bridge_key,
    )


def _coerce_triple(prov: dict | None) -> ProvenanceTriple | None:
    """Build a :class:`ProvenanceTriple` from a gap record's provenance dict.

    Returns None for a missing/partial/invalid identity so a needs_fetch still
    emits (without a pinned triple) rather than failing the whole stream.
    """
    if not prov:
        return None
    try:
        return ProvenanceTriple(
            code_sha=prov["code_sha"],
            bundle_version=prov["bundle_version"],
            pipeline_version=prov["pipeline_version"],
        )
    except (KeyError, TypeError, ValueError):
        return None


def needs_fetch_event(manifest, gap: dict, *, pending: int) -> NeedsFetchEvent:
    """Translate an engine gap record into the shared ``NeedsFetchEvent`` wire shape.

    The cross-repo contract (kgspin-interface) carries the bridge key, the entity
    surface, the provenance the fetched graph will be stamped against, and the
    frontier token to echo back. loom suggests NO ``candidate_urls`` — URL discovery
    is the calling application's job, never loom's (loom performs no fetch).
    """
    return NeedsFetchEvent(
        bridge_key=gap["bridge_key"],
        entity_surface=gap.get("entity_surface") or gap["bridge_key"],
        provenance=_coerce_triple(gap.get("provenance")),
        frontier_token=mint_frontier_token(
            manifest, origin_bridge_key=gap["bridge_key"], pending=pending
        ),
    )


class ResumableExpansionStream:
    """Streams expansion level-by-level, resumable from the persisted frontier.

    ``engine`` drives one level at a time; ``store`` persists the manifest after
    each level (the resumability contract). When ``index`` is supplied, the
    completed graph's view is materialized into the snapshot cache so the saved
    graph opens fast.
    """

    def __init__(
        self,
        engine: ExpansionEngine,
        store: ManifestStore,
        *,
        index=None,
        materialize_on_complete: bool = True,
        resource=None,
        merge_policy=None,
        include_membership: bool = False,
    ) -> None:
        self.engine = engine
        self.store = store
        self.index = index
        self.materialize_on_complete = materialize_on_complete
        # Optional injected MergePolicy. Threaded into the on-complete
        # snapshot materialization so the PRIMARY interactive build path persists the
        # MERGED view (and keys it per-tier), never an un-merged one. ``None`` →
        # identity no-op + the pre-policy snapshot key (un-injected callers unchanged).
        self.merge_policy = merge_policy
        # Membership-surfacing opt-in, threaded into the on-complete
        # snapshot materialization (mirrors merge_policy) so the streaming build
        # persists the same membership-surfaced snapshot the batch build would.
        # Default False → byte-identical snapshot (un-opted callers unchanged).
        self.include_membership = include_membership
        # An optional per-stream closeable (an upstream connection / DB cursor handle)
        # the stream MUST reap on teardown — graceful close, framework cancel, OR an
        # uncooperative drop. ``close()`` is invoked exactly once (idempotent).
        self.resource = resource
        self._released = False

    def _release(self) -> None:
        """Idempotently release the per-stream resource (aggressive teardown).

        Called on EVERY exit path — normal completion, ``GeneratorExit`` (graceful
        client drop), ``asyncio.CancelledError`` (framework cancel), and the
        ``finally`` backstop for an uncooperative disconnect — so a dropped stream
        never leaves a dangling upstream connection / DB cursor / lock. The frontier
        is already persisted after each level, so the build is resumable, not lost.
        """
        if self._released:
            return
        self._released = True
        res = self.resource
        if res is not None:
            try:
                res.close()
            except Exception:  # pragma: no cover - defensive; teardown must not raise
                logger.exception("error releasing upstream resource during SSE teardown")

    def stream(self, wg_id: str, *, additional_levels: int | None = None) -> Iterator[str]:
        """Yield SSE frames as the build expands. Stateless + resumable.

        Loads the manifest by id (so a fresh worker can pick up a paused build),
        emits a ``start`` frame (flagging whether it RESUMED a partial build),
        then one ``level`` frame per expanded level — persisting after each — and a
        terminal ``done`` frame. ``additional_levels`` drives "expand one more
        level" (N+1): it raises the target depth past the manifest's stored N.
        """
        manifest = self.store.load(wg_id)
        if manifest is None:
            yield sse_event({"type": "error", "wg_id": wg_id,
                             "message": "manifest not found"}, event="error")
            return

        resumed = manifest.frontier.depth_reached > 0 or bool(manifest.source_graph_ids[1:])
        # clamp to the absolute server ceiling on every (re)entry — a persisted
        # manifest.n cannot bypass config.max_n on resume.
        target_n = self.engine.config.clamp_n(manifest.n)
        if additional_levels is not None:
            target_n = min(self.engine.config.max_n,
                           manifest.frontier.depth_reached + int(additional_levels))
        manifest.n = target_n

        yield sse_event(
            {
                "type": "start", "wg_id": wg_id, "seed": manifest.seed,
                "lens": manifest.lens, "n": target_n, "k": manifest.k,
                "resumed": resumed, "source_graph_ids": list(manifest.source_graph_ids),
                "depth_reached": manifest.frontier.depth_reached,
                # server-authoritative frontier token — the cursor the server owns
                # (the client never supplies an offset on resume).
                "frontier_token": mint_frontier_token(manifest).model_dump(mode="json"),
            },
            event="start", event_id=wg_id,
        )

        bounded = manifest.status == STATUS_BOUNDED
        paused = False
        try:
            while not manifest.frontier.is_empty():
                next_level = min(b["depth"] for b in manifest.frontier.unexpanded_bridges)
                if next_level > target_n:
                    break
                res = self.engine.expand_level(manifest)
                self.store.save(manifest)  # persist the frontier → resumable
                yield sse_event(res.to_event(), event="level", event_id=wg_id)
                if res.bounded:
                    bounded = True
                    break
                if res.paused:
                    # A needs_fetch gap stalled the build: emit one needs_fetch frame
                    # per missing source-graph, then a terminal paused frame carrying
                    # the server-authoritative frontier token, and STOP. The deferred
                    # gap bridges are already persisted (resumable); the client fetches
                    # + ingests the gap, then resumes (no busy-loop — the stream ends).
                    paused = True
                    pending = len(res.needs_fetch)
                    for gap in res.needs_fetch:
                        evt = needs_fetch_event(manifest, gap, pending=pending)
                        yield sse_event(
                            evt.model_dump(mode="json"),
                            event=EVENT_NEEDS_FETCH, event_id=wg_id,
                        )
                    # loom-local terminal ``paused`` control frame (NOT a grow-live
                    # content event): carries the shared frontier token so the client
                    # knows exactly where to resume after it ingests the gap.
                    yield sse_event(
                        {
                            "type": "paused", "wg_id": wg_id,
                            "depth_reached": manifest.frontier.depth_reached,
                            "resumable": True,
                            "needs_fetch_count": pending,
                            "frontier_token": mint_frontier_token(
                                manifest, pending=pending
                            ).model_dump(mode="json"),
                        },
                        event=EVENT_PAUSED, event_id=wg_id,
                    )
                    break

            if paused:
                # Leave status as building (resumable) — do NOT emit done / mark
                # complete. The build is paused awaiting an out-of-band ingest.
                return

            if not bounded:
                manifest.status = STATUS_COMPLETE
            self.store.save(manifest)

            snapshot_source = None
            if self.materialize_on_complete and self.index is not None:
                materialize_snapshot(
                    self.index, self.store, manifest,
                    merge_policy=self.merge_policy,
                    include_membership=self.include_membership,
                )
                snapshot_source = "materialized"

            yield sse_event(
                {
                    "type": "done", "wg_id": wg_id, "status": manifest.status,
                    "bounded": manifest.bounded, "bounded_reason": manifest.bounded_reason,
                    "source_graph_ids": list(manifest.source_graph_ids),
                    "source_graph_count": len(manifest.source_graph_ids),
                    "depth_reached": manifest.frontier.depth_reached,
                    "snapshot": snapshot_source,
                },
                event="done", event_id=wg_id,
            )
        except GeneratorExit:
            # Graceful client drop mid-stream: the frontier is already persisted, so
            # the build is resumable, not lost. Reap the upstream resource immediately
            # — no orphaned work — then re-raise so the generator closes.
            logger.info("sse client disconnected wg_id=%s depth=%s — frontier persisted",
                        wg_id, manifest.frontier.depth_reached)
            self._release()
            raise
        finally:
            # Backstop for EVERY other exit (normal completion, pause-return, or an
            # uncooperative disconnect surfaced as an exception): release exactly once.
            self._release()

    async def astream(
        self, wg_id: str, *, additional_levels: int | None = None
    ) -> AsyncIterator[str]:
        """Async wrapper over :meth:`stream` with framework-cancel teardown.

        FastAPI/Starlette cancel the response task with ``asyncio.CancelledError`` on
        a client disconnect (the uncooperative / Slowloris case never delivers a
        clean ``GeneratorExit``). This wrapper catches the cancel and CLOSES the
        underlying sync generator — which raises ``GeneratorExit`` into
        :meth:`stream` and triggers :meth:`_release` — so the upstream resource is
        reaped even when the disconnect is ungraceful. ``finally`` reaps on normal
        end / break too. ``gen.close()`` and ``_release`` are both idempotent.
        """
        import asyncio

        gen = self.stream(wg_id, additional_levels=additional_levels)
        try:
            for frame in gen:
                yield frame
        except asyncio.CancelledError:
            gen.close()       # → GeneratorExit into stream() → _release()
            self._release()   # belt-and-suspenders if the generator was already done
            raise
        finally:
            gen.close()       # idempotent reap on normal completion / break
            self._release()
