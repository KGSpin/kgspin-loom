"""Bridge expansion engine — depth-N × ranked-breadth-K.

Discovery = pick a seed → get its source-graph(s) → recursively pull in adjacent
source-graphs that **share a canonical entity** (the bridge), to depth N, taking
the top-K per level ranked by the non-obviousness scorer. Bridges are *set
membership* on shared canonical entities — no outbound/inbound
BFS — so a converging bridge (``NVDA-10Q → H100 ← arxiv``) stitches by
construction, and dedup is intrinsic (the shared entity is one node).

The expansion is **incremental, level-by-level, and resumable from persisted
state**: :meth:`ExpansionEngine.expand_level` advances the
manifest's persisted :class:`~kgspin_loom.models.manifest.Frontier` by exactly one
level and the caller persists after each — so any worker resumes a build (and
"expand one more level" / N+1) by reading the frontier from the database, with no
in-memory expansion cursor. The :class:`~kgspin_loom.engine.limits.CircuitBreaker`
is checked at every stitch; on a trip the build stops gracefully and stamps the
manifest's ``bounded`` marker.

All lookups go through the pre-indexed :class:`~kgspin_loom.engine.assembly.AssemblyIndex`
(set intersection on the inverted canonical-key map) — no O(N²) pairwise scan, no
N+1 against the lake.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from kgspin_loom.engine.assembly import AssemblyIndex
from kgspin_loom.engine.config import GoGConfig
from kgspin_loom.engine.lenses import ANY_ENTITY_BRIDGE, BridgeRule
from kgspin_loom.engine.limits import (
    M_BRIDGES_CONSIDERED,
    M_EXPANSION_STEPS,
    M_SOURCE_GRAPHS_STITCHED,
    REASON_CANDIDATE_SCAN,
    CircuitBreaker,
)
from kgspin_loom.engine.scoring.obviousness import (
    DEFAULT_WEIGHTS,
    ScorerWeights,
    default_scorer,
    rank_bridge_candidates,
    score_bridge,
)

logger = logging.getLogger("kgspin_loom.engine.expansion")
from kgspin_loom.models.manifest import (
    STATUS_BOUNDED,
    STATUS_COMPLETE,
    Provenance,
    WorldGraphManifest,
    new_wg_id,
)


@dataclass
class LevelResult:
    """The outcome of expanding exactly one level (one SSE step)."""

    level: int
    added_source_graph_ids: list[str] = field(default_factory=list)
    chosen: list[dict] = field(default_factory=list)        # ranked bridges it CHOSE
    could_have_chosen: list[dict] = field(default_factory=list)  # ranked-out (K cut)
    considered: int = 0
    drained: bool = False          # frontier empty (nothing left to expand)
    bounded: bool = False
    bounded_reason: str | None = None
    # Bridges this level reached whose source-graph is NOT yet
    # materialized in the lake — surfaced as INTERNAL gap records (plain dicts; the
    # API layer maps them to kgspin-interface's NeedsFetchEvent) instead of being
    # silently skipped. When non-empty the expansion PAUSES
    # (``paused``): the gap bridges are deferred in the frontier (not marked
    # expanded) so resume — after an out-of-band ``run_ingestion_batch`` fills the
    # gap — stitches them. The deferral is what makes resume progress without looping.
    needs_fetch: list[dict] = field(default_factory=list)
    paused: bool = False

    def to_event(self) -> dict:
        """The per-level SSE event payload."""
        return {
            "type": "level",
            "level": self.level,
            "added_source_graph_ids": self.added_source_graph_ids,
            "added_count": len(self.added_source_graph_ids),
            "chosen": self.chosen,
            "could_have_chosen": self.could_have_chosen,
            "considered": self.considered,
            "bounded": self.bounded,
            "bounded_reason": self.bounded_reason,
            "drained": self.drained,
            "paused": self.paused,
            "needs_fetch_count": len(self.needs_fetch),
        }


class ExpansionEngine:
    """Recursive shared-canonical-entity expansion over an assembled lake."""

    def __init__(
        self,
        index: AssemblyIndex,
        *,
        config: GoGConfig | None = None,
        breaker: CircuitBreaker | None = None,
        bridge_rule: BridgeRule | None = None,
        weights: ScorerWeights = DEFAULT_WEIGHTS,
        scorer=None,
        scorer_gate_passed: bool = False,
    ) -> None:
        self.index = index
        self.config = config or GoGConfig.from_env()
        self.breaker = breaker or CircuitBreaker(self.config)
        self.bridge_rule = bridge_rule or ANY_ENTITY_BRIDGE
        self.weights = weights
        # Breadth-K ranking is gated on the non-obviousness baseline: the live discovery scorer is used
        # ONLY when its baseline has passed; otherwise the engine falls back to the
        # documented default (specificity-only) scorer. An explicit ``scorer``
        # override wins (e.g. a caller injecting a freshly-validated scorer).
        self.scorer_gate_passed = scorer_gate_passed
        if scorer is not None:
            self._scorer = scorer
        elif scorer_gate_passed:
            self._scorer = score_bridge
        else:
            self._scorer = default_scorer
            logger.warning(
                "non-obviousness scorer baseline has NOT passed the gate; breadth-K "
                "ranks by the DEFAULT fallback scorer (specificity-only), not the "
                "discovery scorer (not live until its baseline passes)."
            )

    # -- build start -------------------------------------------------------
    def start(
        self,
        seed: str,
        lens: str,
        *,
        n: int | None = None,
        k: int | None = None,
        salt: str = "",
        provenance: Provenance | None = None,
    ) -> WorldGraphManifest:
        """Create the seed manifest: resolve the seed's source-graph(s) + depth-1 frontier.

        N and K are clamped to the absolute server ceilings here
        — a client cannot request beyond them. The frontier is seeded with the
        seed source-graphs' admitted bridges at depth 1.
        """
        clamped_n = self.config.clamp_n(n)
        clamped_k = self.config.clamp_k(k)
        wg_id = new_wg_id(seed, lens, salt)
        prov = provenance or Provenance(
            lens=lens, n=clamped_n, k=clamped_k,
            join_spec_version=self.bridge_rule.join_spec_version,
        )
        prov.lens, prov.n, prov.k = lens, clamped_n, clamped_k
        manifest = WorldGraphManifest(
            wg_id=wg_id, seed=seed, lens=lens, n=clamped_n, k=clamped_k, provenance=prov,
        )
        seeds = self.index.seed_source_graphs(seed)
        manifest.add_source_graphs(seeds)
        # seed the depth-1 frontier from every seed source-graph's bridges.
        expanded: set[str] = set()
        for sgid in seeds:
            for bkey, _holders in self._bridges(sgid, expanded).items():
                manifest.frontier.unexpanded_bridges.append(
                    self._frontier_entry(bkey, 1, sgid)
                )
        manifest.frontier.depth_reached = 0
        return manifest

    # -- one level (the resumable step) ------------------------------------
    def expand_level(self, manifest: WorldGraphManifest, *, k: int | None = None) -> LevelResult:
        """Advance the persisted frontier by ONE level (in place). Resumable.

        Processes every unexpanded bridge at the current shallowest depth as a
        single level: scores all candidate adjacent source-graphs, ranks them,
        stitches the top-K (the per-level breadth cap), and appends the newly
        stitched graphs' onward bridges at depth+1. The caller persists the
        mutated manifest after this returns.
        """
        front = manifest.frontier
        eff_k = self.config.clamp_k(k if k is not None else manifest.k)
        if front.is_empty():
            return LevelResult(level=front.depth_reached, drained=True)

        level = min(b["depth"] for b in front.unexpanded_bridges)
        this_level = [b for b in front.unexpanded_bridges if b["depth"] == level]
        remaining = [b for b in front.unexpanded_bridges if b["depth"] != level]

        world = set(manifest.source_graph_ids)
        expanded = set(front.expanded_keys)
        known_keys = self._known_keys(world)

        # Score candidate adjacent source-graphs, but bound the scoring work
        # (the news/poison-hub compute guard). Two protections:
        #   (1) score RARE keys first (low df = discriminating/discovery) so a
        #       giant hub is scored last and gets truncated rather than starving
        #       the rare bridges;
        #   (2) cap the total candidates scored per level at
        #       ``config.max_candidates_per_level`` — crossing it trips the breaker
        #       (REASON_CANDIDATE_SCAN) and the build stops gracefully with what it
        #       has, instead of scoring a 10k-holder hub at K=1.
        # one representative from-source-graph per key (bridge provenance)
        from_of: dict[str, str] = {}
        for entry in this_level:
            from_of.setdefault(entry["canonical_key"], entry["from_source_graph_id"])
        level_keys = sorted(
            {b["canonical_key"] for b in this_level} - expanded,
            key=lambda k: (self.index.document_frequency(k), k),  # rare first
        )
        best: dict[str, object] = {}
        considered = 0
        scan_cap = self.config.max_candidates_per_level
        scan_capped = False
        # gap bridges: this-level keys whose neighbour source-graph is registered but
        # NOT yet materialized (needs_fetch). Tracked so they are DEFERRED (kept in
        # the frontier, not marked expanded) and surfaced as needs_fetch events.
        gap_keys: set[str] = set()
        needs_fetch: list[dict] = []
        for ckey in level_keys:
            if scan_capped:
                break
            for nb in sorted(self.index.by_canonical_key.get(ckey, frozenset())):
                if nb in world:
                    continue
                if not self.index.is_materialized(nb):
                    # The neighbour's document is not in the lake. If the catalog
                    # registered it as a pending atom, this is a fetch GAP — emit a
                    # needs_fetch and defer; an un-registered dangling posting is just
                    # skipped (no instruction to fetch anything).
                    if nb in self.index.pending_source_graphs:
                        gap_keys.add(ckey)
                        needs_fetch.append(self._needs_fetch(manifest, ckey, nb, level))
                    continue
                if considered >= scan_cap:
                    scan_capped = True
                    self.breaker.telemetry.breaker_triggered(
                        REASON_CANDIDATE_SCAN, query=manifest.seed,
                        source_graph_id=ckey, considered=considered,
                        max_candidates_per_level=scan_cap,
                    )
                    break
                considered += 1
                cand = self._scorer(
                    self.index, from_of.get(ckey, ckey), nb, ckey,
                    depth=level, known_keys=known_keys, weights=self.weights,
                )
                prev = best.get(nb)
                if prev is None or cand.score > prev.score:
                    best[nb] = cand

        ranked = rank_bridge_candidates(list(best.values()))
        chosen_cands = ranked[:eff_k]
        cut_cands = ranked[eff_k:]

        # the keys at this level are now expanded (rendered once — dedup ledger) —
        # EXCEPT gap keys awaiting a fetch, which stay unexpanded so resume re-tries
        # them once their source-graph is materialized (the no-loop contract: a gap
        # key only leaves the frontier when it is actually stitched).
        for entry in this_level:
            if entry["canonical_key"] not in gap_keys:
                expanded.add(entry["canonical_key"])

        result = LevelResult(level=level, considered=considered)
        # carry the deferred gap bridges forward (one entry per gap key, dedup-stable)
        # at their original depth so the next expand_level reprocesses exactly them.
        deferred: list[dict] = []
        seen_deferred: set[str] = set()
        for entry in this_level:
            ck = entry["canonical_key"]
            if ck in gap_keys and ck not in seen_deferred:
                seen_deferred.add(ck)
                deferred.append(entry)
        new_frontier = list(remaining) + deferred
        for cand in chosen_cands:
            reason = self.breaker.check(
                frontier_size=len(new_frontier),
                source_graph_count=len(world) + len(result.added_source_graph_ids),
                query=manifest.seed,
                source_graph_id=cand.to_source_graph_id,
            )
            if reason:
                result.bounded = True
                result.bounded_reason = reason
                manifest.mark_bounded(reason)
                break
            world.add(cand.to_source_graph_id)
            result.added_source_graph_ids.append(cand.to_source_graph_id)
            result.chosen.append(self._cand_brief(cand))
            self.breaker.telemetry.incr(M_SOURCE_GRAPHS_STITCHED)
            # onward bridges from the newly stitched graph at depth+1.
            for bkey in self._bridges(cand.to_source_graph_id, expanded):
                new_frontier.append(
                    self._frontier_entry(bkey, level + 1, cand.to_source_graph_id)
                )

        # the candidate-scan budget was exhausted this level → graceful bounded.
        if scan_capped and not result.bounded:
            result.bounded = True
            result.bounded_reason = REASON_CANDIDATE_SCAN
            manifest.mark_bounded(REASON_CANDIDATE_SCAN)

        result.could_have_chosen = [self._cand_brief(c) for c in cut_cands]
        self.breaker.telemetry.incr(M_BRIDGES_CONSIDERED, considered)
        self.breaker.telemetry.incr(M_EXPANSION_STEPS)

        manifest.add_source_graphs(result.added_source_graph_ids)
        front.unexpanded_bridges = new_frontier
        front.expanded_keys = sorted(expanded)
        front.depth_reached = max(front.depth_reached, level)
        # a fetch gap PAUSES the build: the deferred bridges remain in the frontier
        # (persisted → resumable) and the orchestration loop stops so it does not
        # busy-spin re-emitting needs_fetch for an unfilled gap (infinite-loop
        # guard). Resume continues once the client ingests the gap.
        result.needs_fetch = needs_fetch
        result.paused = bool(needs_fetch)
        result.drained = front.is_empty()
        return result

    # -- full expand to requested N (orchestration) ------------------------
    def expand(
        self, manifest: WorldGraphManifest, *, levels: int | None = None
    ) -> list[LevelResult]:
        """Expand level-by-level up to the requested N (or ``levels`` more).

        Sets the manifest's terminal status: ``complete`` when the frontier drains
        within bounds / the requested depth is reached, or ``bounded`` if a cap or
        the memory breaker tripped. Each level is a discrete, persistable step.
        """
        # Clamp the target depth to the absolute server ceiling UNCONDITIONALLY —
        # including the resume path: a persisted/tampered manifest.n
        # must never bypass config.max_n, exactly as K is re-clamped every level.
        if levels is None:
            target_n = self.config.clamp_n(manifest.n)
        else:
            target_n = min(self.config.max_n, manifest.frontier.depth_reached + levels)
        results: list[LevelResult] = []
        while not manifest.frontier.is_empty():
            next_level = min(b["depth"] for b in manifest.frontier.unexpanded_bridges)
            if next_level > target_n:
                break
            res = self.expand_level(manifest)
            results.append(res)
            if res.bounded:
                return results  # status already marked bounded
            if res.paused:
                # a needs_fetch gap stalled the build — stop cleanly (the frontier is
                # persisted by the caller; resume after ingest). Do NOT mark complete:
                # the build is paused, not drained.
                return results
        if manifest.status != STATUS_BOUNDED:
            manifest.status = STATUS_COMPLETE
        return results

    # -- internals ---------------------------------------------------------
    def _bridges(self, sgid: str, expanded: set[str]) -> dict[str, set[str]]:
        return self.index.bridges_for(
            sgid, admits=self.bridge_rule.admits, exclude=expanded
        )

    def _known_keys(self, world: set[str]) -> frozenset[str]:
        keys: set[str] = set()
        for sgid in world:
            sg = self.index.source_graphs.get(sgid)
            if sg:
                keys |= set(sg.canonical_keys)
        return frozenset(keys)

    def _needs_fetch(self, manifest, canonical_key: str, missing_sgid: str, depth: int) -> dict:
        """A framework-light INTERNAL gap record for a bridge awaiting a fetch.

        Deliberately a plain dict, not the cross-repo wire shape: the engine core
        stays contract-agnostic and the API layer
        (:mod:`kgspin_loom.api.sse.expansion`) translates these into the shared
        :class:`kgspin_interface.grow_live.NeedsFetchEvent` it streams to the client
        (one wire definition, in kgspin-interface).
        Carries the bridge/entity, the missing source-graph atom, the depth, and —
        when the catalog registered one — the expected provenance triple the client
        fetches/extracts against (and confirms via the graph-cache query). loom
        performs NO fetch — this record is the whole delegation.
        """
        meta = self.index.key_meta.get(canonical_key, {})
        return {
            "bridge_key": meta.get("bridge_key", canonical_key),
            "canonical_key": meta.get("canonical_key", canonical_key),
            "entity_surface": meta.get("canonical_surface", "") or canonical_key,
            "entity_type": meta.get("entity_type", "") or "",
            "missing_source_graph_id": missing_sgid,
            "depth": depth,
            "provenance": self.index.pending_provenance(missing_sgid),
        }

    def _frontier_entry(self, canonical_key: str, depth: int, from_sgid: str) -> dict:
        df = self.index.document_frequency(canonical_key)
        return {
            "canonical_key": canonical_key,
            "depth": depth,
            "from_source_graph_id": from_sgid,
            "score": round(1.0 / max(2, df), 4),  # specificity hint for the queue
        }

    @staticmethod
    def _cand_brief(cand) -> dict:
        return {
            "canonical_key": cand.canonical_key,
            "to_source_graph_id": cand.to_source_graph_id,
            "from_source_graph_id": cand.from_source_graph_id,
            "score": cand.score,
            "signals": cand.signals,
            "reason": cand.reason,
        }
