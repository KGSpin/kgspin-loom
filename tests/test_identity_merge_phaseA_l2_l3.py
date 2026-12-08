"""Stage-1 L2/L3 — policy threaded through build/persist/open + policy-keyed cache.

L2 (no first-view-vs-reopen drift): an injected non-identity ``merge_policy`` threaded
through ``materialize_snapshot`` + ``open_pinned_view`` yields the SAME merged clustering
on reopen as a direct ``resolve_view(merge_policy=…)`` — across the cache layer AND the
SSE on-complete build path (``ResumableExpansionStream``). No policy → identity default,
byte-unchanged.

L3 (dialable-view correctness): The tier is a per-REQUEST dial, so a graph
materialized under one tier then opened under another must NOT return the stale first-tier
snapshot. The snapshot cache key is policy-fingerprinted → each tier caches independently.
"""

from __future__ import annotations

from gog_fakes import InMemoryManifestStore

from kgspin_loom.api.sse.expansion import ResumableExpansionStream
from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.cache import materialize_snapshot, open_pinned_view
from kgspin_loom.engine.config import GoGConfig
from kgspin_loom.engine.expansion import ExpansionEngine
from kgspin_loom.engine.merge_policy import (
    IDENTITY_MERGE_POLICY,
    MergePolicy,
    MergeTier,
)
from kgspin_loom.models.manifest import Provenance, WorldGraphManifest

# loom's own snap-method vocabulary the caller dials tiers on (no domain baked in).
EXACT_TICKER = "exact:ticker"
FUZZY_NAME = "fuzzy:name"
SGIDS = ["edgar:NVDA", "arxiv:1", "news:1"]


def _snapped_index() -> AssemblyIndex:
    """A master (NVDA) + two unresolved surfaces snapped onto it via DIFFERENT methods:
    one ``exact:ticker`` (arxiv), one ``fuzzy:name`` (news) — so a STRICT tier merges
    only the exact one and an AGGRESSIVE tier merges both (distinct views)."""
    ents = [
        {"entity_id": "edgar::COMPANY|nvidia", "source_id": "edgar:NVDA", "domain": "financial",
         "entity_type": "COMPANY", "canonical_surface": "NVIDIA", "canonical_key": "COMPANY|nvidia",
         "canonical_id": "NVDA", "master_type": "company_master"},
        {"entity_id": "arxiv::RESEARCH_LAB|nvidia", "source_id": "arxiv:1", "domain": "research",
         "entity_type": "RESEARCH_LAB", "canonical_surface": "NVIDIA",
         "canonical_key": "RESEARCH_LAB|nvidia", "canonical_id": None, "master_type": None},
        {"entity_id": "news::ISSUER|nvidia", "source_id": "news:1", "domain": "news",
         "entity_type": "ISSUER", "canonical_surface": "NVIDIA",
         "canonical_key": "ISSUER|nvidia", "canonical_id": None, "master_type": None},
    ]
    idx = AssemblyIndex.from_rows(ents, [])
    idx.snapped_bridge_keys["RESEARCH_LAB|nvidia"] = {
        "canonical_id": "NVDA", "master_type": "company_master",
        "snap_method": EXACT_TICKER, "snap_confidence": 1.0,
    }
    idx.snapped_bridge_keys["ISSUER|nvidia"] = {
        "canonical_id": "NVDA", "master_type": "company_master",
        "snap_method": FUZZY_NAME, "snap_confidence": 0.8,
    }
    return idx


def _policy(kinds, *, tier=MergeTier.BALANCED) -> MergePolicy:
    return MergePolicy(tier=tier, tier_signals={t: frozenset(kinds) for t in MergeTier})


def _manifest() -> WorldGraphManifest:
    return WorldGraphManifest(
        wg_id="wg:test", seed="edgar:NVDA", lens="financial", n=0, k=50,
        source_graph_ids=list(SGIDS),
        provenance=Provenance(generated_against_version="v1"),
    )


def _node_ids(view) -> set[str]:
    return {n["id"] for n in view["nodes"]}


# ── L2: persist → reopen agreement (cache layer) ──────────────────────────────
def test_open_pinned_view_agrees_with_resolve_view_under_policy():
    idx, store = _snapped_index(), InMemoryManifestStore()
    m = _manifest()
    store.save(m)
    policy = _policy({EXACT_TICKER, FUZZY_NAME}, tier=MergeTier.AGGRESSIVE)

    materialize_snapshot(idx, store, m, merge_policy=policy)
    opened = open_pinned_view(idx, store, m, merge_policy=policy)
    direct = resolve_view(idx, SGIDS, merge_policy=policy)

    assert opened["source"] == "cache"
    assert opened["view"] == direct           # reopened snapshot == direct resolution
    assert _node_ids(opened["view"]) == {"NVDA"}  # both surfaces folded onto the master


def test_no_policy_open_is_identity_and_byte_unchanged():
    idx, store = _snapped_index(), InMemoryManifestStore()
    m = _manifest()
    store.save(m)

    materialize_snapshot(idx, store, m)            # no policy → identity
    opened = open_pinned_view(idx, store, m)
    assert opened["source"] == "cache"
    assert opened["view"] == resolve_view(idx, SGIDS)  # identity == bare resolve
    # all three nodes survive un-merged.
    assert _node_ids(opened["view"]) == {"NVDA", "RESEARCH_LAB|nvidia", "ISSUER|nvidia"}
    # the no-policy snapshot id is the pre-policy (wg_id, version) key (empty fingerprint).
    from kgspin_loom.engine.manifest_store import snapshot_id_for
    assert snapshot_id_for("wg:test", "v1") in store.snapshots


def test_identity_policy_keys_cache_same_as_no_policy():
    idx, store = _snapped_index(), InMemoryManifestStore()
    m = _manifest()
    store.save(m)
    materialize_snapshot(idx, store, m)  # no policy writes the bare key
    # an explicit IDENTITY policy must HIT that same snapshot (empty fingerprint).
    opened = open_pinned_view(idx, store, m, merge_policy=IDENTITY_MERGE_POLICY)
    assert opened["source"] == "cache"
    assert len(store.snapshots) == 1  # no second row under a different key


# ── L2: persist → reopen agreement (SSE on-complete build path) ───────────────
def test_sse_build_path_persists_the_merged_snapshot():
    idx, store = _snapped_index(), InMemoryManifestStore()
    m = _manifest()
    store.save(m)
    policy = _policy({EXACT_TICKER, FUZZY_NAME}, tier=MergeTier.AGGRESSIVE)
    eng = ExpansionEngine(idx, config=GoGConfig(default_n=0, default_k=50, max_n=3))

    stream = ResumableExpansionStream(eng, store, index=idx, merge_policy=policy)
    list(stream.stream(m.wg_id))  # drive to completion → materialize on complete

    # the SSE path persisted the MERGED view under the policy fingerprint — reopening
    # under the same policy yields the same merge as a direct resolve.
    opened = open_pinned_view(idx, store, m, merge_policy=policy)
    assert opened["source"] == "cache"
    assert opened["view"] == resolve_view(idx, SGIDS, merge_policy=policy)
    assert _node_ids(opened["view"]) == {"NVDA"}


def test_sse_build_path_no_policy_is_identity():
    idx, store = _snapped_index(), InMemoryManifestStore()
    m = _manifest()
    store.save(m)
    eng = ExpansionEngine(idx, config=GoGConfig(default_n=0, default_k=50, max_n=3))

    list(ResumableExpansionStream(eng, store, index=idx).stream(m.wg_id))
    opened = open_pinned_view(idx, store, m)
    assert _node_ids(opened["view"]) == {"NVDA", "RESEARCH_LAB|nvidia", "ISSUER|nvidia"}


# ── L3: two tiers over one wg_id cache independently (no stale cross-tier hit) ──
def test_two_tiers_cache_independently():
    idx, store = _snapped_index(), InMemoryManifestStore()
    m = _manifest()
    store.save(m)
    strict = _policy({EXACT_TICKER}, tier=MergeTier.STRICT)            # only exact merges
    aggressive = _policy({EXACT_TICKER, FUZZY_NAME}, tier=MergeTier.AGGRESSIVE)  # both merge

    # materialize BOTH tiers against the same wg_id/version.
    materialize_snapshot(idx, store, m, merge_policy=strict)
    materialize_snapshot(idx, store, m, merge_policy=aggressive)

    # two distinct cached rows — the tiers did not overwrite each other.
    assert len(store.snapshots) == 2

    open_strict = open_pinned_view(idx, store, m, merge_policy=strict)
    open_aggr = open_pinned_view(idx, store, m, merge_policy=aggressive)
    assert open_strict["source"] == "cache" and open_aggr["source"] == "cache"

    # STRICT folds only the exact surface (ISSUER fuzzy stays); AGGRESSIVE folds both.
    assert _node_ids(open_strict["view"]) == {"NVDA", "ISSUER|nvidia"}
    assert _node_ids(open_aggr["view"]) == {"NVDA"}
    assert open_strict["view"] != open_aggr["view"]  # NO stale cross-tier snapshot


def test_reopen_under_other_tier_is_a_miss_not_a_stale_hit():
    """Materialize under STRICT only, then open under AGGRESSIVE: the load must MISS
    (different fingerprint) and self-heal to the AGGRESSIVE merge — never return the
    stale STRICT snapshot."""
    idx, store = _snapped_index(), InMemoryManifestStore()
    m = _manifest()
    store.save(m)
    strict = _policy({EXACT_TICKER}, tier=MergeTier.STRICT)
    aggressive = _policy({EXACT_TICKER, FUZZY_NAME}, tier=MergeTier.AGGRESSIVE)

    materialize_snapshot(idx, store, m, merge_policy=strict)
    opened = open_pinned_view(idx, store, m, merge_policy=aggressive)
    assert opened["source"] == "resolved"               # cache MISS → resolved fresh
    assert _node_ids(opened["view"]) == {"NVDA"}         # the AGGRESSIVE merge, not STRICT's


def test_fingerprint_empty_for_identity_nonempty_and_distinct_per_tier():
    assert IDENTITY_MERGE_POLICY.fingerprint() == ""
    strict = _policy({EXACT_TICKER}, tier=MergeTier.STRICT)
    aggressive = _policy({EXACT_TICKER, FUZZY_NAME}, tier=MergeTier.AGGRESSIVE)
    assert strict.fingerprint() and aggressive.fingerprint()
    assert strict.fingerprint() != aggressive.fingerprint()
