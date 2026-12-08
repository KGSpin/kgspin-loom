"""Snapping reach + multi-signal corroboration + stitch + grow.

Covers:

  * read-time snapping reaches ALL extracted company surfaces (not just the
    focus) → a multi-company build shows ≥2 CORROBORATED, each carrying master_type;
  * multi-signal corroboration for master-less dimensions: RIS (≥3 independent
    sources) and CCA (≥2 corpora), with the EXACT must-not cases as tests;
  * the never-AUTHORITATIVE invariant at the promotion chokepoint (== test);
  * resolve_view emits corroboration_status on EVERY node (the contract field);
  * cross-corpus stitch on the shared canonical_id (stitched>0), with CCA
    tested against an ACTUALLY-stitched multi-corpus graph;
  * the master↔extraction bridge resolves a master focus to its rich extraction;
  * grow frontier extends from the graph's OWN entities (not only pre-registered
    bridges), keeping the no-fetch rule (loom emits needs_fetch; never fetches).
"""

from __future__ import annotations

from kgspin_interface.graph_store import Alias, CorroborationStatus, Entity

from kgspin_loom.engine import service
from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.corroboration_propagation import (
    CCA_MIN_CORPORA,
    RIS_MIN_INDEPENDENT_SOURCES,
    corroborate_node,
    promote_corroboration,
)
from kgspin_loom.engine.expansion import ExpansionEngine

from gog_fakes import InMemoryGraphStore, InMemoryManifestStore, build_store

# A deployment's injected alias-kind → exact-key-type table.
ALIAS_MAP = {
    "ticker": "ticker", "cik": "cik", "nct_id": "nct", "nct": "nct",
    "legal_name": "strong_alias", "strong_alias": "strong_alias",
}


# ── fixtures: a multi-corpus extraction lake + a master registry ──────────────
def _master(eid, name, *, ticker=None, em="edgar", cs=None, **meta) -> Entity:
    # Loom's default alias map carries NO registry kinds
    # ("ticker" is deployment vocabulary) — the deployment INJECTS its alias map
    # (build_world_graph(alias_map=ALIAS_MAP)), so the fixture
    # keeps the production-shaped "ticker" kind.
    entries = [Alias(surface=ticker, kind="ticker")] if ticker else []
    return Entity(
        entity_id=eid, entity_type="COMPANY", name=name,
        master_type="company_master", extraction_method=em,
        corroboration_status=cs, alias_entries=tuple(entries),
        metadata=dict(meta) or None,
    )


def _store(docs, masters=()) -> InMemoryGraphStore:
    """An extraction lake (per-doc, source_doc_id-keyed) PLUS a master registry."""
    base = build_store(docs)
    ents = list(base._entities.values()) + list(masters)
    return InMemoryGraphStore(ents, list(base._details.values()))


# A two-corpus lake: financial (edgar) + clinical (ctgov), with two real extracted
# companies that match masters (Genmab, AstraZeneca) and a shared entity (Antibody)
# that bridges the two corpora.
MULTICORP = {
    "edgar:GMAB": {
        "entities": [{"type": "COMPANY", "surface": "Genmab"},
                     {"type": "DRUG", "surface": "Antibody"}],
        "rels": [("Genmab", "develops", "Antibody", "Genmab develops the antibody.")],
    },
    "ctgov:NCT01": {
        "entities": [{"type": "COMPANY", "surface": "AstraZeneca"},
                     {"type": "DRUG", "surface": "Antibody"}],
        "rels": [("AstraZeneca", "trials", "Antibody", "AstraZeneca trials the antibody.")],
    },
}
MASTERS = (
    _master("company_master:GMAB", "Genmab", ticker="GMAB"),
    _master("company_master:AZN", "AstraZeneca", ticker="AZN"),
)


# ── snapping reaches non-focus companies ──────────────────────────────────────
def test_snapping_corroborates_non_focus_companies():
    store = _store(MULTICORP, MASTERS)
    # focus is Genmab; AstraZeneca is a NON-focus company in another corpus.
    result = service.build_world_graph(store, seed="Genmab", lens="", n=3, k=10, alias_map=ALIAS_MAP)
    nodes = {n["id"]: n for n in result["view"]["nodes"]}
    corroborated = [
        n for n in nodes.values()
        if n["corroboration_status"] in ("corroborated", "authoritative")
    ]
    # ≥2 corroborated companies — snapping reached the whole graph, not just focus.
    assert len(corroborated) >= 2
    genmab = nodes["COMPANY|genmab"]
    azn = nodes["COMPANY|astrazeneca"]
    assert genmab["corroboration_status"] == "corroborated"
    assert azn["corroboration_status"] == "corroborated"      # non-focus, still snapped
    assert "master_snap" in azn["corroboration_signals"]
    # the master↔extraction bridge surfaces: the snapped node carries master_type +
    # the master id it resolved to.
    assert azn["master_type"] == "company_master"
    assert azn["snapped_canonical_id"] == "company_master:AZN"


def test_resolve_view_emits_corroboration_status_on_every_node():
    """The caller-facing contract: NO node may be missing corroboration_status."""
    store = _store(MULTICORP, MASTERS)
    result = service.build_world_graph(store, seed="Genmab", lens="", n=3, k=10, alias_map=ALIAS_MAP)
    for n in result["view"]["nodes"]:
        assert "corroboration_status" in n
        assert n["corroboration_status"] in (str(c) for c in CorroborationStatus)


# ── multi-signal corroboration (CCA) without a master ─────────────────────────
def test_cca_corroborates_master_less_entity_on_actually_stitched_graph():
    # 'Antibody' has NO master, but is asserted in edgar (financial) AND ctgov
    # (clinical) — ≥2 corpora → CCA → CORROBORATED. Tested on the ACTUALLY-stitched
    # multi-corpus build (not mocked).
    store = _store(MULTICORP, MASTERS)
    result = service.build_world_graph(store, seed="Genmab", lens="", n=3, k=10, alias_map=ALIAS_MAP)
    nodes = {n["id"]: n for n in result["view"]["nodes"]}
    antibody = nodes["DRUG|antibody"]
    assert antibody["master_type"] is None                 # genuinely master-less
    assert antibody["corroboration_status"] == "corroborated"
    assert antibody["corroboration_signals"] == ["CCA"]
    assert sorted(antibody["corpora"]) == ["ctgov", "edgar"]
    # honest cross-corpus stitch tally: the shared node is stitched across both docs.
    assert antibody["shared"] is True
    assert result["view"]["stats"]["stitched_count"] >= 1
    assert result["view"]["stats"]["corroborated_count"] >= 2


# ── RIS (no stitch dependency — landed first) ─────────────────────────────────
def test_ris_corroborates_on_three_independent_sources():
    # the same canonical_id asserted by 3 independent news publishers → RIS.
    corr = corroborate_node(
        "COMPANY|acme",
        ["news:reuters:a", "news:bloomberg:b", "news:wsj:c"],
    )
    assert corr.independent_sources == 3
    assert "RIS" in corr.signals
    assert corr.status == "corroborated"


def test_ris_threshold_is_three_not_two():
    corr = corroborate_node("COMPANY|acme", ["news:reuters:a", "news:bloomberg:b"])
    assert corr.independent_sources == 2
    assert "RIS" not in corr.signals
    assert corr.status == "uncorroborated"
    assert RIS_MIN_INDEPENDENT_SOURCES == 3 and CCA_MIN_CORPORA == 2


# ── the MUST-NOT corroborate cases ────────────────────────────────────────────
def test_single_source_llm_assertion_stays_uncorroborated():
    corr = corroborate_node("COMPANY|acme", ["news:reuters:a"], born_status="uncorroborated")
    assert corr.signals == []
    assert corr.status == "uncorroborated"


def test_mention_frequency_within_one_source_is_one_independent_source():
    # 47 mentions of an entity inside ONE 10-K is still ONE source_doc_id → 1 source.
    corr = corroborate_node("COMPANY|acme", ["edgar:NVDA"])  # one doc, many mentions
    assert corr.independent_sources == 1
    assert corr.status == "uncorroborated"


def test_co_occurrence_in_one_doc_is_not_agreement():
    # two entities co-occurring in ONE document each have 1 source → neither corroborated.
    a = corroborate_node("COMPANY|a", ["edgar:X"])
    b = corroborate_node("DRUG|b", ["edgar:X"])
    assert a.status == "uncorroborated" and b.status == "uncorroborated"


def test_syndication_across_outlets_dedupes_to_one_source():
    # the SAME wire story republished across 5 outlets → 1 independent source → no RIS.
    sgids = [f"news:{outlet}:storyZ" for outlet in
             ("reuters", "bloomberg", "wsj", "ft", "cnbc")]
    source_meta = {s: {"corpus": "news", "independent_key": "wire:storyZ"} for s in sgids}
    corr = corroborate_node("COMPANY|acme", sgids, source_meta=source_meta)
    assert corr.independent_sources == 1     # 5 outlets, 1 wire story
    assert "RIS" not in corr.signals
    assert corr.status == "uncorroborated"


def test_same_corpus_id_family_counts_once():
    # NVDA's 10-K and 10-Q are the same corpus-id family (edgar:NVDA:*) → 1 source.
    corr = corroborate_node("COMPANY|nvda", ["edgar:NVDA:10K", "edgar:NVDA:10Q"])
    assert corr.independent_sources == 1
    assert corr.status == "uncorroborated"


def test_unmerge_demotes_corroboration_on_recompute():
    # a canonical_id whose CCA depends on an aggressive merge: while merged it spans
    # 2 corpora (CORROBORATED); unmerging splits the refs so each spans 1 corpus —
    # recomputing (a pure function of graph state) DEMOTES. No silent drift.
    merged = corroborate_node("COMPANY|merged", ["edgar:A", "arxiv:B"])
    assert merged.status == "corroborated" and merged.signals == ["CCA"]
    # after unmerge, the two surfaces are separate nodes, each single-corpus.
    split_a = corroborate_node("COMPANY|a", ["edgar:A"])
    split_b = corroborate_node("COMPANY|b", ["arxiv:B"])
    assert split_a.status == "uncorroborated"
    assert split_b.status == "uncorroborated"


# ── never-AUTHORITATIVE — the == test at the promotion chokepoint ─────────────
def test_max_corroborated_extracted_entity_is_never_authoritative():
    # master-snapped AND RIS AND CCA → CORROBORATED, NEVER AUTHORITATIVE.
    corr = corroborate_node(
        "COMPANY|acme",
        # 3 independent sources spanning 3 corpora (RIS and CCA both fire)
        ["edgar:NVDA", "arxiv:2401", "news:reuters:x"],
        born_status="uncorroborated",
        master_snapped=True,
    )
    assert set(corr.signals) == {"master_snap", "RIS", "CCA"}
    assert corr.status == "corroborated"
    assert corr.status != "authoritative"     # the B3b over-trust guard


def test_promotion_chokepoint_authoritative_only_from_born():
    # signals NEVER reach AUTHORITATIVE — only the born ingest stamp does.
    assert promote_corroboration("uncorroborated", True) == CorroborationStatus.CORROBORATED
    assert promote_corroboration("corroborated", True) == CorroborationStatus.CORROBORATED
    assert promote_corroboration(None, True) == CorroborationStatus.CORROBORATED
    # born-authoritative (the verified-backbone ingest stamp) is preserved.
    assert promote_corroboration("authoritative", False) == CorroborationStatus.AUTHORITATIVE
    assert promote_corroboration("authoritative", True) == CorroborationStatus.AUTHORITATIVE
    # no signal, no born tier → fail-safe floor.
    assert promote_corroboration(None, False) == CorroborationStatus.UNCORROBORATED


def test_born_authoritative_node_survives_resolve_view():
    # a born-AUTHORITATIVE entity (verified-backbone ingest stamp) keeps AUTHORITATIVE
    # through the resolve_view promotion path — never demoted, never re-derived up.
    store = _store(
        MULTICORP,
        (_master("company_master:GMAB", "Genmab", ticker="GMAB",
                 cs=CorroborationStatus.AUTHORITATIVE),),
    )
    # the extracted Genmab snaps to the AUTHORITATIVE master, but the EXTRACTED node's
    # own born tier is uncorroborated → it tops out at CORROBORATED (never inherits
    # the master's AUTHORITATIVE via the snap path — that is the guard).
    result = service.build_world_graph(store, seed="Genmab", lens="", n=2, k=10, alias_map=ALIAS_MAP)
    nodes = {n["id"]: n for n in result["view"]["nodes"]}
    assert nodes["COMPANY|genmab"]["corroboration_status"] == "corroborated"


def test_resolve_view_preserves_born_authoritative_entity_tier():
    # a node whose OWN entity is born AUTHORITATIVE keeps it (the only AUTHORITATIVE path).
    store = InMemoryGraphStore(
        entities=[
            Entity(entity_id="COMPANY|nvidia", entity_type="COMPANY", name="NVIDIA",
                   corroboration_status=CorroborationStatus.AUTHORITATIVE),
            Entity(entity_id="CHIP|h100", entity_type="CHIP", name="H100"),
        ],
        details=build_store(
            {"edgar:NVDA": {"entities": [{"type": "COMPANY", "surface": "NVIDIA"},
                                         {"type": "CHIP", "surface": "H100"}],
                            "rels": [("NVIDIA", "offers", "H100", "NVIDIA offers H100.")]}}
        )._details.values(),
    )
    idx = AssemblyIndex.from_store(store)
    view = resolve_view(idx, ["edgar:NVDA"])
    nvidia = next(n for n in view["nodes"] if n["id"] == "COMPANY|nvidia")
    assert nvidia["corroboration_status"] == "authoritative"


# ── the master↔extraction bridge resolves the rich extraction ─────────────────
def test_master_focus_resolves_to_rich_extraction_via_bridge():
    # seed by a master ALIAS (the ticker 'GMAB') that is NOT itself an extracted
    # surface. Direct seed resolution finds nothing; the master↔extraction bridge
    # routes the focus to edgar:GMAB (whose 'Genmab' surface snapped to the master).
    store = _store(MULTICORP, MASTERS)
    # sanity: 'GMAB' is not an extracted node surface, so without the bridge the seed
    # would resolve to no source-graph.
    idx = AssemblyIndex.from_store(store)
    assert idx.seed_source_graphs("GMAB") == []
    result = service.build_world_graph(store, seed="GMAB", lens="", n=3, k=10, alias_map=ALIAS_MAP)
    assert "edgar:GMAB" in result["source_graph_ids"]      # reached the rich extraction
    node_ids = {n["id"] for n in result["view"]["nodes"]}
    assert "COMPANY|genmab" in node_ids and "DRUG|antibody" in node_ids


# ── grow frontier extends from the graph's OWN entities ───────────────────────
def test_grow_extends_from_graphs_own_already_expanded_entity():
    # build the full 2-doc graph (the shared 'Antibody' bridge is EXPANDED during the
    # build). Then grow on the graph's OWN high-degree entity (Antibody) by registering
    # a NEW pending atom for it — loom must surface needs_fetch and pause, proving the
    # frontier extends from the graph's own entities, not only pre-registered bridges.
    store = _store(MULTICORP, MASTERS)
    idx = AssemblyIndex.from_store(store)
    engine = ExpansionEngine(idx)
    manifest = engine.start("Genmab", "", n=3, k=10)
    engine.expand(manifest)
    assert "DRUG|antibody" in manifest.frontier.expanded_keys   # already expanded
    mstore = InMemoryManifestStore()
    result = service.grow_live(
        engine, manifest,
        source_graph_id="news:antibody-coverage",
        canonical_key="DRUG|antibody",
        provenance={"code_sha": "x", "bundle_version": "1", "pipeline_version": "1"},
        manifest_store=mstore,
    )
    # loom NEVER fetches — it emits needs_fetch for the graph's own entity and pauses.
    assert result.paused is True
    assert any(
        g["missing_source_graph_id"] == "news:antibody-coverage" for g in result.needs_fetch
    )
