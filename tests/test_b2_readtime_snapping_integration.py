"""Read-time snapping + sectioned search — integration over the injected store.

Drives the whole read-time snapping path over the in-memory :class:`InMemoryGraphStore` fake (the
real adapter is a separately-gated package): EXACT snap LIVE (incl. the private-company
master name/alias path), FUZZY held in propose/measure, ambiguous → no snap, the
`jnj` → J&J Master-entities search section, the `llm_derived`-master non-authoritative
trust label, the dry-run blast-radius + stratified EXACT
precision audit, the one-bulk-read / no-N+1 guarantee, and the negative + positive
"runs THROUGH GraphStore (no SurQL)" assertions.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from kgspin_interface.graph_store import Alias, Entity, GraphQuery

import kgspin_loom.snapping as snapping
from kgspin_loom.snapping import (
    AuditResult,
    PortCandidateProvider,
    ReadTimeSnapper,
    SnapConfig,
    SnappingEngine,
    TrustPolicy,
    blast_radius,
    sample_for_audit,
    sectioned_search,
    stratified_precision,
)

from gog_fakes import InMemoryGraphStore

# ── the deployment's DOMAIN vocabulary, injected as test data (loom ships no
# registry kinds and names no authority) ───────────────────────────────────────
ALIAS_MAP = {
    "ticker": "ticker",
    "cik": "cik",
    "nct_id": "nct",
    "nct": "nct",
    "legal_name": "strong_alias",
    "strong_alias": "strong_alias",
}
EDGAR_TRUST = TrustPolicy(authoritative_methods=frozenset({"edgar"}))


def make_snapper(store, *, config=None, trust_policy=None) -> ReadTimeSnapper:
    """A ReadTimeSnapper with the test's domain ``alias_map`` injected at the
    candidate-gen seam. Issues exactly the ONE sanctioned ``GraphQuery()`` bulk
    read (same as ``ReadTimeSnapper(store)``), so the no-N+1 assertions hold."""
    view = store.query(GraphQuery())
    snapper = ReadTimeSnapper.from_view(view, config=config, trust_policy=trust_policy)
    snapper.provider = PortCandidateProvider.from_view(view, alias_map=ALIAS_MAP)
    snapper.engine = SnappingEngine(snapper.provider, config=config or SnapConfig())
    return snapper


# ── a master-bearing lake ─────────────────────────────────────────────────────
def _company(eid, name, *, ticker=None, cik=None, em="edgar", **meta) -> Entity:
    entries = []
    if ticker:
        entries.append(Alias(surface=ticker, kind="ticker"))
    if cik:
        entries.append(Alias(surface=cik, kind="cik"))
    return Entity(
        entity_id=eid, entity_type="COMPANY", name=name,
        master_type="company_master", extraction_method=em,
        alias_entries=tuple(entries), metadata=dict(meta) or None,
    )


def _unicorn(eid, name, *, aliases=(), em="llm_derived:gemini", **meta) -> Entity:
    return Entity(
        entity_id=eid, entity_type="COMPANY", name=name,
        master_type="unicorn_master", extraction_method=em,
        alias_entries=tuple(Alias(surface=a, kind="aka") for a in aliases),
        metadata=dict(meta) or None,
    )


def build_lake() -> InMemoryGraphStore:
    entities = [
        _company("company_master:AAPL", "Apple Inc.", ticker="AAPL", cik="0000320193", sic="3571"),
        _company("company_master:JNJ", "Johnson & Johnson", ticker="jnj", cik="0000200406",
                 sic="2834"),
        # a private-company (llm_derived) master — no numeric id, only its name/alias
        _unicorn("unicorn_master:COMPANY|spacex", "SpaceX", aliases=("Space Exploration",),
                 valuation="$180B", status="private"),
        # an ambiguous ticker shared by two distinct masters (toxic collision)
        _company("company_master:DUP1", "Dup One Inc.", ticker="DUP"),
        _company("company_master:DUP2", "Dup Two Inc.", ticker="DUP"),
        # a plain (non-master) node — never a snap target / never in the master section
        Entity(entity_id="CHIP|h100", entity_type="CHIP", name="H100"),
    ]
    return InMemoryGraphStore(entities, [])


# ── a strict store that proves the path speaks ONLY typed GraphQuery ──────────
class StrictRecordingStore(InMemoryGraphStore):
    """A store that records every query and REFUSES a non-typed (string) query.

    Runtime proof that the snap/search path runs THROUGH the port with typed
    :class:`GraphQuery` values — never a passthrough query string. It
    also exposes only the ``GraphStore`` methods, so a stray ``match_master`` /
    raw-SQL call would ``AttributeError`` rather than silently work.
    """

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.queries: list[GraphQuery] = []

    def query(self, q):  # type: ignore[override]
        if not isinstance(q, GraphQuery):
            raise TypeError(f"snap/search path must use a typed GraphQuery, got {type(q)!r}")
        self.queries.append(q)
        return super().query(q)


# ── EXACT snap LIVE (incl. private-company masters) ───────────────────────────
def test_exact_ticker_snaps_live():
    # ticker is a registry-grade kind the DEPLOYMENT injects (ALIAS_MAP); edgar
    # authority is likewise injected (EDGAR_TRUST) — neither is a loom default.
    snapper = make_snapper(build_lake(), trust_policy=EDGAR_TRUST)
    view = snapper.snap("AAPL", surface_type="COMPANY")
    assert view.snapped and view.snap_method == "exact:ticker"
    assert view.canonical_id == "company_master:AAPL"
    assert view.field("sic").authority == "fact"   # injected policy → authoritative


def test_exact_ticker_default_trust_renders_unverified():
    # loom's no-domain DEFAULT trust policy: the same
    # edgar-labeled, no-corroboration-status master renders UNVERIFIED un-injected.
    snapper = make_snapper(build_lake())
    view = snapper.snap("AAPL", surface_type="COMPANY")
    assert view.snapped and view.canonical_id == "company_master:AAPL"
    assert view.field("sic").authority == "unverified"


def test_exact_name_snaps_live():
    snapper = make_snapper(build_lake())
    view = snapper.snap("Apple Inc.", surface_type="COMPANY")
    assert view.snapped and view.snap_method == "exact:name"
    assert view.canonical_id == "company_master:AAPL"


def test_exact_name_snaps_to_unicorn_live_via_name_path():
    """A private-company master carries no numeric id — it snaps live on the EXACT name
    path, and the bridge happens (identity) even though it is llm_derived."""
    snapper = make_snapper(build_lake())
    view = snapper.snap("SpaceX", surface_type="COMPANY")
    assert view.snapped and view.snap_method == "exact:name"
    assert view.canonical_id == "unicorn_master:COMPANY|spacex"


# ── bridge happens, metadata renders unverified ───────────────────────────────
def test_unicorn_metadata_is_not_carried_authoritative():
    snapper = make_snapper(build_lake())
    view = snapper.snap("SpaceX", surface_type="COMPANY")
    assert view.snapped                                   # identity stitched
    assert view.canonical_master_type == "unicorn_master"
    assert view.field("valuation").value == "$180B"       # exposed (never suppressed)
    assert view.field("valuation").authority == "unverified"   # NOT laundered into fact
    assert view.has_unverified_inheritance is True


# ── FUZZY stays propose/measure (gated) ───────────────────────────────────────
# "Johnson and Johnsen" is a 1-edit typo of the J&J master (shares the johnson/and
# tokens so candidate-gen retrieves it; only the FUZZY matcher would bridge it).
_TYPO = "Johnson and Johnsen"


def test_fuzzy_name_does_not_live_snap_by_default():
    snapper = make_snapper(build_lake())  # default SnapConfig → fuzzy OFF
    view = snapper.snap(_TYPO, surface_type="COMPANY")
    assert view.snapped is False  # a typo is NOT a live snap (fuzzy is gated)


def test_fuzzy_is_opt_in_only():
    snapper = make_snapper(build_lake(), config=SnapConfig(enable_fuzzy=True))
    view = snapper.snap(_TYPO, surface_type="COMPANY")
    assert view.snapped and view.snap_method == "fuzzy:name"  # only when explicitly enabled


# ── ambiguous → no snap ───────────────────────────────────────────────────────
def test_ambiguous_identity_collision_no_snap():
    snapper = make_snapper(build_lake())
    view = snapper.snap("DUP", surface_type="COMPANY")
    assert view.snapped is False
    assert view.reason == "ambiguous_identity_collision"


# ── store-backed sectioned search: jnj → J&J master ───────────────────────────
def test_search_jnj_resolves_to_jnj_master_section():
    results = sectioned_search(build_lake(), "jnj")
    master_names = {e.name for e in results.master_entities}
    assert "Johnson & Johnson" in master_names
    # the master section is master_only — the plain CHIP node never appears
    assert all(e.master_type for e in results.master_entities)


def test_search_sections_and_deferred_seams():
    results = sectioned_search(build_lake(), "Apple Inc.")
    assert any(e.name == "Apple Inc." for e in results.master_entities)
    d = results.to_dict()
    # the later sections are documented, not silently dropped (spans not populated)
    seams = {s["section"] for s in d["deferred"]}
    assert {"saved_graphs", "span_bm25"} <= seams


def test_search_empty_surface_returns_empty_sections():
    results = sectioned_search(build_lake(), "no_such_surface_xyz")
    assert results.master_entities == [] and results.entities == []


# ── dry-run blast-radius + stratified EXACT precision audit ───────────────────
def test_blast_radius_emitted_before_snaps():
    snapper = make_snapper(build_lake())
    surfaces = [
        {"surface": "AAPL", "surface_type": "COMPANY"},
        {"surface": "SpaceX", "surface_type": "COMPANY"},
        {"surface": "DUP", "surface_type": "COMPANY"},      # ambiguous
        {"surface": "nope_zzz", "surface_type": "COMPANY"},  # no candidates
    ]
    br = snapper.blast_radius(surfaces)
    assert br["candidates"] == 4
    assert br["snaps"] == 2 and br["ambiguous"] == 1 and br["no_snap"] == 1
    assert set(br["by_method"]) == {"exact:ticker", "exact:name"}


def test_exact_precision_audit_with_n_and_ci():
    snapper = make_snapper(build_lake())
    surfaces = [
        {"surface": "AAPL", "surface_type": "COMPANY"},
        {"surface": "jnj", "surface_type": "COMPANY"},
        {"surface": "SpaceX", "surface_type": "COMPANY"},
    ]
    proposals = snapper.propose_many(surfaces)
    sample = sample_for_audit(proposals, n=3, seed=1)
    assert sample and all(r.snapped for r in sample)
    # simulate a labeled merge-sample audit vs source identity (all correct here)
    for r in sample:
        r.audit_result = AuditResult.AGREED
    strat = stratified_precision(sample)
    # every landed stratum reports its own n + 95% CI
    for method, readout in strat.items():
        assert readout.n_audited >= 1
        assert readout.precision == 1.0
        assert readout.ci_low is not None and readout.ci_high is not None


# ── candidate-gen is ONE bulk read, in-memory thereafter ──────────────────────
def test_candidate_gen_is_one_bulk_read_no_n_plus_one():
    store = StrictRecordingStore(list(build_lake()._entities.values()), [])
    snapper = make_snapper(store)
    assert len(store.queries) == 1                  # exactly one read to build the index
    assert store.queries[0] == GraphQuery()         # the sanctioned unbounded bulk read
    # snapping many surfaces adds ZERO further store calls (in-memory resolution)
    snapper.snap_many([
        {"surface": "AAPL", "surface_type": "COMPANY"},
        {"surface": "SpaceX", "surface_type": "COMPANY"},
        {"surface": "DUP", "surface_type": "COMPANY"},
    ])
    assert len(store.queries) == 1


# ── positive: search runs THROUGH the port with typed GraphQuery ──────────────
def test_search_runs_through_graphstore_typed_queries():
    store = StrictRecordingStore(list(build_lake()._entities.values()), [])
    sectioned_search(store, "jnj")
    # two typed GraphQuery reads: master_only master section + open ents/rels section
    assert len(store.queries) == 2
    assert all(isinstance(q, GraphQuery) for q in store.queries)
    assert store.queries[0].master_only is True and store.queries[0].surface == "jnj"
    assert store.queries[1].master_only is False and store.queries[1].surface == "jnj"


# ── negative: no raw query-string literal in the snap/search entry-point path ─
# The AST import-test (test_no_surrealdb_import) is blind to PASSTHROUGH
# strings. This scans the source of the B2 snap/search path modules for any string
# literal that looks like a backend query (SurQL/SQL verb) and fails if one exists.
_QUERY_VERB = __import__("re").compile(
    r"\b(SELECT|UPSERT|UPDATE|CREATE|DELETE|INSERT|RELATE|REMOVE|DEFINE)\b", __import__("re").I
)
_B2_PATH_MODULES = (
    "readtime", "port_candidates", "search", "bridged_view", "trust",
)


def _string_constants(tree: ast.AST) -> list[str]:
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


@pytest.mark.parametrize("mod", _B2_PATH_MODULES)
def test_no_passthrough_query_string_in_b2_path(mod):
    path = Path(snapping.__file__).resolve().parent / f"{mod}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    offenders = [s for s in _string_constants(tree) if _QUERY_VERB.search(s)]
    assert not offenders, f"{mod}.py contains a passthrough query-like literal: {offenders}"
