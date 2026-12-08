"""Cache-discrimination VERIFY.

No pipeline_config_ref is threaded through build/grow:
loom is pipeline-AGNOSTIC (it does no extraction), so it needs NO pipeline
parameter on any build/grow API. The provenance triple already rides ingested rows
via :func:`run_ingestion_batch`'s :class:`Provenance`, and the graph-cache query
already keys on it via :class:`kgspin_interface.grow_live.GraphCacheKey`. A
re-extract cache-miss is the CLIENT constructing a new-triple key and querying — and
it ALREADY works.

This module VERIFIES that, end-to-end, against REAL state:

* :func:`run_ingestion_batch` faithfully stamps the ``{code_sha, bundle_version,
  pipeline_version}`` triple onto every persisted row (asserted by reading the
  stored rows, not a recorded call).
* Two different ``pipeline_version``\\ s on the SAME locator produce a graph-cache
  MISS vs HIT — computed by the real :func:`graph_cache_presence` query evaluated
  against the actually-stored rows, NOT a canned row list or a mock assertion.

No new build/grow pipeline parameter is added (none is needed — this verification
surfaced no gap). The lake fake below is a substrate: it stores what the runner
writes and genuinely evaluates the presence query's WHERE clause, so HIT/MISS falls
out of real stored state + real triple matching.
"""

from __future__ import annotations

import re

from kgspin_interface.grow_live import GraphCacheKey

from kgspin_loom.api.graph_cache import GraphCacheQuery
from kgspin_loom.engine.cache import graph_cache_presence
from kgspin_loom.ingest.batch_runner import IngestSource, Provenance, run_ingestion_batch

LOCATOR = "doc:acme-annual-report"
CODE_SHA = "sha2b"
BUNDLE = "bundle-v1"
PIPE_V1 = "pipe-v1"
PIPE_V2 = "pipe-v2"  # a re-extraction under a bumped pipeline config

PROV_V1 = Provenance(code_sha=CODE_SHA, bundle_version=BUNDLE, pipeline_version=PIPE_V1)
PROV_V2 = Provenance(code_sha=CODE_SHA, bundle_version=BUNDLE, pipeline_version=PIPE_V2)


def _key(pipeline_version: str) -> GraphCacheKey:
    return GraphCacheKey(code_sha=CODE_SHA, bundle_version=BUNDLE, pipeline_version=pipeline_version)


class _Ext:
    def __init__(self, entities=None, relationships=None, spans=None):
        self.entities = entities or []
        self.relationships = relationships or []
        self.spans = spans or []


def _sources():
    """One source whose extracted entities carry the locator + a bridge key.

    The runner stamps the provenance triple onto these rows on write — the rows are
    deliberately triple-free here so the assertion that the triple was STAMPED (not
    pre-supplied) is meaningful.
    """
    ents = [
        {"entity_id": "E1", "source_id": LOCATOR, "canonical_key": "ORG|acme"},
        {"entity_id": "E2", "source_id": LOCATOR, "canonical_key": "PRODUCT|widget"},
    ]
    return [IngestSource("acme-doc", [_Ext(entities=ents)])]


class _InMemoryLake:
    """Real in-memory lake: the runner writes rows here, and ``query`` genuinely
    evaluates the ``graph_cache_presence`` WHERE clause against them.

    Distinct from the earlier ``_FakeLake`` (which returned canned rows): here the
    HIT/MISS is computed from ACTUAL stored state by matching the parsed
    ``col = $bind`` predicates of the real generated SurrealQL — no test theater.
    """

    def __init__(self):
        self.entities: list[dict] = []
        self.relationships: list[dict] = []
        self.spans: list[dict] = []
        self._cp: dict[str, dict] = {}

    # -- run_ingestion_batch write surface --
    def checkpoint_get(self, run_id):
        return self._cp.get(run_id)

    def checkpoint_save(self, row):
        self._cp[row["run_id"]] = dict(row)

    def upsert_entities(self, rows):
        self.entities.extend(dict(r) for r in rows)
        return len(rows)

    def upsert_relationships(self, rows):
        self.relationships.extend(dict(r) for r in rows)
        return len(rows)

    def upsert_spans(self, rows):
        self.spans.extend(dict(r) for r in rows)
        return len(rows)

    # -- the read graph_cache_presence issues --
    def query(self, sql, binds=None):
        binds = binds or {}
        if not sql.strip().startswith("SELECT source_id FROM entity"):
            return []
        predicates = re.findall(r"(\w+)\s*=\s*\$(\w+)", sql)
        return [
            {"source_id": row.get("source_id")}
            for row in self.entities
            if all(row.get(col) == binds.get(bind) for col, bind in predicates)
        ]


def test_run_ingestion_batch_stamps_the_triple_on_persisted_rows():
    lake = _InMemoryLake()
    res = run_ingestion_batch(lake, _sources(), provenance=PROV_V1, run_id="r1", embed_fn=None)
    assert res.status == "done" and res.entities == 2
    # ACTUAL stored state carries the full triple (the runner stamped it — the input
    # rows had no provenance fields).
    assert lake.entities
    for row in lake.entities:
        assert row["code_sha"] == CODE_SHA
        assert row["bundle_version"] == BUNDLE
        assert row["pipeline_version"] == PIPE_V1
        assert row["corroboration_status"] == "uncorroborated"


def test_hit_on_same_pipeline_version_miss_on_bump():
    lake = _InMemoryLake()
    run_ingestion_batch(lake, _sources(), provenance=PROV_V1, run_id="r1", embed_fn=None)

    q = GraphCacheQuery(lake)
    # same triple → HIT (the cached extraction is found for this locator)
    same = q.presence(_key(PIPE_V1), source_graph_id=LOCATOR)
    assert same.exists is True
    assert same.source_graph_ids == (LOCATOR,)
    assert same.entity_count == 2

    # bumped pipeline_version → MISS (a different identity ⇒ re-extract required)
    bumped = q.presence(_key(PIPE_V2), source_graph_id=LOCATOR)
    assert bumped.exists is False
    assert bumped.entity_count == 0
    assert bumped.source_graph_ids == ()


def test_discrimination_holds_on_canonical_key_locator_too():
    lake = _InMemoryLake()
    run_ingestion_batch(lake, _sources(), provenance=PROV_V1, run_id="r1", embed_fn=None)
    q = GraphCacheQuery(lake)
    assert q.exists(_key(PIPE_V1), canonical_key="ORG|acme") is True
    assert q.exists(_key(PIPE_V2), canonical_key="ORG|acme") is False


def test_reextraction_under_bumped_pipeline_lands_and_is_discoverable():
    # The full live-mode cycle: a MISS triggers re-extraction; the client ingests the
    # new graph under the bumped triple; the new identity is then itself a HIT, while
    # the old extraction also remains discoverable under its own triple.
    lake = _InMemoryLake()
    run_ingestion_batch(lake, _sources(), provenance=PROV_V1, run_id="r1", embed_fn=None)
    run_ingestion_batch(lake, _sources(), provenance=PROV_V2, run_id="r2", embed_fn=None)

    q = GraphCacheQuery(lake)
    assert q.exists(_key(PIPE_V1), source_graph_id=LOCATOR) is True  # original still present
    assert q.exists(_key(PIPE_V2), source_graph_id=LOCATOR) is True  # re-extraction now hits

    # the two triples address DISJOINT row sets (provenance keeps them distinct).
    v1_rows = graph_cache_presence(lake, _key(PIPE_V1), source_graph_id=LOCATOR)
    v2_rows = graph_cache_presence(lake, _key(PIPE_V2), source_graph_id=LOCATOR)
    assert v1_rows.entity_count == 2 and v2_rows.entity_count == 2
    assert len(lake.entities) == 4  # 2 per ingest, kept apart by pipeline_version
