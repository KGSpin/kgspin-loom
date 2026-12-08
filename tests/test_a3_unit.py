"""Unit tests — batch runner.

Pure/offline: no SurrealDB, no network. A tiny in-memory fake client exercises the
runner's checkpoint/never-fatal/provenance contract.
"""

from __future__ import annotations

from pathlib import Path

from kgspin_loom.ingest.batch_runner import (
    IngestSource,
    Provenance,
    run_ingestion_batch,
    stamp_provenance,
)

# A generic injected provenance — the runner is blind to where the version pin came
# from (an external lander injects it via Provenance, never hardcoded in the runner).
_PROV = Provenance(code_sha="s", bundle_version="lander-bundle-v1", pipeline_version="pv1")


# ── a minimal in-memory client (checkpoint + upserts) ─────────────────────────
class FakeClient:
    def __init__(self):
        self.entities, self.relationships, self.spans = [], [], []
        self._cp = None

    def checkpoint_get(self, run_id):
        return self._cp

    def checkpoint_save(self, row):
        self._cp = dict(row)

    def upsert_entities(self, rows, **kw):
        self.entities.extend(rows); return len(rows)

    def upsert_relationships(self, rows, **kw):
        self.relationships.extend(rows); return len(rows)

    def upsert_spans(self, rows, **kw):
        self.spans.extend(rows); return len(rows)


class _Ext:
    def __init__(self, entities=None, relationships=None, spans=None):
        self.entities = entities or []
        self.relationships = relationships or []
        self.spans = spans or []


def _ent(eid):
    return {"entity_id": eid, "corroboration_status": "authoritative"}  # batch must override


def _rel(rid):
    return {"rel_id": rid}


# ── batch_runner: domain-agnostic boundary, as a guard ─────────────────────────
def test_batch_runner_has_no_domain_or_bundle_leak():
    src = Path("src/kgspin_loom/ingest/batch_runner.py").read_text(encoding="utf-8").lower()
    for forbidden in ("tuner", "f208081", "domain=ai", "chip", "h100", "arxiv", "unicorn", "10-q"):
        assert forbidden not in src, f"batch_runner.py leaks domain/bundle token: {forbidden!r}"


def test_stamp_provenance_sets_triple_and_strict_unverified():
    prov = Provenance(code_sha="abc123", bundle_version="bundle-X", pipeline_version="pv1")
    rows = [_ent("E1"), _ent("E2")]
    stamp_provenance(rows, prov)
    for r in rows:
        assert r["code_sha"] == "abc123"
        assert r["bundle_version"] == "bundle-X"
        assert r["pipeline_version"] == "pv1"
        assert r["corroboration_status"] == "uncorroborated"  # 'authoritative' overridden


def test_run_ingestion_batch_stamps_every_artifact():
    c = FakeClient()
    sources = [IngestSource("s1", [_Ext([_ent("E1")], [_rel("R1")], [{"sentence_text": "x"}])])]
    prov = Provenance(code_sha="sha", bundle_version="b", pipeline_version="pv")
    res = run_ingestion_batch(c, sources, provenance=prov, run_id="r", embed_fn=None)
    assert res.status == "done" and res.entities == 1 and res.relationships == 1 and res.spans == 1
    assert c.entities[0]["corroboration_status"] == "uncorroborated"
    assert c.relationships[0]["bundle_version"] == "b"


def test_run_ingestion_batch_is_never_fatal():
    """A source that raises is counted failed; later sources still ingest."""
    class Boom:
        @property
        def entities(self):
            raise RuntimeError("kaboom")

    c = FakeClient()
    sources = [
        IngestSource("bad", [Boom()]),
        IngestSource("good", [_Ext([_ent("E1")])]),
    ]
    res = run_ingestion_batch(c, sources, provenance=_PROV, run_id="r", embed_fn=None)
    assert res.sources_failed == 1 and res.sources_done == 1
    assert "bad" in res.failed_keys and "good" in res.done_keys
    assert len(c.entities) == 1  # the good source still wrote


def test_run_ingestion_batch_resumes_and_skips_done():
    c = FakeClient()
    c._cp = {  # pretend 's1' already completed in a prior run
        "done_keys": ["s1"], "failed_keys": [], "started_at": "t0", "last_cursor": "s1",
    }
    sources = [IngestSource("s1", [_Ext([_ent("E1")])]),
               IngestSource("s2", [_Ext([_ent("E2")])])]
    res = run_ingestion_batch(c, sources, provenance=_PROV, run_id="r", embed_fn=None)
    assert [e["entity_id"] for e in c.entities] == ["E2"]  # s1 skipped on resume
    assert res.sources_done == 2  # s1 (carried) + s2
