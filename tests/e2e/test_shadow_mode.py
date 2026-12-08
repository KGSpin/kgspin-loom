"""Smoke / E2E validation for shadow mode.

The isolation proof: a shadow run over a replay slice produces predictions in the
isolated store while the live ``world`` graph remains COMPLETELY untouched (zero
merges, zero ``canonical_id`` stamps, byte-identical before/after), and no model is called
(the judge is a deterministic mock).

Two layers:

  * :func:`test_e2e_shadow_isolation_in_memory` — always runs (no DB, no LLM). Proves
    the read path is physically write-protected, the live-graph snapshot is
    byte-identical across the run, the store accumulates, the export conforms, and
    the Wilson-LB sanity holds (100/100 → ≈0.963).

  * :func:`test_e2e_shadow_isolation_live_db` — needs a live graph store
    (``live_db``; always skipped here, since loom ships no store client). Snapshots the live ``resolve_view`` before/after a
    shadow run driven through the REAL ``LoomServiceAdapter`` over a
    ``ReadOnlyGraphClient`` and asserts the view is byte-identical (0 merges).

Run directly::

    pytest tests/e2e/test_shadow_mode.py -v
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

# self-contained path shim (kept so the file also runs standalone)
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kgspin_loom.api.loom_service import MasterCandidate  # noqa: E402
from kgspin_loom.core.read_only_client import ReadOnlyGraphClient  # noqa: E402
from kgspin_loom.core.write_guard import (  # noqa: E402
    SHADOW_MODE_ENV,
    LiveWriteBlocked,
    shadow_mode_active,
)
from kgspin_loom.eval.divergence_logger import DivergenceLogger  # noqa: E402
from kgspin_loom.eval.wilson_lb import GradedSample  # noqa: E402
from kgspin_loom.export.shadow_export import build_records, export_full  # noqa: E402
from kgspin_loom.harness import (  # noqa: E402
    InMemoryReadSource,
    RunConfig,
    ShadowItem,
    ShadowMockJudge,
    ShadowRunner,
)
from kgspin_loom.schemas.export import ShadowExportRecord  # noqa: E402
from kgspin_loom.snapping.io.shadow_writer import LiveGraphWriteBlocked  # noqa: E402
from kgspin_loom.store.shadow_store import ShadowStore  # noqa: E402


class _FakeLiveGraph:
    """A stand-in 'live world graph': read-only SELECT, never mutated by the run."""

    def __init__(self, entity_rows):
        self.entity_rows = entity_rows

    def query(self, sql, binds=None):
        s = sql.strip().upper()
        if s.startswith("SELECT"):
            return list(self.entity_rows)
        raise AssertionError(f"unexpected non-read query reached the fake graph: {sql!r}")

    def snapshot(self) -> str:
        return json.dumps(self.entity_rows, sort_keys=True, default=str)


def _replay_slice():
    return [
        ShadowItem("NVDA", "COMPANY", "scrubbed: nvidia makes the dgx spark"),
        ShadowItem("DGX Spark", "PRODUCT", "scrubbed: dgx spark is a product"),
        ShadowItem("Vision Pro", "PRODUCT", "scrubbed: apple vision pro"),
        ShadowItem("ghost-surface", "COMPANY", "scrubbed: no candidate here"),
    ]


def _read_source():
    return InMemoryReadSource(
        {
            "NVDA": [MasterCandidate(
                master_id="company_master:0001045810", canonical_name="NVIDIA CORP",
                entity_type="company_master", score=1.0, provenance="exact_alias")],
            "DGX Spark": [MasterCandidate(
                master_id="company_master:0001045810", canonical_name="NVIDIA CORP",
                entity_type="company_master", score=0.5, provenance="retrieved")],
            "Vision Pro": [MasterCandidate(
                master_id="company_master:0000320193", canonical_name="APPLE INC",
                entity_type="company_master", score=0.5, provenance="retrieved")],
            "ghost-surface": [],
        }
    )


def test_e2e_shadow_isolation_in_memory(monkeypatch, tmp_path):
    # rev F: shadow mode armed by the immutable env var (not a DB flag).
    monkeypatch.setenv(SHADOW_MODE_ENV, "SHADOW")
    assert shadow_mode_active() is True

    # the 'live world graph' — capture a byte-snapshot BEFORE the run
    live = _FakeLiveGraph([
        {"entity_id": "company_master:0001045810", "canonical_surface": "NVIDIA CORP",
         "canonical_id": None, "merge_lineage": []},
        {"entity_id": "company_master:0000320193", "canonical_surface": "APPLE INC",
         "canonical_id": None, "merge_lineage": []},
    ])
    before = live.snapshot()
    before_deep = copy.deepcopy(live.entity_rows)

    # the read path is the read-only client over the live graph — physically no write
    read_only = ReadOnlyGraphClient(live)
    # a direct write attempt trips the guard (structured CRITICAL near-miss + fatal)
    with pytest.raises((LiveWriteBlocked, LiveGraphWriteBlocked)):
        read_only.upsert_entities([{"entity_id": "x"}])

    # 1. run shadow mode over a replay slice
    store = ShadowStore(max_records=10_000, ttl_seconds=7 * 24 * 3600)
    judge = ShadowMockJudge()
    dl = DivergenceLogger(agreement_sample_size=50)
    runner = ShadowRunner(
        _read_source(), judge, store,
        config=RunConfig(run_id="e2e-smoke", cascade_version="cascade-v1",
                         calibration_map_id="calmap-v1"),
        divergence_logger=dl,
    )
    report = runner.run(_replay_slice())

    # 2. the live graph is byte-identical → ZERO merges, zero canonical_id stamps
    assert live.snapshot() == before
    assert live.entity_rows == before_deep
    assert judge.invocations and all(inv["wrote"] is False for inv in judge.invocations)

    # 3. the isolated store accumulated predictions
    assert report.n_predicted == 4
    assert store.count() == 4

    # 4. export conforms to the ShadowExportRecord schema
    records = build_records(store.predictions())
    assert all(isinstance(r, ShadowExportRecord) for r in records)
    out = export_full(store.predictions(), tmp_path / "labels.jsonl")
    assert (tmp_path / "labels.jsonl").exists() and len(out) == 4

    # 4b. champion-challenger divergence captured WITH the agreement denominator (rev B)
    s = dl.summary()
    assert s["n_total"] == 4 and s["n_agree"] + s["n_diverge"] == 4
    assert s["n_diverge"] >= 1  # the retrieval-only surfaces diverge from the conservative champion

    # 4c. Wilson-LB sanity (rev A): a 100/100 human-audited sample floors at ≈0.963
    assert round(GradedSample(audited_true_positives=100, graded_n=100).lower_bound, 3) == 0.963


# ── optional live-DB proof: real resolve_view byte-identical before/after ─────
pytestmark_live = pytest.mark.live_db


def _connect_shadow_db():
    # loom ships no database client. The live shadow-isolation proof needs a
    # resolved ``GraphStore`` from a graph store implementing the interface. The
    # in-memory shadow test above is the always-run proof; the live variants skip.
    pytest.skip("loom is DB-agnostic; the live shadow proof needs a graph store implementing the interface")


@pytest.mark.live_db
def test_e2e_shadow_isolation_live_db(monkeypatch):
    try:
        client = _connect_shadow_db()
    except Exception as exc:  # server down / lib missing → skip
        pytest.skip(f"SurrealDB instance not reachable: {exc}")
    try:
        from kgspin_loom.api.loom_service import LoomServiceAdapter
        from kgspin_loom.schemas.contracts import flatten_search_terms
        from kgspin_loom.storage.views import CanonicalIndex

        # seed one company master so reads return a candidate. Built inline as a
        # generic master row — the EDGAR-specific company_master_row builder left
        # the repo in the boundary-correction strip; the master table is generic.
        client.upsert_company_master([{
            "cik": "0001045810", "ticker": "NVDA", "tickers": ["NVDA"],
            "name": "NVIDIA CORP", "sic": "3674", "sic_description": "Semiconductors",
            "sic_class": "semiconductors", "exchanges": ["NASDAQ"], "domain": "financial",
            "loaded": True,
            "search_terms": flatten_search_terms(
                None, extra=["NVDA", "NVIDIA CORP", "3674", "Semiconductors",
                             "0001045810", "NASDAQ"]),
        }])

        # snapshot the live resolve_view + entity count BEFORE the shadow run
        before_view = json.dumps(
            CanonicalIndex.from_client(client).resolve_view(), sort_keys=True, default=str)
        before_entities = client.count("entity")

        monkeypatch.setenv(SHADOW_MODE_ENV, "SHADOW")
        # the read source is the REAL adapter over a READ-ONLY client (rev D)
        read_only = ReadOnlyGraphClient(client)
        adapter = LoomServiceAdapter(read_only)
        store = ShadowStore()
        runner = ShadowRunner(
            adapter, ShadowMockJudge(), store,
            config=RunConfig(run_id="e2e-live", cascade_version="cascade-v1",
                             calibration_map_id="calmap-v1"),
            divergence_logger=DivergenceLogger(),
        )
        report = runner.run([
            ShadowItem("NVDA", "COMPANY", "scrubbed-nvda"),
            ShadowItem("NVIDIA Corporation", "COMPANY", "scrubbed-nvidia"),
        ])

        # the live view is byte-identical → 0 merges; the store accumulated
        after_view = json.dumps(
            CanonicalIndex.from_client(client).resolve_view(), sort_keys=True, default=str)
        assert after_view == before_view
        assert client.count("entity") == before_entities
        assert report.n_predicted == 2 and store.count() == 2
    finally:
        client.wipe("entity", "relationship", "company_master", "clinical_master")
        client.close()


@pytest.mark.live_db
def test_e2e_read_only_client_blocks_real_writes_and_db(monkeypatch):
    """Against a real store client, upsert_anti_alias and .db are
    blocked + trip the guard — and the live graph is provably unchanged."""
    try:
        client = _connect_shadow_db()
    except Exception as exc:
        pytest.skip(f"SurrealDB instance not reachable: {exc}")
    try:
        from kgspin_loom.core.write_guard import LiveWriteBlocked

        monkeypatch.setenv(SHADOW_MODE_ENV, "SHADOW")
        before = client.count("anti_alias")
        roc = ReadOnlyGraphClient(client)

        # the un-enumerated mutator the deep review found reachable (real bound method
        # on the live client) — must be denied by the facade's allowlist + trip guard
        with pytest.raises(LiveWriteBlocked):
            roc.upsert_anti_alias([{"pair_key": "X|Y", "left": "X", "right": "Y"}])
        # the raw connection that bypassed the facade entirely — blocked on access
        with pytest.raises(LiveWriteBlocked):
            _ = roc.db
        # a read still works through the facade
        assert isinstance(roc.count("anti_alias"), int)

        # nothing was written to the live graph
        assert client.count("anti_alias") == before
    finally:
        client.wipe("entity", "relationship", "company_master", "clinical_master")
        try:
            client.db.query("REMOVE TABLE IF EXISTS anti_alias;")
        except Exception:
            pass
        client.close()
