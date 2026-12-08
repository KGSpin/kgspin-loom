"""Unit tests for the shadow-mode eval harness.

Offline (no DB, no LLM): the Wilson-LB math, the isolated ShadowStore
(no live-graph capability + retention/TTL), the write guard + read-only client,
the divergence logger's retained agreement denominator, and the
full-coverage IPW export.
"""

from __future__ import annotations

import logging

import pytest

from kgspin_loom.core.read_only_client import ReadOnlyGraphClient
from kgspin_loom.core.write_guard import (
    SHADOW_MODE_ENV,
    LiveWriteBlocked,
    guard_live_write,
    shadow_guard,
    shadow_mode_active,
)
from kgspin_loom.eval.divergence_logger import DivergenceLogger
from kgspin_loom.eval.wilson_lb import GradedSample, wilson_lower_bound, z_for_confidence
from kgspin_loom.export.shadow_export import (
    StratificationConfig,
    build_audit_worklist,
    build_records,
    stratified_with_ipw,
)
from kgspin_loom.store.shadow_store import ShadowPrediction, ShadowStore


def _pred(pid, *, surface="X", master="m1", conf=0.9, when=0.0):
    return ShadowPrediction(
        prediction_id=pid,
        surface=surface,
        master_id=master,
        calibrated_confidence=conf,
        model_id="mock-v0",
        model_hash="deadbeef",
        cascade_version="cas-v1",
        calibration_map_id="cal-v1",
        recorded_at=when,
    )


# ── Wilson lower bound ────────────────────────────────────────────────────────
def test_wilson_100_of_100_is_about_0_963():
    # Sanity check: a perfect graded sample still floors < 1.0
    assert round(wilson_lower_bound(100, 100), 3) == 0.963


def test_wilson_empty_sample_is_zero():
    assert wilson_lower_bound(0, 0) == 0.0  # no evidence → no floor


def test_wilson_monotonic_and_below_point_estimate():
    lb95 = wilson_lower_bound(95, 100)
    assert 0.0 < lb95 < 0.95  # strictly below the optimistic 0.95 point estimate
    # more graded items at the same rate → a tighter (higher) lower bound
    assert wilson_lower_bound(950, 1000) > lb95


def test_wilson_z_value_for_95_percent():
    assert round(z_for_confidence(0.95), 4) == 1.9600


def test_wilson_rejects_successes_over_n():
    with pytest.raises(ValueError):
        wilson_lower_bound(11, 10)


def test_graded_sample_basis_is_human_audit_not_gold_overlap():
    # The bound is computed on human-audited TPs, never gold-overlap.
    gs = GradedSample(audited_true_positives=100, graded_n=100)
    d = gs.to_dict()
    assert round(d["wilson_lower_bound"], 3) == 0.963
    assert d["point_estimate"] == 1.0
    assert "gold" in d["basis"].lower() and "NOT gold-overlap" in d["basis"]


# ── isolated ShadowStore ──────────────────────────────────────────────────────
def test_shadow_store_has_no_live_graph_write_capability():
    # the structural half of the bright line: no merge / canonical_id-write method.
    store = ShadowStore()
    for forbidden in (
        "upsert", "upsert_entities", "upsert_relationships", "persist",
        "persist_resolution", "merge", "stamp_canonical_id", "apply_schema", "wipe",
    ):
        assert not hasattr(store, forbidden), f"ShadowStore must not expose {forbidden}"


def test_shadow_store_record_is_idempotent_on_prediction_id():
    store = ShadowStore()
    store.record(_pred("p1", conf=0.5))
    store.record(_pred("p1", conf=0.9))  # same id → replace, not duplicate
    assert store.count() == 1
    assert store.predictions()[0].calibrated_confidence == 0.9
    assert store.known_ids() == {"p1"}


def test_shadow_store_max_records_evicts_fifo():
    store = ShadowStore(max_records=2)
    store.record(_pred("p1"))
    store.record(_pred("p2"))
    store.record(_pred("p3"))  # evicts oldest (p1)
    assert store.count() == 2
    assert store.known_ids() == {"p2", "p3"}


def test_shadow_store_ttl_expires_stale_rows():
    clock = {"t": 1000.0}
    store = ShadowStore(ttl_seconds=100, now=lambda: clock["t"])
    store.record(_pred("old"))           # recorded_at = 1000
    clock["t"] = 1050.0
    store.record(_pred("fresh"))         # recorded_at = 1050
    clock["t"] = 1101.0                  # now-ttl = 1001 → 'old' (1000) expires
    assert store.prune() == 1
    assert store.known_ids() == {"fresh"}


# ── write guard + read-only client ────────────────────────────────────────────
def test_guard_live_write_is_noop_when_not_in_shadow_mode(monkeypatch):
    monkeypatch.delenv(SHADOW_MODE_ENV, raising=False)
    assert shadow_mode_active() is False
    guard_live_write("upsert_entities")  # must NOT raise outside shadow mode


def test_guard_trips_and_logs_critical_in_shadow_mode(caplog):
    with shadow_guard():
        assert shadow_mode_active() is True
        with caplog.at_level(logging.CRITICAL, logger="kgspin_loom.write_guard"):
            with pytest.raises(LiveWriteBlocked) as ei:
                guard_live_write("stamp_canonical_id", entity_id="e1")
        assert ei.value.payload["event"] == "LIVE_WRITE_BLOCKED"
        assert ei.value.payload["operation"] == "stamp_canonical_id"
        assert any("LIVE_WRITE_BLOCKED" in r.message for r in caplog.records)


def test_env_var_activates_shadow_mode(monkeypatch):
    # Activated by an immutable env var, not a DB flag.
    monkeypatch.setenv(SHADOW_MODE_ENV, "SHADOW")
    assert shadow_mode_active() is True
    monkeypatch.setenv(SHADOW_MODE_ENV, "LIVE")
    assert shadow_mode_active() is False


class _FakeConn:
    """Stand-in for the raw SurrealDB connection behind ``LoomClient.db``."""

    def __init__(self, parent):
        self.parent = parent

    def query(self, sql, binds=None):
        self.parent.writes.append(f"db.query:{sql}")  # would be a LIVE mutation
        return []


class _RealSurfaceClient:
    """Mirrors the REAL ``LoomClient`` surface: HAS the mutators + a ``.db`` connection.

    Critical for a non-tautological test: against the real client an
    un-enumerated mutator returns a bound method, not ``AttributeError`` — so the
    facade's default-deny must be what blocks it, not the stub merely lacking it.
    """

    def __init__(self):
        self.writes: list[str] = []
        self._db = _FakeConn(self)

    @property
    def db(self):  # the raw connection — must be UNREACHABLE through the facade
        return self._db

    def query(self, sql, binds=None):
        return []

    # --- the real mutator surface (all must be blocked by the facade) ---
    def upsert(self, *a, **k):
        self.writes.append("upsert")
        return 1

    def upsert_anti_alias(self, *a, **k):  # an un-enumerated mutator
        self.writes.append("upsert_anti_alias")
        return 1

    def upsert_entities(self, *a, **k):
        self.writes.append("upsert_entities")
        return 1

    def wipe(self, *a, **k):
        self.writes.append("wipe")

    def apply_schema(self):
        self.writes.append("apply_schema")

    # --- reads (forwarded) ---
    def match_master(self, *a, **k):
        return []

    def fetch_all(self, *a, **k):
        return []


def test_read_only_client_forwards_reads():
    client = _RealSurfaceClient()
    roc = ReadOnlyGraphClient(client)
    assert roc.query("SELECT * FROM entity;") == []  # read forwarded
    assert roc.match_master("NVDA", table="company_master") == []
    assert roc.fetch_all("entity") == []


def test_read_only_client_blocks_mutating_sql():
    from kgspin_loom.snapping.io.shadow_writer import LiveGraphWriteBlocked
    roc = ReadOnlyGraphClient(_RealSurfaceClient())
    with pytest.raises(LiveGraphWriteBlocked):
        roc.query("UPDATE entity SET canonical_id = 'x';")


def test_read_only_client_default_deny_blocks_real_mutators_and_db(caplog):
    # A DEFAULT-DENY allowlist. Against the REAL client
    # surface, upsert_anti_alias (un-enumerated) AND the raw .db connection must each
    # be blocked + trip the guard — and NO write must reach the underlying client.
    client = _RealSurfaceClient()
    roc = ReadOnlyGraphClient(client)

    with shadow_guard():  # armed → a trip is CRITICAL + fatal
        with caplog.at_level(logging.CRITICAL, logger="kgspin_loom.write_guard"):
            # the un-enumerated mutator the deep review found reachable
            with pytest.raises(LiveWriteBlocked):
                roc.upsert_anti_alias([{"pair_key": "x"}])
            # the raw connection that bypassed the whole facade — blocked on ACCESS
            with pytest.raises(LiveWriteBlocked):
                _ = roc.db
            # for completeness, the obvious writers too
            with pytest.raises(LiveWriteBlocked):
                roc.upsert_entities([{"entity_id": "e"}])
            with pytest.raises(LiveWriteBlocked):
                roc.wipe("entity")

    # the guard fired (structured CRITICAL near-miss) for each attempt...
    trips = [r for r in caplog.records if "LIVE_WRITE_BLOCKED" in r.getMessage()]
    assert len(trips) >= 4
    # ...and CRUCIALLY: not a single write reached the underlying client.
    assert client.writes == []


def test_read_only_client_default_deny_blocks_even_without_shadow_mode(monkeypatch):
    # outside shadow mode the facade is STILL structurally read-only (no guard log,
    # but the write is uncallable).
    from kgspin_loom.snapping.io.shadow_writer import LiveGraphWriteBlocked
    monkeypatch.delenv(SHADOW_MODE_ENV, raising=False)
    client = _RealSurfaceClient()
    roc = ReadOnlyGraphClient(client)
    for attempt in (
        lambda: roc.upsert_anti_alias([{"pair_key": "x"}]),
        lambda: roc.db,
        lambda: roc.apply_schema(),
    ):
        with pytest.raises(LiveGraphWriteBlocked):
            attempt()
    assert client.writes == []


# ── divergence logger retains the agreement set ───────────────────────────────
def test_divergence_logger_retains_agreement_denominator():
    dl = DivergenceLogger(agreement_sample_size=1)
    dl.record(surface="a", champion_master_id="m1", challenger_master_id="m1", prediction_id="1")
    dl.record(surface="b", champion_master_id="m1", challenger_master_id="m1", prediction_id="2")
    dl.record(surface="c", champion_master_id=None, challenger_master_id="m2", prediction_id="3")
    s = dl.summary()
    # The agreement count (denominator) is preserved in full — not discarded.
    assert s["n_total"] == 3 and s["n_agree"] == 2 and s["n_diverge"] == 1
    assert s["agreement_rate"] == round(2 / 3, 4)
    # divergences kept in full; agreement INSTANCES capped by the sample size...
    assert len(s["divergences"]) == 1
    assert len(s["agreement_sample"]) == 1  # cap honored
    # ...but the COUNT (denominator) is still the true 2, not the capped 1.
    assert s["n_agree"] == 2


def test_divergence_logger_is_idempotent_on_prediction_id():
    dl = DivergenceLogger()
    dl.record(surface="a", champion_master_id="m1", challenger_master_id="m2", prediction_id="dup")
    dl.record(surface="a", champion_master_id="m1", challenger_master_id="m2", prediction_id="dup")
    assert dl.summary()["n_total"] == 1  # re-recorded id is a no-op (resume-safe)


# ── full-coverage IPW export ──────────────────────────────────────────────────
def _records_across_strata():
    preds = []
    for i in range(5):
        preds.append(_pred(f"low{i}", conf=0.2))
    for i in range(3):
        preds.append(_pred(f"mid{i}", conf=0.7))
    for i in range(10):
        preds.append(_pred(f"high{i}", conf=0.95))
    return build_records(preds)


def test_export_full_is_complete_no_sampling():
    # The default loom export is the FULL set, no sampling.
    recs = _records_across_strata()
    assert len(recs) == 18


def test_stratified_sample_covers_full_distribution_not_high_skew():
    # Every populated band is sampled — low/mid/high, never high-only.
    recs = _records_across_strata()
    sample = stratified_with_ipw(recs, StratificationConfig(per_stratum_cap=2))
    strata = {r.provenance["sample_stratum"] for r in sample}
    assert strata == {"low", "mid", "high"}  # the tail is represented, not skewed out
    # cap honored per band: 2 + 2 + 2 = 6
    assert len(sample) == 6


def test_stratified_sample_attaches_ipw_weights():
    # Inclusion probability + IPW weight stamped so bias is correctable.
    recs = _records_across_strata()
    sample = stratified_with_ipw(recs, StratificationConfig(per_stratum_cap=2))
    highs = [r for r in sample if r.provenance["sample_stratum"] == "high"]
    h = highs[0]
    # high band: 10 population, 2 sampled → p=0.2, weight=5.0
    assert h.provenance["stratum_population"] == 10
    assert h.provenance["stratum_sampled"] == 2
    assert h.provenance["inclusion_probability"] == pytest.approx(0.2)
    assert h.provenance["ipw_weight"] == pytest.approx(5.0)


def test_stratified_sample_is_seeded_probability_sample_reproducible():
    # A SEEDED SRSWOR, not a deterministic head-slice — so the
    # stamped IPW weights are valid, while the export stays reproducible.
    recs = build_records([_pred(f"high{i}", conf=0.95) for i in range(10)])
    cfg = StratificationConfig(per_stratum_cap=3, seed=42)
    a = [r.provenance["prediction_id"] for r in stratified_with_ipw(recs, cfg)]
    b = [r.provenance["prediction_id"] for r in stratified_with_ipw(recs, cfg)]
    assert a == b                       # same seed → identical sample (reproducible)
    assert len(set(a)) == 3             # a genuine 3-of-10 draw
    all_ids = {r.provenance["prediction_id"] for r in recs}
    assert set(a).issubset(all_ids)     # drawn from the full band, not fabricated
    # a different seed is allowed to draw a different subset (it is random, not head)
    other = [r.provenance["prediction_id"] for r in stratified_with_ipw(
        recs, StratificationConfig(per_stratum_cap=3, seed=7))]
    assert set(other).issubset(all_ids) and len(set(other)) == 3


def test_build_audit_worklist_produces_gradable_rows():
    # The harness PRODUCES the worklist; verdicts are filled by a human.
    recs_preds = [_pred(f"high{i}", conf=0.95) for i in range(4)]
    worklist = build_audit_worklist(recs_preds, config=StratificationConfig(per_stratum_cap=2))
    assert len(worklist) == 2
    row = worklist[0]
    assert row["surface"] and row["proposed_master_id"]
    assert row["human_verdict"] is None  # blank — auditor fills against source text
    assert "ipw_weight" in row


def test_export_record_demotes_confidence_without_context():
    # Honesty: a confidence missing its calibration context is demoted, not crashed.
    p = ShadowPrediction(
        prediction_id="nocontext", surface="Z", master_id="m1",
        calibrated_confidence=0.8, model_id="m", model_hash="h",
        cascade_version="", calibration_map_id="",  # context incomplete
    )
    rec = build_records([p])[0]
    assert rec.calibrated_confidence is None
    assert rec.provenance["confidence_demoted"]["original_calibrated_confidence"] == 0.8
