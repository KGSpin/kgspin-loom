"""Integration tests for the shadow-mode runner.

Verifies the ShadowRunner orchestrates the flow between the model-agnostic judge and
the isolated ShadowStore, logs champion-challenger divergences (retaining the
agreement denominator), and is idempotent/resumable. Offline (no DB, no LLM).

A final test drives the SAME runner with kgspin-core's ``MockJudge`` through loom's
duck-typed :class:`Judge` interface — proving the seam is genuinely model-agnostic —
skipping cleanly if core is not importable in this environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from kgspin_loom.api.loom_service import MasterCandidate
from kgspin_loom.eval.divergence_logger import DivergenceLogger
from kgspin_loom.harness import (
    InMemoryReadSource,
    RunConfig,
    ShadowItem,
    ShadowMockJudge,
    ShadowRunner,
)
from kgspin_loom.store.shadow_store import ShadowStore
from sibling_paths import core_src


def _exact(master="company_master:0001045810"):
    return MasterCandidate(
        master_id=master, canonical_name="NVIDIA CORP", entity_type="company_master",
        score=1.0, provenance="exact_alias",
    )


def _retrieved(master="company_master:0001045810"):
    return MasterCandidate(
        master_id=master, canonical_name="NVIDIA CORP", entity_type="company_master",
        score=0.5, provenance="retrieved",
    )


@pytest.fixture
def read_source():
    return InMemoryReadSource(
        {
            "NVDA": [_exact()],          # exact-alias → champion + challenger agree
            "spark": [_retrieved()],     # retrieval-only → champion abstains → diverge
            "ghost": [],                 # no candidates
        }
    )


@pytest.fixture
def items():
    return [
        ShadowItem("NVDA", "COMPANY", "scrubbed-nvda"),
        ShadowItem("spark", "COMPANY", "scrubbed-spark"),
        ShadowItem("ghost", "COMPANY", "scrubbed-ghost"),
    ]


def _runner(read_source, store, judge, dl=None):
    return ShadowRunner(
        read_source, judge, store,
        config=RunConfig(run_id="run1", cascade_version="cas-v1", calibration_map_id="cal-v1"),
        divergence_logger=dl,
    )


# ── orchestration: judge → store, scrubbed context, no live write ─────────────
def test_runner_routes_predictions_to_store_only(read_source, items):
    store = ShadowStore()
    judge = ShadowMockJudge()
    report = _runner(read_source, store, judge).run(items)

    assert report.n_items == 3 and report.n_predicted == 3
    assert report.n_no_candidates == 1  # 'ghost'
    assert store.count() == 3
    # the judge was driven once per item and saw SCRUBBED context (never raw)
    assert len(judge.invocations) == 3
    assert all(inv["scrubbed_context"].startswith("scrubbed-") for inv in judge.invocations)
    assert all(inv["wrote"] is False for inv in judge.invocations)


def test_stored_predictions_carry_full_calibration_context(read_source, items):
    store = ShadowStore()
    _runner(read_source, store, ShadowMockJudge()).run(items)
    nvda = next(p for p in store.predictions() if p.surface == "NVDA")
    assert nvda.calibrated_confidence == 0.91
    assert nvda.model_id == "loom-shadow-mock-v0" and nvda.model_hash
    assert nvda.cascade_version == "cas-v1" and nvda.calibration_map_id == "cal-v1"
    assert nvda.decision == "deferred"  # mocked + non-writing


# ── champion-challenger divergence ────────────────────────────────────────────
def test_runner_logs_divergences_and_keeps_agreement_denominator(read_source, items):
    store = ShadowStore()
    dl = DivergenceLogger(agreement_sample_size=10)
    _runner(read_source, store, ShadowMockJudge(), dl).run(items)
    s = dl.summary()
    assert s["n_total"] == 3
    # 'spark' diverges (champion abstains, challenger binds); 'NVDA' + 'ghost' agree
    assert s["n_diverge"] == 1 and s["n_agree"] == 2
    assert s["divergences"][0]["surface"] == "spark"
    assert s["divergences"][0]["champion_master_id"] is None
    assert s["divergences"][0]["challenger_master_id"]


# ── idempotency / resumability ────────────────────────────────────────────────
def test_resumed_run_skips_processed_items_no_double_count(read_source, items):
    store = ShadowStore()
    dl = DivergenceLogger()
    runner = _runner(read_source, store, ShadowMockJudge(), dl)

    first = runner.run(items)
    assert first.n_predicted == 3 and first.n_skipped_resumed == 0

    # simulate an interrupted replay re-running the SAME slice
    second = runner.run(items)
    assert second.n_predicted == 0 and second.n_skipped_resumed == 3
    assert store.count() == 3            # no duplicates
    assert dl.summary()["n_total"] == 3  # divergence log not double-counted


def test_partial_resume_processes_only_new_items(read_source):
    store = ShadowStore()
    runner = _runner(read_source, store, ShadowMockJudge())
    runner.run([ShadowItem("NVDA", "COMPANY", "c1")])
    assert store.count() == 1
    # resume with the old item + a new one → only the new one is processed
    report = runner.run([ShadowItem("NVDA", "COMPANY", "c1"), ShadowItem("spark", "COMPANY", "c2")])
    assert report.n_skipped_resumed == 1 and report.n_predicted == 1
    assert store.count() == 2


# ── model-agnostic seam: drive the SAME runner with core's MockJudge ──────────
_CORE_SRC = core_src()   # KGSPIN_CORE_SRC, else the sibling checkout, else None
if _CORE_SRC is not None and str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))
try:
    from kgspin_core.resolver.model_agnostic_client import MockJudge as _CoreMockJudge  # type: ignore
    _HAVE_CORE = True
except Exception:  # pragma: no cover - environment without core
    _HAVE_CORE = False


@pytest.mark.skipif(not _HAVE_CORE, reason="kgspin-core not importable here")
def test_runner_is_model_agnostic_with_core_mock_judge(read_source, items):
    # core's MockJudge satisfies loom's duck-typed Judge interface unchanged.
    store = ShadowStore()
    judge = _CoreMockJudge(model_id="mock-judge-v0", confidence=0.88)
    from kgspin_loom.harness.judge import Judge
    assert isinstance(judge, Judge)  # runtime-checkable structural conformance
    report = _runner(read_source, store, judge).run(items)
    assert report.n_predicted == 3 and store.count() == 3
    nvda = next(p for p in store.predictions() if p.surface == "NVDA")
    assert nvda.calibrated_confidence == 0.88 and nvda.model_id == "mock-judge-v0"
    # core's MockJudge recorded the scrubbed context too (proves the boundary)
    assert any(inv["scrubbed_context"] == "scrubbed-nvda" for inv in judge.invocations)
