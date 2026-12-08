"""L1 unit tests (no DB): generic resilience + progress-stream contracts.

The EDGAR/CT.gov fetch, 10-Q selection, master mapping, and extraction paths left
the repo with the ``sources/`` package (loom owns join/stitch execution only). What
remains here is the DOMAIN-AGNOSTIC infrastructure those paths were built on — the
circuit breaker / retry policy and the SSE progress-event + cleanup-scope contracts —
which other loom paths (the descoped lazy-load stream, any future lander shim) still
depend on. Network is never touched.
"""

from __future__ import annotations

import pytest

from kgspin_loom.progress import (
    CleanupScope, done, error, extracting, fetching, loading,
)
from kgspin_loom.resilience import (
    CircuitBreaker, CircuitOpen, RetryPolicy, UpstreamRejection, run_resilient,
)


# ── resilience: circuit breaker ───────────────────────────────────────────────
def test_circuit_breaker_opens_and_resets():
    clock = [0.0]
    cb = CircuitBreaker(failure_threshold=2, reset_timeout=10.0, clock=lambda: clock[0])
    assert cb.allow()
    cb.record_failure(); assert cb.state == "closed" and cb.allow()
    cb.record_failure(); assert cb.state == "open" and not cb.allow()  # 2 → open
    clock[0] = 9.0; assert not cb.allow()                              # still cooling
    clock[0] = 10.0; assert cb.allow() and cb.state == "half_open"     # probe admitted
    cb.record_success(); assert cb.state == "closed"


def test_run_resilient_retries_then_succeeds_with_backoff():
    delays, attempts = [], [0]

    def perform():
        attempts[0] += 1
        if attempts[0] < 3:
            return ("retry", 503, "degraded")
        return ("ok", "VALUE")

    out = run_resilient(perform, policy=RetryPolicy(max_retries=3, base_delay=1.0),
                        breaker=CircuitBreaker(), sleep=delays.append, label="t")
    assert out == "VALUE" and attempts[0] == 3
    assert delays == [1.0, 2.0]  # exponential: base·2^0, base·2^1


def test_run_resilient_exhausts_then_raises_classified_and_trips_breaker():
    cb = CircuitBreaker(failure_threshold=1)
    with pytest.raises(UpstreamRejection) as ei:
        run_resilient(lambda: ("retry", 429, "rate limited"),
                      policy=RetryPolicy(max_retries=2, base_delay=0.0),
                      breaker=cb, sleep=lambda _s: None, label="upstream")
    assert ei.value.status == 429
    assert cb.state == "open"  # one exhausted call == one breaker failure → open at threshold 1
    # breaker now fast-fails without calling perform
    with pytest.raises(CircuitOpen):
        run_resilient(lambda: ("ok", 1), policy=RetryPolicy(), breaker=cb, label="upstream")


def test_run_resilient_miss_does_not_trip_breaker():
    cb = CircuitBreaker(failure_threshold=1)
    assert run_resilient(lambda: ("miss", None), policy=RetryPolicy(), breaker=cb) is None
    assert cb.state == "closed"  # a 404 is a clean miss, service is UP


# ── progress events + cancellation ────────────────────────────────────────────
def test_progress_event_sse_and_phases():
    ev = fetching("getting X", spans=2)
    assert ev.phase == "fetching" and ev.counts == {"spans": 2} and ev.ok
    sse = ev.to_sse()
    assert sse.startswith("event: fetching\n") and "data: " in sse and sse.endswith("\n\n")
    assert error("boom", detail="d").ok is False
    assert [e.phase for e in (fetching("a"), extracting("b"), loading("c"), done("d"))] == \
        ["fetching", "extracting", "loading", "done"]


def test_cleanup_scope_runs_callbacks_reversed_once():
    order = []
    scope = CleanupScope("t")
    scope.on_cleanup(lambda: order.append(1))
    scope.on_cleanup(lambda: order.append(2))
    scope.close()
    scope.close()  # idempotent
    assert order == [2, 1]
