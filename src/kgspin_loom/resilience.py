"""External-API resilience: exponential backoff + circuit breaker.

A generic retry helper for callers that hit live, rate-limited services. It
requires that those calls:

  * handle 429 + 5xx with exponential backoff and a circuit breaker, and
  * **log so the failure is diagnosable at 3am** — the logs must DISTINGUISH an
    upstream rejection (their outage / our being rate-limited) from an internal
    failure (our bug). That distinction is encoded in the exception TYPES here:

      - :class:`UpstreamRejection` — the service returned 429 / 5xx, or the
        socket failed. THEIR side (or the network between us). Retried with
        backoff; trips the breaker when retries are exhausted.
      - :class:`CircuitOpen` — we are deliberately refusing to call upstream
        because it has been failing; this protects both us and them.
      - anything else (a ``KeyError`` in our parsing, say) propagates as its own
        traceback — an INTERNAL failure, never silently retried or rebranded.

The retry loop is transport-agnostic: each client supplies a ``perform`` closure
that runs ONE raw attempt and returns a tagged outcome, so the same backoff +
breaker logic wraps any transport (``requests``, stdlib ``urllib``, ...).
loom itself makes no such calls; the helper is for callers.

``sleep`` is injectable so tests exercise the 429/degraded path with zero real
delay (validate resilience, not just the happy path).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger("kgspin_loom.resilience")


# ── classified failures ───────────────────────────────────────────────────────
class UpstreamRejection(Exception):
    """The upstream service rejected/failed the request (429, 5xx, socket error).

    Carries the status (an HTTP code, or ``None`` for a transport-level error) so
    a caller / log reader can tell "they rate-limited us" (429) from "they're
    down" (503) from "the network blipped" (None) — all THEIR side, not ours.
    """

    def __init__(self, status: int | None, label: str, detail: str = "") -> None:
        self.status = status
        self.label = label
        self.detail = detail
        super().__init__(f"upstream rejection (status={status}) from {label}: {detail}")


class CircuitOpen(Exception):
    """Refusing to call upstream: too many recent upstream failures (breaker open)."""


# ── retry policy ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class RetryPolicy:
    """Exponential-backoff schedule for upstream-retryable failures."""

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0

    def backoff(self, attempt: int) -> float:
        """Delay before retry ``attempt`` (0-based): base·2^attempt, capped."""
        return min(self.max_delay, self.base_delay * (2.0**attempt))


# ── circuit breaker ───────────────────────────────────────────────────────────
@dataclass
class CircuitBreaker:
    """A minimal closed→open→half-open breaker, shared across calls to one service.

    Counts CALL-level upstream failures (one per exhausted call, not one per
    retry — retries within a call are the backoff's job, not the breaker's). After
    ``failure_threshold`` consecutive failures it OPENS and fast-fails every call
    with :class:`CircuitOpen` for ``reset_timeout`` seconds, then admits a single
    probe (half-open); a success closes it, a failure re-opens it.
    """

    failure_threshold: int = 5
    reset_timeout: float = 30.0
    clock: Callable[[], float] = field(default=time.monotonic)
    state: str = "closed"  # closed | open | half_open
    consecutive_failures: int = 0
    opened_at: float = 0.0

    def allow(self) -> bool:
        if self.state == "open":
            if self.clock() - self.opened_at >= self.reset_timeout:
                self.state = "half_open"  # admit a single probe
                return True
            return False
        return True

    def record_success(self) -> None:
        self.state = "closed"
        self.consecutive_failures = 0

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold or self.state == "half_open":
            self.state = "open"
            self.opened_at = self.clock()
            logger.warning(
                "circuit OPEN after %d consecutive upstream failures (cooldown %.0fs)",
                self.consecutive_failures, self.reset_timeout,
            )


# ── the transport-agnostic retry loop ─────────────────────────────────────────
# A ``perform`` closure runs one raw attempt and returns one of:
#   ("ok", value)              — success; value is returned to the caller
#   ("miss", value)            — definitive non-error miss (e.g. 404); NOT a
#                                breaker trip (the service is UP, our request was
#                                just a miss). value (often None) is returned.
#   ("retry", status, detail)  — upstream-retryable rejection (429 / 5xx / socket)
def run_resilient(
    perform: Callable[[], tuple],
    *,
    policy: RetryPolicy,
    breaker: CircuitBreaker,
    sleep: Callable[[float], None] = time.sleep,
    label: str = "",
    log: logging.Logger | None = None,
):
    """Run ``perform`` with backoff + the breaker. Returns the ``ok``/``miss`` value.

    Raises :class:`CircuitOpen` if the breaker is open, or
    :class:`UpstreamRejection` if all retries are exhausted. Internal exceptions
    raised inside ``perform`` propagate unchanged (our bug ≠ their outage).
    """
    log = log or logger
    if not breaker.allow():
        raise CircuitOpen(f"{label}: circuit open ({breaker.consecutive_failures} recent upstream failures)")

    for attempt in range(policy.max_retries + 1):
        outcome = perform()
        kind = outcome[0]
        if kind == "ok":
            breaker.record_success()
            return outcome[1]
        if kind == "miss":
            breaker.record_success()  # service is up; this was a clean miss, not a failure
            return outcome[1] if len(outcome) > 1 else None
        if kind != "retry":  # programming error in a perform() closure
            raise ValueError(f"run_resilient: unknown perform outcome {kind!r}")

        status, detail = outcome[1], outcome[2]
        if attempt < policy.max_retries:
            delay = policy.backoff(attempt)
            log.warning(
                "UPSTREAM rejection %s from %s (attempt %d/%d) — backing off %.1fs: %s",
                status, label, attempt + 1, policy.max_retries + 1, delay, detail,
            )
            sleep(delay)
            continue
        # retries exhausted → one breaker failure, classified exception out
        breaker.record_failure()
        log.error(
            "UPSTREAM rejection %s from %s — retries exhausted (%d attempts): %s",
            status, label, policy.max_retries + 1, detail,
        )
        raise UpstreamRejection(status, label, detail)

    raise RuntimeError(f"unreachable retry loop for {label}")  # pragma: no cover


RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
