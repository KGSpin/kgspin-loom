"""Bounded execution: absolute caps + memory circuit breaker.

The N/K ceilings and the memory
breaker threshold come from :class:`~kgspin_loom.engine.config.GoGConfig` (env /
config), NEVER hardcoded here. The breaker trips at a fraction of the **container
memory limit** (~75-80%) so the engine returns a graceful ``bounded`` marker
*before* the OS OOM-killer fires. Every trip emits **structured telemetry** (a
``circuit_breaker_triggered`` counter + a WARN log carrying the query,
source_graph_id, and memory state) — silent aborts are not acceptable.

The breaker is a *check-and-signal* primitive, not a hard kill: expansion calls
:meth:`CircuitBreaker.check` at each step and, on a non-None reason, stops
gracefully and stamps the manifest's ``bounded`` marker (returning what it has).
The memory source is an injectable :class:`MemoryProbe` port so tests drive the
breaker deterministically without allocating real memory.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

from kgspin_loom.engine.config import GoGConfig

logger = logging.getLogger("kgspin_loom.engine.limits")

# Telemetry metric names (named constants — never inline string literals).
M_CIRCUIT_BREAKER_TRIGGERED = "circuit_breaker_triggered"
M_EXPANSION_STEPS = "expansion_steps"
M_SOURCE_GRAPHS_STITCHED = "source_graphs_stitched"
M_BRIDGES_CONSIDERED = "bridges_considered"

# Bounded reasons (the ``bounded_reason`` vocabulary stamped on the manifest).
REASON_MAX_N = "max_n_ceiling"
REASON_MAX_K = "max_k_ceiling"
REASON_MAX_FRONTIER = "frontier_cap"
REASON_MAX_SOURCE_GRAPHS = "source_graph_cap"
REASON_MEMORY = "memory_circuit_breaker"
REASON_CANDIDATE_SCAN = "candidate_scan_cap"  # news/poison-hub compute guard


def default_memory_probe() -> int:
    """Best-effort current resident-set size in bytes (stdlib only).

    Uses ``resource.getrusage`` (``ru_maxrss`` — bytes on macOS, KiB on Linux;
    normalized here). Returns 0 when unavailable, which disables the fractional
    memory check (the structural caps still apply). A deployment with a real
    container probe (cgroups, psutil) injects its own callable.
    """
    try:
        import resource
        import sys

        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS/BSD report bytes.
        return int(maxrss) if sys.platform == "darwin" else int(maxrss) * 1024
    except Exception:  # pragma: no cover - platform-dependent
        return 0


MemoryProbe = Callable[[], int]


@dataclass
class Telemetry:
    """Structured counters + leveled logs for the expansion path.

    ``counters`` is the in-memory metric sink (a real deployment ships these to
    its metrics backend); the WARN/ERROR logs carry the structured ``extra`` dict
    so the query / source_graph_id / memory state are never lost to a silent abort.
    """

    counters: dict[str, int] = field(default_factory=dict)

    def incr(self, metric: str, by: int = 1) -> None:
        self.counters[metric] = self.counters.get(metric, 0) + by

    def breaker_triggered(self, reason: str, *, query: str = "",
                          source_graph_id: str = "", memory_bytes: int = 0,
                          threshold_bytes: int = 0, **extra) -> None:
        self.incr(M_CIRCUIT_BREAKER_TRIGGERED)
        logger.warning(
            "circuit_breaker_triggered reason=%s query=%r source_graph_id=%r "
            "memory_bytes=%d threshold_bytes=%d",
            reason, query, source_graph_id, memory_bytes, threshold_bytes,
            extra={"telemetry": {
                "metric": M_CIRCUIT_BREAKER_TRIGGERED, "reason": reason,
                "query": query, "source_graph_id": source_graph_id,
                "memory_bytes": memory_bytes, "threshold_bytes": threshold_bytes,
                **extra,
            }},
        )


class CircuitBreaker:
    """Server-side bounded-execution guard.

    Enforces the absolute structural caps and the memory breaker. ``check`` is
    called per expansion step; it returns a bounded *reason* (one of the
    ``REASON_*`` constants) when a cap is crossed, or ``None`` to continue. The
    caller stops gracefully on a reason — the breaker never raises mid-stream.
    """

    def __init__(
        self,
        config: GoGConfig | None = None,
        *,
        memory_probe: MemoryProbe | None = None,
        telemetry: Telemetry | None = None,
    ) -> None:
        self.config = config or GoGConfig.from_env()
        self.memory_probe = memory_probe or default_memory_probe
        self.telemetry = telemetry or Telemetry()

    def check(
        self,
        *,
        frontier_size: int,
        source_graph_count: int,
        query: str = "",
        source_graph_id: str = "",
    ) -> str | None:
        """Return a bounded reason if any cap is crossed, else None.

        Order: structural caps first (cheap), then the memory probe (the last
        line of defense). A trip emits telemetry before returning.
        """
        cfg = self.config
        if frontier_size > cfg.max_frontier:
            self.telemetry.breaker_triggered(
                REASON_MAX_FRONTIER, query=query, source_graph_id=source_graph_id,
                frontier_size=frontier_size, max_frontier=cfg.max_frontier,
            )
            return REASON_MAX_FRONTIER
        if source_graph_count > cfg.max_source_graphs:
            self.telemetry.breaker_triggered(
                REASON_MAX_SOURCE_GRAPHS, query=query, source_graph_id=source_graph_id,
                source_graph_count=source_graph_count,
                max_source_graphs=cfg.max_source_graphs,
            )
            return REASON_MAX_SOURCE_GRAPHS
        threshold = cfg.memory_breaker_bytes
        if threshold > 0:
            used = self.memory_probe()
            if used >= threshold:
                self.telemetry.breaker_triggered(
                    REASON_MEMORY, query=query, source_graph_id=source_graph_id,
                    memory_bytes=used, threshold_bytes=threshold,
                )
                return REASON_MEMORY
        return None
