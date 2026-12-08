"""Graph-of-Graphs engine configuration.

**No magic numbers.** Every N/K ceiling and the memory circuit-breaker threshold
lives HERE, env-overridable — never hardcoded inside the engine core
(``assembly`` / ``expansion`` / ``limits`` read this object, they don't embed
literals). This is the single documented place a bound comes from, mirroring the
discipline of :mod:`kgspin_loom.build.caps`.

Two tiers of bound:

* **UX levers** — the client asks for a depth ``N`` and breadth ``K`` per build.
* **Absolute server ceilings** — :attr:`GoGConfig.max_n` / :attr:`GoGConfig.max_k`
  clamp whatever the client asked for. A client maxing N×K can never exceed them
  (tamper / OOM guard). The memory circuit breaker
  (:attr:`GoGConfig.memory_breaker_fraction`) is the last line: it trips at a
  fraction of the **container memory limit** (default 0.78 → ~75-80%) so the engine returns a graceful ``bounded`` marker *before* the OS
  OOM-killer fires.

Env overrides (all optional; the dataclass defaults are the documented defaults)::

    GOG_DEFAULT_N, GOG_DEFAULT_K, GOG_MAX_N, GOG_MAX_K,
    GOG_MAX_FRONTIER, GOG_MAX_SOURCE_GRAPHS,
    GOG_MEMORY_LIMIT_BYTES, GOG_MEMORY_BREAKER_FRACTION
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger("kgspin_loom.engine.config")

# cgroup memory-limit paths (v2 then v1). A "max"/huge sentinel means unbounded.
_CGROUP_V2 = "/sys/fs/cgroup/memory.max"
_CGROUP_V1 = "/sys/fs/cgroup/memory/memory.limit_in_bytes"
# cgroup v1 reports an astronomically large number for "no limit"; treat anything
# at/above this as unbounded (≈ 2^60, well above any real container allocation).
_CGROUP_UNLIMITED = 1 << 60


def detect_container_memory_limit() -> int:
    """Best-effort container memory limit in bytes from cgroups (0 if unknown).

    Reads cgroup v2 ``memory.max`` then v1 ``memory.limit_in_bytes``. Returns 0
    when there is no cgroup limit (e.g. macOS dev, or an unconstrained host) so
    the caller can decide to WARN that the fractional memory breaker is inert. The
    structural caps (frontier / source-graph / candidate) always apply regardless.
    """
    for path in (_CGROUP_V2, _CGROUP_V1):
        try:
            with open(path) as fh:
                raw = fh.read().strip()
        except OSError:
            continue
        if raw == "max":
            return 0
        try:
            value = int(raw)
        except ValueError:
            continue
        if 0 < value < _CGROUP_UNLIMITED:
            return value
    return 0


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not an integer") from exc
    if value < 0:
        raise ValueError(f"{name}={value} must be non-negative")
    return value


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a float") from exc
    return value


@dataclass(frozen=True)
class GoGConfig:
    """Bounds for the graph-of-graphs engine. Immutable once resolved.

    ``default_*`` are the UX defaults (N=1, K=25-50). ``max_*`` are the absolute, un-bypassable server ceilings.
    The memory breaker is expressed as a *fraction of the container limit* so the
    same fraction is correct regardless of the deployment's memory size.
    """

    # UX defaults (client may request lower; higher is clamped to max_*).
    default_n: int = 1
    default_k: int = 25

    # Absolute server ceilings (un-bypassable).
    max_n: int = 3
    max_k: int = 50

    # Hard structural caps the memory breaker watches: the unexpanded-frontier size and the total stitched
    # source-graph count. Crossing either trips the breaker before heap blowup.
    max_frontier: int = 5_000
    max_source_graphs: int = 2_000

    # Per-level scoring budget (the news-explosion compute guard).
    # A poison/news hub (df = 10k) must not force 10k scorings per level at K=1; the
    # engine scores rare-keys-first and stops at this cap, tripping the breaker
    # gracefully (REASON_CANDIDATE_SCAN) rather than burning unbounded CPU.
    max_candidates_per_level: int = 2_000

    # Memory circuit breaker. ``memory_limit_bytes`` is the container limit (0 =
    # unknown / unset → the fraction check is skipped and only the structural
    # caps apply). ``memory_breaker_fraction`` is the trip point as a fraction of
    # that limit (default 0.78 → trips at ~78%, inside the 75-80% band so the
    # graceful bounded marker beats the OS OOM-killer).
    memory_limit_bytes: int = 0
    memory_breaker_fraction: float = 0.78

    @classmethod
    def from_env(cls) -> "GoGConfig":
        """Resolve config from the environment, falling back to the defaults.

        The memory limit is taken from ``GOG_MEMORY_LIMIT_BYTES`` if set, else
        auto-probed from cgroups (:func:`detect_container_memory_limit`). If it is
        still 0 the fractional memory breaker would be **inert**, so we emit a loud
        WARN — the operator must set ``GOG_MEMORY_LIMIT_BYTES`` to arm it (the breaker must trip before the OS OOM-killer).
        """
        explicit = _env_int("GOG_MEMORY_LIMIT_BYTES", 0)
        memory_limit = explicit or detect_container_memory_limit()
        cfg = cls(
            default_n=_env_int("GOG_DEFAULT_N", cls.default_n),
            default_k=_env_int("GOG_DEFAULT_K", cls.default_k),
            max_n=_env_int("GOG_MAX_N", cls.max_n),
            max_k=_env_int("GOG_MAX_K", cls.max_k),
            max_frontier=_env_int("GOG_MAX_FRONTIER", cls.max_frontier),
            max_source_graphs=_env_int("GOG_MAX_SOURCE_GRAPHS", cls.max_source_graphs),
            max_candidates_per_level=_env_int(
                "GOG_MAX_CANDIDATES_PER_LEVEL", cls.max_candidates_per_level
            ),
            memory_limit_bytes=memory_limit,
            memory_breaker_fraction=_env_float(
                "GOG_MEMORY_BREAKER_FRACTION", cls.memory_breaker_fraction
            ),
        )
        cfg.validate()
        if cfg.memory_breaker_bytes <= 0:
            logger.warning(
                "GoG memory circuit breaker is INERT: no container memory limit "
                "(GOG_MEMORY_LIMIT_BYTES unset and no cgroup limit detected). Only "
                "structural caps (frontier/source-graph/candidate) apply. Set "
                "GOG_MEMORY_LIMIT_BYTES to arm the OOM guard before the OS OOM-killer."
            )
        return cfg

    def validate(self) -> None:
        if self.max_n < 1 or self.max_k < 1:
            raise ValueError("max_n and max_k must be >= 1")
        if not (0.0 < self.memory_breaker_fraction <= 1.0):
            raise ValueError("memory_breaker_fraction must be in (0, 1]")
        if self.max_frontier < 1 or self.max_source_graphs < 1:
            raise ValueError("max_frontier and max_source_graphs must be >= 1")
        if self.max_candidates_per_level < 1:
            raise ValueError("max_candidates_per_level must be >= 1")

    # -- clamping (the absolute-ceiling contract) --------------------------
    def clamp_n(self, requested_n: int | None) -> int:
        """Clamp a client-requested N into ``[0, max_n]`` (default when None)."""
        n = self.default_n if requested_n is None else int(requested_n)
        return max(0, min(self.max_n, n))

    def clamp_k(self, requested_k: int | None) -> int:
        """Clamp a client-requested K into ``[1, max_k]`` (default when None)."""
        k = self.default_k if requested_k is None else int(requested_k)
        return max(1, min(self.max_k, k))

    @property
    def memory_breaker_bytes(self) -> int:
        """The absolute byte threshold the breaker trips at (0 = disabled)."""
        if self.memory_limit_bytes <= 0:
            return 0
        return int(self.memory_limit_bytes * self.memory_breaker_fraction)


@dataclass(frozen=True)
class BridgeGapConfig:
    """Numeric, domain-blind thresholds for the BRIDGE-GAP primitives (the
    config layer).

    Mirrors :class:`GoGConfig`'s discipline: no magic numbers live inside
    ``kgspin_loom.engine.components`` — every threshold is read from here, and every
    default is env-overridable. loom ships only these numeric defaults; it carries no
    domain content (no entity-type lists, no lens names).

    * ``hub_cap`` — a bridge key held by MORE source-graphs than this is a hub
      (obvious/noisy, mirroring the down-weighting in
      :mod:`kgspin_loom.engine.scoring.obviousness`) and is excluded from
      boundary-candidacy entirely.
    * ``df_band_min`` / ``df_band_max`` — the "mid-df" sweet spot: a key inside this
      document-frequency band is neither a singleton (df below the band — nothing to
      bridge yet) nor edging toward hub-noise, so it gets a ranking bonus.
    * ``top_k`` — caps the ranked candidate output per component-pair / degeneration
      list (the same "bounded, not silently truncated" discipline as ``GOG_MAX_K``).
    """

    hub_cap: int = 25
    df_band_min: int = 2
    df_band_max: int = 8
    top_k: int = 10

    @classmethod
    def from_env(cls) -> "BridgeGapConfig":
        cfg = cls(
            hub_cap=_env_int("BRIDGE_GAP_HUB_CAP", cls.hub_cap),
            df_band_min=_env_int("BRIDGE_GAP_DF_BAND_MIN", cls.df_band_min),
            df_band_max=_env_int("BRIDGE_GAP_DF_BAND_MAX", cls.df_band_max),
            top_k=_env_int("BRIDGE_GAP_TOP_K", cls.top_k),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.hub_cap < 1:
            raise ValueError("hub_cap must be >= 1")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.df_band_min < 1 or self.df_band_max < self.df_band_min:
            raise ValueError("df_band_min must be >= 1 and <= df_band_max")
