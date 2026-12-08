"""Circuit breakers, caps, config, telemetry."""

from __future__ import annotations

import pytest
from gog_fakes import build_index
from test_gog_assembly import LAKE

from kgspin_loom.engine.config import GoGConfig
from kgspin_loom.engine.expansion import ExpansionEngine
from kgspin_loom.engine.lenses import BridgeRule
from kgspin_loom.engine.limits import (
    M_CIRCUIT_BREAKER_TRIGGERED,
    REASON_MAX_FRONTIER,
    REASON_MAX_SOURCE_GRAPHS,
    REASON_MEMORY,
    CircuitBreaker,
    Telemetry,
)


def test_config_clamps_to_absolute_ceilings():
    cfg = GoGConfig(default_n=1, default_k=25, max_n=3, max_k=50)
    assert cfg.clamp_n(99) == 3
    assert cfg.clamp_k(99) == 50
    assert cfg.clamp_n(None) == 1   # default
    assert cfg.clamp_k(None) == 25
    assert cfg.clamp_n(-5) == 0


def test_config_from_env_overrides(monkeypatch):
    monkeypatch.setenv("GOG_MAX_K", "7")
    monkeypatch.setenv("GOG_MEMORY_BREAKER_FRACTION", "0.5")
    monkeypatch.setenv("GOG_MEMORY_LIMIT_BYTES", "1000")
    cfg = GoGConfig.from_env()
    assert cfg.max_k == 7
    assert cfg.memory_breaker_bytes == 500  # 1000 * 0.5


def test_memory_breaker_fraction_is_in_the_75_80_band_by_default():
    cfg = GoGConfig()
    assert 0.75 <= cfg.memory_breaker_fraction <= 0.80


def test_breaker_trips_on_frontier_cap_with_telemetry():
    tel = Telemetry()
    cb = CircuitBreaker(GoGConfig(max_frontier=10), telemetry=tel)
    assert cb.check(frontier_size=11, source_graph_count=0) == REASON_MAX_FRONTIER
    assert tel.counters[M_CIRCUIT_BREAKER_TRIGGERED] == 1
    # under the cap → no trip
    assert cb.check(frontier_size=5, source_graph_count=0) is None


def test_breaker_trips_on_source_graph_cap():
    cb = CircuitBreaker(GoGConfig(max_source_graphs=3))
    assert cb.check(frontier_size=0, source_graph_count=4) == REASON_MAX_SOURCE_GRAPHS


def test_memory_breaker_trips_before_oom():
    # threshold = 1000 * 0.78 = 780; a probe over that trips the memory breaker.
    cfg = GoGConfig(memory_limit_bytes=1000, memory_breaker_fraction=0.78)
    cb = CircuitBreaker(cfg, memory_probe=lambda: 800)
    assert cb.check(frontier_size=0, source_graph_count=0) == REASON_MEMORY
    # under threshold → continue
    cb2 = CircuitBreaker(cfg, memory_probe=lambda: 700)
    assert cb2.check(frontier_size=0, source_graph_count=0) is None


def test_zero_memory_limit_disables_fraction_check():
    cb = CircuitBreaker(GoGConfig(memory_limit_bytes=0), memory_probe=lambda: 10**12)
    assert cb.check(frontier_size=0, source_graph_count=0) is None


def test_expansion_sets_bounded_marker_when_breaker_trips():
    idx = build_index(LAKE)
    rule = BridgeRule.from_entity_types(["CHIP"])
    # source-graph cap of 1 → stitching the first neighbour trips the breaker.
    cfg = GoGConfig(default_n=1, default_k=50, max_n=3, max_source_graphs=1)
    eng = ExpansionEngine(idx, config=cfg, bridge_rule=rule)
    m = eng.start("edgar:NVDA", "financial", n=1, k=50)
    eng.expand(m)
    assert m.bounded is True
    assert m.bounded_reason == REASON_MAX_SOURCE_GRAPHS
    assert m.status == "bounded"


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        GoGConfig(memory_breaker_fraction=1.5).validate()
    with pytest.raises(ValueError):
        GoGConfig(max_n=0).validate()
    with pytest.raises(ValueError):
        GoGConfig(max_candidates_per_level=0).validate()


def test_detect_container_memory_limit_returns_int():
    from kgspin_loom.engine.config import detect_container_memory_limit

    val = detect_container_memory_limit()
    assert isinstance(val, int) and val >= 0  # 0 on macOS dev (no cgroup)


def test_from_env_warns_when_breaker_would_be_inert(monkeypatch, caplog):
    # finding 2: no explicit limit + no cgroup → breaker inert → loud WARN.
    monkeypatch.delenv("GOG_MEMORY_LIMIT_BYTES", raising=False)
    monkeypatch.setattr("kgspin_loom.engine.config.detect_container_memory_limit",
                        lambda: 0)
    with caplog.at_level("WARNING"):
        cfg = GoGConfig.from_env()
    assert cfg.memory_breaker_bytes == 0
    assert any("INERT" in r.message for r in caplog.records)


def test_from_env_arms_breaker_from_cgroup_when_unset(monkeypatch):
    monkeypatch.delenv("GOG_MEMORY_LIMIT_BYTES", raising=False)
    monkeypatch.setattr("kgspin_loom.engine.config.detect_container_memory_limit",
                        lambda: 1_000_000)
    cfg = GoGConfig.from_env()
    assert cfg.memory_limit_bytes == 1_000_000
    assert cfg.memory_breaker_bytes == int(1_000_000 * cfg.memory_breaker_fraction)


def test_candidate_scan_cap_bounds_hub_scoring(monkeypatch):
    # finding 6: a hub shared by many source-graphs must not force unbounded
    # scoring — the per-level candidate cap trips the breaker gracefully.
    from gog_fakes import build_index

    from kgspin_loom.engine.expansion import ExpansionEngine
    from kgspin_loom.engine.limits import M_CIRCUIT_BREAKER_TRIGGERED, REASON_CANDIDATE_SCAN

    # one seed + 12 graphs all sharing CHIP|hub (a 13-wide hub).
    lake = {"seed": {"lens": "financial", "entities": [{"type": "CHIP", "surface": "Hub"}],
                     "rels": []}}
    for i in range(12):
        lake[f"g{i}"] = {"lens": "research",
                         "entities": [{"type": "CHIP", "surface": "Hub"}], "rels": []}
    idx = build_index(lake)
    rule = BridgeRule.from_entity_types(["CHIP"])
    cfg = GoGConfig(default_n=1, default_k=50, max_n=3, max_candidates_per_level=3)
    eng = ExpansionEngine(idx, config=cfg, bridge_rule=rule, scorer_gate_passed=True)
    m = eng.start("seed", "research", n=1, k=50)
    res = eng.expand_level(m)
    # scored at most the cap, then tripped the breaker gracefully (bounded marker)
    assert res.considered <= 3
    assert res.bounded is True
    assert res.bounded_reason == REASON_CANDIDATE_SCAN
    assert m.bounded is True
    assert eng.breaker.telemetry.counters.get(M_CIRCUIT_BREAKER_TRIGGERED, 0) >= 1
