"""The retrieval benchmark carries NO domain gazetteer.

``retrieval/benchmark.py`` used to ship a
hard-coded biomedical query/gold set (real drug, disease and company instances)
consumed by ``resolve_gold`` at run time. The query set is now caller-supplied
with an EMPTY default that announces itself at WARNING level.

These tests are the regression guard for both halves:
  * the module source contains no gazetteer and no domain instance strings;
  * the empty default runs cleanly and logs the exact operator-visible line;
  * an explicitly injected spec produces the same shape as before.
"""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path

import pytest

from kgspin_loom.build.world_graph import World
from kgspin_loom.retrieval.benchmark import (
    EMPTY_DEFAULT_WARNING,
    BenchmarkQuery,
    BenchmarkSpec,
    algorithmic_lift,
    engine_parity,
    resolve_gold,
    resolve_spec,
)

BENCHMARK_SRC = (
    Path(__file__).resolve().parents[1]
    / "src" / "kgspin_loom" / "retrieval" / "benchmark.py"
)


# --------------------------------------------------------------------------
# fakes — the two retrieval engines the proofs compare (no DB, no network)
# --------------------------------------------------------------------------

class _FakeLegacy:
    def __init__(self, ranking): self._ranking = ranking
    def query(self, q, k): return [(nid, 1.0) for nid in self._ranking.get(q, [])[:k]]


class _FakeSurreal:
    def __init__(self, ranking): self._ranking = ranking
    def bm25_search(self, q, k): return self._ranking.get(q, [])[:k]
    def hybrid_search(self, q, k): return self._ranking.get(q, [])[:k]
    def vector_search(self, q, k): return self._ranking.get(q, [])[:k]


def _world(labels: dict[str, str]) -> World:
    w = World()
    for nid, label in labels.items():
        w.nodes[nid] = {"id": nid, "label": label, "node_type": "THING", "domains": set()}
    return w


# --------------------------------------------------------------------------
# the gazetteer is gone
# --------------------------------------------------------------------------

def test_module_defines_no_query_gazetteer():
    """No module-level query/gold list survives in benchmark.py."""
    tree = ast.parse(BENCHMARK_SRC.read_text(), filename=str(BENCHMARK_SRC))
    assigned = {
        t.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    assert "BENCHMARK_QUERIES" not in assigned, (
        "the hard-coded benchmark gazetteer is back in benchmark.py — it is "
        "caller-supplied config (domain_spec), never a loom default"
    )


def test_module_source_has_no_domain_instances():
    """The evacuated real-world instances are absent from executable code."""
    evacuated = [
        "covid", "paxlovid", "pfizer", "diabetes", "comirnaty", "hypertension",
        "coronavirus", "carcinoma", "sarcoma", "arrhythmia", "cardiovascular",
        "oncology", "vaccine", "tumor",
    ]
    source = BENCHMARK_SRC.read_text().lower()
    hits = [term for term in evacuated if term in source]
    assert not hits, f"domain instances still present in benchmark.py: {hits}"


# --------------------------------------------------------------------------
# the empty default is loud
# --------------------------------------------------------------------------

def test_empty_default_logs_the_exact_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="kgspin_loom.retrieval.benchmark"):
        spec = resolve_spec(None)
    assert len(spec) == 0
    assert EMPTY_DEFAULT_WARNING in caplog.text
    record = next(r for r in caplog.records if r.levelno == logging.WARNING)
    assert record.getMessage() == "No domain_spec provided; running with empty default"


def test_engine_parity_runs_on_the_empty_default(caplog):
    """The empty default is a clean, honest empty — not a crash, not a fake number."""
    world = _world({"n1": "anything"})
    with caplog.at_level(logging.WARNING, logger="kgspin_loom.retrieval.benchmark"):
        result = engine_parity(world, _FakeLegacy({}), _FakeSurreal({}))
    assert EMPTY_DEFAULT_WARNING in caplog.text
    assert result["query_count"] == 0
    assert result["per_query"] == []
    assert result["summary"]["legacy_recall@10"] is None


def test_algorithmic_lift_runs_on_the_empty_default(caplog):
    world = _world({"n1": "anything"})
    with caplog.at_level(logging.WARNING, logger="kgspin_loom.retrieval.benchmark"):
        result = algorithmic_lift(world, _FakeSurreal({}))
    assert EMPTY_DEFAULT_WARNING in caplog.text
    assert result["query_count"] == 0
    assert result["per_query"] == []


def test_injected_spec_does_not_warn(caplog):
    world = _world({"n1": "alpha widget"})
    spec = BenchmarkSpec(queries=(BenchmarkQuery(query="alpha", gold=("alpha",), kind="lexical"),))
    with caplog.at_level(logging.WARNING, logger="kgspin_loom.retrieval.benchmark"):
        engine_parity(world, _FakeLegacy({"alpha": ["n1"]}), _FakeSurreal({"alpha": ["n1"]}),
                      domain_spec=spec)
    assert EMPTY_DEFAULT_WARNING not in caplog.text


# --------------------------------------------------------------------------
# an injected spec behaves exactly as the old hard-coded set did
# --------------------------------------------------------------------------

def test_injected_spec_scores_recall_and_overlap():
    world = _world({"n1": "alpha widget", "n2": "beta widget", "n3": "gamma"})
    spec = BenchmarkSpec.from_records([
        {"query": "alpha", "gold": ["alpha"], "kind": "lexical"},
        {"query": "beta gamma", "gold": ["beta", "gamma"], "kind": "semantic"},
    ])
    ranking = {"alpha": ["n1", "n2"], "beta gamma": ["n2", "n3"]}
    result = engine_parity(world, _FakeLegacy(ranking), _FakeSurreal(ranking), domain_spec=spec)

    assert result["query_count"] == 2
    assert [r["query"] for r in result["per_query"]] == ["alpha", "beta gamma"]
    assert [r["kind"] for r in result["per_query"]] == ["lexical", "semantic"]
    # identical engines → perfect parity and perfect overlap
    assert result["summary"]["recall_delta@10"] == 0.0
    assert result["summary"]["overlap@10"] == 1.0
    assert result["summary"]["legacy_recall@10"] == 1.0


def test_spec_accepts_raw_records_and_json(tmp_path):
    records = [{"query": "alpha", "gold": ["alpha"], "kind": "lexical"}]
    from_records = BenchmarkSpec.from_records(records)

    as_list = tmp_path / "list.json"
    as_list.write_text(json.dumps(records))
    as_obj = tmp_path / "obj.json"
    as_obj.write_text(json.dumps({"queries": records}))

    assert BenchmarkSpec.from_json(as_list) == from_records
    assert BenchmarkSpec.from_json(as_obj) == from_records
    # a bare sequence of mappings is accepted inline too
    assert resolve_spec(records) == from_records


def test_resolve_gold_matches_on_normalized_substring():
    world = _world({"n1": "Alpha Widget, Inc.", "n2": "Beta"})
    assert resolve_gold(world, ["alpha"]) == {"n1"}
    assert resolve_gold(world, []) == set()


def test_demo_config_spec_loads():
    """The evacuated query set now lives in caller config and still parses."""
    path = Path(__file__).resolve().parents[1] / "config" / "benchmark_spec.demo.json"
    spec = BenchmarkSpec.from_json(path)
    assert len(spec) > 0
    assert all(isinstance(q, BenchmarkQuery) for q in spec.queries)


@pytest.mark.parametrize("bad", [{}, {"gold": ["x"]}])
def test_query_record_requires_a_query_string(bad):
    with pytest.raises(KeyError):
        BenchmarkQuery.from_mapping(bad)
