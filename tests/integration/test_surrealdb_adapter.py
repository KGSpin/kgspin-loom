"""SurrealDB adapter tests — QL generation + capability profile.

Asserts the adapter generates the expected parameterized SurrealQL for given
join-spec ASTs (predicate WHERE clauses, hop traversals, FETCH projection) and
that the ``native_graph`` capability profile resolves correctly. QL generation
is pure (no live DB); a separate live-execution test runs the seed query against
the shared instance when reachable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kgspin_interface.join_spec import (
    AndPredicate,
    ComparisonOperator,
    ComparisonPredicate,
    EngineAdapter,
    Guards,
    Hop,
    HopDirection,
    JoinPrimitive,
    JoinSpec,
    MatchMode,
    MatchPredicate,
    NotPredicate,
    OrPredicate,
    PathDefinition,
    Resolution,
    SeedRetrieval,
    StructuralJoin,
)

from kgspin_loom.engine.adapters import SURREALDB_CAPABILITIES, SurrealDBAdapter
from kgspin_loom.engine.adapters.surrealdb_adapter import (
    _BindAllocator,
    compile_predicate,
)
from kgspin_loom.engine.compiler import ExecutionMode


def _spec(seed: SeedRetrieval, paths) -> JoinSpec:
    return JoinSpec(
        join_spec_version="1.0",
        name="t",
        seed_retrieval=seed,
        structural_join=StructuralJoin(paths=paths),
    )


# --------------------------- protocol + profile ----------------------


def test_adapter_satisfies_engine_adapter_protocol():
    assert isinstance(SurrealDBAdapter(), EngineAdapter)


def test_capability_profile_is_native_graph():
    cap = SURREALDB_CAPABILITIES
    assert cap.backend == "surrealdb"
    assert cap.resolve_primitive(JoinPrimitive.FIXED_LENGTH_TRAVERSAL) is Resolution.NATIVE
    assert cap.resolve_primitive(JoinPrimitive.DIRECTED_TRAVERSAL) is Resolution.NATIVE
    assert cap.resolve_primitive(JoinPrimitive.VARIABLE_LENGTH_PATH) is Resolution.NATIVE
    assert cap.resolve_primitive(JoinPrimitive.SEED_ATTRIBUTE_FILTER) is Resolution.NATIVE
    # honest Degrade cell: no first-class cycle guard
    assert cap.resolve_primitive(JoinPrimitive.CYCLE_GUARD) is Resolution.DEGRADE


# --------------------------- predicate → WHERE -----------------------


def _where(pred):
    binds = _BindAllocator()
    sql = compile_predicate(pred, binds)
    return sql, binds.binds


def test_comparison_predicate():
    sql, binds = _where(
        ComparisonPredicate(field="confidence", operator=ComparisonOperator.GTE, value=0.5)
    )
    assert sql == "confidence >= $p0"
    assert binds == {"p0": 0.5}


def test_in_predicate():
    sql, binds = _where(
        ComparisonPredicate(field="sic_class", operator=ComparisonOperator.IN, value=["a", "b"])
    )
    assert sql == "sic_class IN $p0"
    assert binds == {"p0": ["a", "b"]}


def test_match_modes():
    assert _where(MatchPredicate(field="f", mode=MatchMode.EXACT, pattern="x"))[0] == "f = $p0"
    assert _where(MatchPredicate(field="f", mode=MatchMode.PREFIX, pattern="x"))[0] == \
        "string::starts_with(f, $p0)"
    assert _where(MatchPredicate(field="f", mode=MatchMode.SUFFIX, pattern="x"))[0] == \
        "string::ends_with(f, $p0)"
    assert _where(MatchPredicate(field="f", mode=MatchMode.CONTAINS, pattern="x"))[0] == \
        "string::contains(f, $p0)"


def test_glob_decomposes_to_linear_ops():
    # anchored prefix + trailing wildcard → starts_with
    sql, binds = _where(MatchPredicate(field="name", mode=MatchMode.GLOB, pattern="pf*"))
    assert "string::starts_with(name, $p0)" in sql
    assert binds == {"p0": "pf"}
    # mid wildcard → contains segments, no regex/backtracking operator emitted
    sql2, _ = _where(MatchPredicate(field="name", mode=MatchMode.GLOB, pattern="a*b"))
    assert "string::starts_with(name, $p0)" in sql2
    assert "string::ends_with(name, $p1)" in sql2
    assert "~" not in sql2  # never an open-ended fuzzy/regex operator


def test_boolean_composition():
    sql, binds = _where(
        AndPredicate(operands=[
            ComparisonPredicate(field="a", operator=ComparisonOperator.EQ, value=1),
            OrPredicate(operands=[
                ComparisonPredicate(field="b", operator=ComparisonOperator.EQ, value=2),
                NotPredicate(operand=ComparisonPredicate(
                    field="c", operator=ComparisonOperator.EQ, value=3)),
            ]),
        ])
    )
    assert sql == "(a = $p0 AND (b = $p1 OR !(c = $p2)))"
    assert binds == {"p0": 1, "p1": 2, "p2": 3}


# --------------------------- full query shape ------------------------


def test_seed_only_query():
    spec = _spec(
        SeedRetrieval(entity_type="COMPANY",
                      predicate=ComparisonPredicate(field="sic_class",
                                                    operator=ComparisonOperator.EQ, value="pharma"),
                      limit=25),
        [PathDefinition(hops=[Hop(edge_type="offers")])],
    )
    q = SurrealDBAdapter().compile_query(spec)
    assert q.surql.startswith("SELECT *, ->offers->entity AS path_0 FROM entity WHERE ")
    assert "entity_type = $p0" in q.surql
    assert "sic_class = $p1" in q.surql
    assert "LIMIT 25" in q.surql
    assert q.surql.endswith("FETCH path_0;")
    assert q.binds["p0"] == "COMPANY" and q.binds["p1"] == "pharma"


def test_directed_traversal_arrows():
    spec = _spec(
        SeedRetrieval(entity_type="A"),
        [PathDefinition(name="p", hops=[
            Hop(edge_type="out", direction=HopDirection.OUTBOUND),
            Hop(edge_type="inb", direction=HopDirection.INBOUND),
            Hop(edge_type="bi", direction=HopDirection.EITHER),
        ])],
    )
    q = SurrealDBAdapter().compile_query(spec)
    assert "->out->entity<-inb<-entity<->bi<->entity AS p" in q.surql


def test_variable_length_traversal():
    spec = _spec(
        SeedRetrieval(entity_type="A"),
        [PathDefinition(name="p", hops=[
            Hop(edge_type="rel", direction=HopDirection.OUTBOUND, min_hops=1, max_hops=3),
        ])],
    )
    q = SurrealDBAdapter().compile_query(spec)
    assert "->rel->{1..3}entity AS p" in q.surql


def test_unbounded_variable_length():
    spec = _spec(
        SeedRetrieval(entity_type="A"),
        [PathDefinition(name="p", hops=[
            Hop(edge_type="rel", direction=HopDirection.OUTBOUND, min_hops=2, max_hops=None),
        ])],
    )
    q = SurrealDBAdapter().compile_query(spec)
    assert "->rel->{2..}entity AS p" in q.surql


def test_target_guard_becomes_where_filter():
    spec = _spec(
        SeedRetrieval(entity_type="A"),
        [PathDefinition(name="p",
                        hops=[Hop(edge_type="e")],
                        target_guard=ComparisonPredicate(
                            field="entity_type", operator=ComparisonOperator.EQ, value="CONDITION"))],
    )
    q = SurrealDBAdapter().compile_query(spec)
    assert "->e->entity[WHERE entity_type = $p1] AS p" in q.surql


def test_plan_returns_push_down_and_query():
    spec = _spec(
        SeedRetrieval(entity_type="A", limit=5),
        [PathDefinition(hops=[Hop(edge_type="e")])],
    )
    plan = SurrealDBAdapter().plan(spec)
    assert plan.mode is ExecutionMode.PUSH_DOWN
    assert plan.query.surql  # non-empty QL generated


def test_cycle_handling_spec_degrades_to_multi_pass():
    """A spec requiring a cycle guard degrades on SurrealDB (no native guard)."""
    spec = JoinSpec(
        join_spec_version="1.0",
        seed_retrieval=SeedRetrieval(entity_type="A"),
        structural_join=StructuralJoin(
            paths=[PathDefinition(hops=[Hop(edge_type="e")])],
            guards=Guards(cycle_handling="dedup_nodes"),
        ),
    )
    plan = SurrealDBAdapter().plan(spec)
    assert plan.mode is ExecutionMode.MULTI_PASS
    assert not plan.execution_plan.circuit_breaker.is_unbounded


def test_binds_are_parameterized_never_interpolated():
    """A hostile field value lands in binds, never spliced into the QL text."""
    spec = _spec(
        SeedRetrieval(entity_type="A",
                      predicate=ComparisonPredicate(
                          field="name", operator=ComparisonOperator.EQ,
                          value="'; DROP TABLE entity; --")),
        [PathDefinition(hops=[Hop(edge_type="e")])],
    )
    q = SurrealDBAdapter().compile_query(spec)
    assert "DROP TABLE" not in q.surql
    assert "DROP TABLE entity" in q.binds["p1"]


# --------------------------- live execution --------------------------


def test_ai_lens_fixture_compiles_to_push_down():
    """The shipped AI-lens fixture is a valid contract spec and pushes down."""
    from kgspin_interface.join_spec import validate_join_spec_yaml

    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "join_specs" / "ai_rd_lens.yaml"
    spec = validate_join_spec_yaml(fixture)
    plan = SurrealDBAdapter().plan(spec)
    assert plan.mode is ExecutionMode.PUSH_DOWN
    assert "->builds->entity->trained_on->entity" in plan.query.surql
    assert "FETCH develops_trained_on" in plan.query.surql


@pytest.mark.live_db
def test_seed_query_executes_live(loom_db):
    """The generated seed query runs against the shared SurrealDB instance."""
    # seed one COMPANY entity (LoomClient.query forwards (sql, binds) to the SDK)
    loom_db.query(
        "CREATE entity SET entity_id='COMPANY|acme', entity_type='COMPANY', "
        "canonical_surface='Acme', canonical_key='COMPANY|acme', domain='financial', "
        "master_type='company_master', corroboration_status='authoritative';"
    )
    spec = _spec(SeedRetrieval(entity_type="COMPANY", limit=10),
                 [PathDefinition(hops=[Hop(edge_type="offers")])])
    rows = SurrealDBAdapter().execute(spec, loom_db)
    surfaces = [r.get("canonical_surface") for r in rows]
    assert "Acme" in surfaces
