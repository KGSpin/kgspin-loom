"""SurrealDB engine adapter.

Deprecated; kept for the parity test. loom's engine no longer emits SurQL or compiles against a backend-specific adapter
— it assembles its graph-of-graphs over the DB-agnostic GraphStore port
(``AssemblyIndex.from_store``); the SurQL/backend layer belongs to a graph store implementing the interface.
Retained only because the legacy parity proof (``join_strategies.no_op_parity``)
and the domain-purity audit still reference it. Do NOT build new code against it.

Implements the :class:`~kgspin_interface.join_spec.EngineAdapter` Protocol for
SurrealDB — a property-graph store with first-class directed graph traversal.
SurrealDB is profiled as ``native_graph``: it serves the cross-corpus join
primitives natively (record links / graph edges, inline ``WHERE`` filters,
record-level co-location of nodes and edges).

What the adapter does:

* :meth:`SurrealDBAdapter.capabilities` returns the static
  :data:`SURREALDB_CAPABILITIES` descriptor (the ``native_graph`` profile).
* :meth:`SurrealDBAdapter.supports` resolves a single primitive against it.
* :meth:`SurrealDBAdapter.plan` compiles the spec (via the capability-driven
  compiler) **and** generates the concrete SurrealQL for a push-down plan:
    - ``seed_retrieval`` → a ``SELECT … FROM <table> WHERE <predicate> LIMIT n``.
    - ``structural_join`` path hops → directed graph traversals
      (``->edge->`` / ``<-edge<-`` / ``<->edge<->``; variable-length as
      ``->edge->{min..max}``).
    - predicate guards → parameterized ``WHERE`` clauses (operands bound as
      ``$p0``, ``$p1``, … — **never** string-interpolated, so a lens cannot
      inject QL).
    - projected fields → ``FETCH`` of the traversed targets.

Domain-agnostic contract (binding): this module hard-codes **no** industry
vocabulary. Every table/edge/field name flows from the spec's free-string
labels. Entity-type labels are mapped to physical tables through an injectable
``table_for`` resolver (default: the shared ``entity`` table filtered by
``entity_type``), never an ``if entity_type == "company"`` branch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from kgspin_interface.join_spec import (
    AndPredicate,
    BackendCapabilities,
    Capability,
    ComparisonOperator,
    ComparisonPredicate,
    Hop,
    HopDirection,
    JoinPrimitive,
    JoinSpec,
    MatchMode,
    MatchPredicate,
    NotPredicate,
    OrPredicate,
    PathDefinition,
    Predicate,
    Resolution,
)

from kgspin_loom.engine.compiler import (
    CircuitBreaker,
    ExecutionPlan,
    compile_join_spec,
)

__all__ = [
    "SURREALDB_CAPABILITIES",
    "CompiledQuery",
    "SurrealDBAdapter",
    "SurrealPlan",
]


# ---------------------------------------------------------------------------
# Capability descriptor — the ``native_graph`` profile for SurrealDB.
#
# Mapped honestly per primitive:
#   * graph traversal, directed + bidirectional edges, attribute filtering,
#     boolean composition, glob-style matching, result limits — NATIVE.
#   * variable-length paths — NATIVE (SurrealDB supports ``->edge->{m..n}``).
#   * cycle detection — DEGRADE: SurrealDB has no first-class cycle guard, so a
#     spec that asks for one is served by the engine emulating dedup on top of
#     traversal (the bounded multi-pass path). This is a deliberate, documented
#     Degrade cell so the rubric is truthful rather than uniformly green.
# ---------------------------------------------------------------------------
SURREALDB_CAPABILITIES = BackendCapabilities(
    backend="surrealdb",
    description="SurrealDB — property-graph store with first-class directed "
    "graph traversal, inline WHERE filtering, and record-level co-location of "
    "nodes and edges (native_graph capability profile).",
    default_resolution=Resolution.REJECT,
    resolutions={
        Capability.NATIVE_GRAPH_TRAVERSAL: Resolution.NATIVE,
        Capability.VARIABLE_LENGTH_PATHS: Resolution.NATIVE,
        Capability.DIRECTED_EDGES: Resolution.NATIVE,
        Capability.BIDIRECTIONAL_TRAVERSAL: Resolution.NATIVE,
        Capability.ATTRIBUTE_FILTER: Resolution.NATIVE,
        Capability.BOOLEAN_COMPOSITION: Resolution.NATIVE,
        Capability.GLOB_MATCH: Resolution.NATIVE,
        # No first-class cycle guard — engine emulates → degraded multi-pass.
        Capability.CYCLE_DETECTION: Resolution.DEGRADE,
        Capability.RESULT_LIMIT: Resolution.NATIVE,
    },
)


# ---------------------------------------------------------------------------
# Compiled query value object
# ---------------------------------------------------------------------------


@dataclass
class CompiledQuery:
    """A parameterized SurrealQL statement: query text + bound parameters.

    Parameters are always bound (``$p0`` …), never interpolated, so a lens's
    free-string field values and patterns cannot inject QL.
    """

    surql: str
    binds: dict[str, Any] = field(default_factory=dict)


@dataclass
class SurrealPlan:
    """The adapter's opaque plan object (the Protocol returns ``object``).

    Bundles the abstract :class:`ExecutionPlan` (mode + per-primitive decisions
    + breaker) with the concrete :class:`CompiledQuery` generated for push-down.
    For a multi-pass plan ``query`` is still generated for the native portion;
    the degraded portion is executed by the engine under the breaker.
    """

    execution_plan: ExecutionPlan
    query: CompiledQuery

    @property
    def mode(self):  # convenience passthrough
        return self.execution_plan.mode


# ---------------------------------------------------------------------------
# Predicate → WHERE compilation (parameterized, injection-safe)
# ---------------------------------------------------------------------------

_COMPARISON_SQL: dict[ComparisonOperator, str] = {
    ComparisonOperator.EQ: "=",
    ComparisonOperator.NEQ: "!=",
    ComparisonOperator.LT: "<",
    ComparisonOperator.LTE: "<=",
    ComparisonOperator.GT: ">",
    ComparisonOperator.GTE: ">=",
    ComparisonOperator.IN: "IN",
    ComparisonOperator.NOT_IN: "NOT IN",
}


class _BindAllocator:
    """Allocates stable ``$p0``, ``$p1`` … bind names and collects their values."""

    def __init__(self) -> None:
        self._n = 0
        self.binds: dict[str, Any] = {}

    def add(self, value: Any) -> str:
        name = f"p{self._n}"
        self._n += 1
        self.binds[name] = value
        return f"${name}"


def _quote_ident(field_name: str) -> str:
    """Render a field reference. SurrealDB idents are bare when simple; a field
    with exotic characters is backtick-quoted. Field names come from the lens
    (free strings) so we defensively quote anything not a plain identifier — the
    value is the schema field *name*, never user data, so quoting (not binding)
    is the correct, QL-valid treatment."""
    if field_name and all(c.isalnum() or c == "_" for c in field_name) and not field_name[0].isdigit():
        return field_name
    escaped = field_name.replace("`", "")
    return f"`{escaped}`"


def _glob_to_predicate(field_ref: str, pattern: str, binds: _BindAllocator) -> str:
    """Translate a restricted glob into linear, ReDoS-safe SurrealDB string ops.

    The contract's :class:`MatchMode.GLOB` allows only ``*`` (any run) and ``?``
    (any single char) — there is no open-ended regex. We decompose into the
    literal segments between wildcards and require each, in order, via
    ``string::contains`` (plus ``string::starts_with`` / ``string::ends_with``
    when the pattern is anchored). Every operator is linear; no backtracking.
    """
    has_lead = pattern.startswith("*") or pattern.startswith("?")
    has_trail = pattern.endswith("*") or pattern.endswith("?")
    # Split on wildcards into literal segments, dropping empties.
    segs: list[str] = []
    cur = []
    for ch in pattern:
        if ch in "*?":
            if cur:
                segs.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        segs.append("".join(cur))

    if not segs:
        # pattern was all wildcards → matches anything non-null
        return f"{field_ref} != NONE"

    clauses: list[str] = []
    for i, seg in enumerate(segs):
        b = binds.add(seg)
        first = i == 0
        last = i == len(segs) - 1
        if first and not has_lead:
            clauses.append(f"string::starts_with({field_ref}, {b})")
        elif last and not has_trail:
            clauses.append(f"string::ends_with({field_ref}, {b})")
        else:
            clauses.append(f"string::contains({field_ref}, {b})")
    return "(" + " AND ".join(clauses) + ")"


def compile_predicate(pred: Predicate | None, binds: _BindAllocator) -> str | None:
    """Compile a predicate AST into a parameterized SurrealQL boolean expression.

    Iterative-friendly recursion bounded by the contract's
    ``MAX_PREDICATE_DEPTH`` (the spec is already depth-validated before it
    reaches here). Returns ``None`` for a ``None`` predicate (no filter)."""
    if pred is None:
        return None

    if isinstance(pred, ComparisonPredicate):
        field_ref = _quote_ident(pred.field)
        op = _COMPARISON_SQL[pred.operator]
        b = binds.add(pred.value)
        return f"{field_ref} {op} {b}"

    if isinstance(pred, MatchPredicate):
        field_ref = _quote_ident(pred.field)
        if pred.mode is MatchMode.EXACT:
            return f"{field_ref} = {binds.add(pred.pattern)}"
        if pred.mode is MatchMode.PREFIX:
            return f"string::starts_with({field_ref}, {binds.add(pred.pattern)})"
        if pred.mode is MatchMode.SUFFIX:
            return f"string::ends_with({field_ref}, {binds.add(pred.pattern)})"
        if pred.mode is MatchMode.CONTAINS:
            return f"string::contains({field_ref}, {binds.add(pred.pattern)})"
        if pred.mode is MatchMode.GLOB:
            return _glob_to_predicate(field_ref, pred.pattern, binds)
        raise ValueError(f"unhandled match mode {pred.mode!r}")  # pragma: no cover

    if isinstance(pred, AndPredicate):
        parts = [compile_predicate(o, binds) for o in pred.operands]
        return "(" + " AND ".join(p for p in parts if p) + ")"

    if isinstance(pred, OrPredicate):
        parts = [compile_predicate(o, binds) for o in pred.operands]
        return "(" + " OR ".join(p for p in parts if p) + ")"

    if isinstance(pred, NotPredicate):
        inner = compile_predicate(pred.operand, binds)
        return f"!({inner})"

    raise ValueError(f"unhandled predicate node {type(pred).__name__}")  # pragma: no cover


# ---------------------------------------------------------------------------
# Hop → traversal compilation
# ---------------------------------------------------------------------------

def _hop_traversal(hop: Hop, node_table: str) -> str:
    """Render one hop as a SurrealDB graph-traversal fragment.

    A hop traverses an edge to a node, so it renders as
    ``{arrow}{edge}{arrow}{node}`` — e.g. ``->offers->entity``. Chaining hops
    therefore yields valid traversal: ``->offers->entity->treats->entity``.

    Direction:
      * outbound  → ``->edge->node``
      * inbound   → ``<-edge<-node``
      * either    → ``<->edge<->node`` (bidirectional)
    Variable length inserts ``{min..max}`` (``{min..}`` when unbounded) before
    the node selector — SurrealDB's bounded-recursion traversal form.
    """
    edge = _quote_ident(hop.edge_type)
    node = _quote_ident(node_table)
    if hop.direction is HopDirection.OUTBOUND:
        arrow_l, arrow_r = "->", "->"
    elif hop.direction is HopDirection.INBOUND:
        arrow_l, arrow_r = "<-", "<-"
    else:  # EITHER
        arrow_l, arrow_r = "<->", "<->"

    if hop.is_variable_length:
        lo = hop.min_hops
        hi = "" if hop.max_hops is None else hop.max_hops
        return f"{arrow_l}{edge}{arrow_r}{{{lo}..{hi}}}{node}"
    return f"{arrow_l}{edge}{arrow_r}{node}"


def compile_path(path: PathDefinition, binds: _BindAllocator, node_table: str) -> str:
    """Render a path's hop sequence (and target guard) as a traversal expression.

    Produces e.g. ``->offers->entity->treats->entity[WHERE <guard>]``. The
    guard is appended as a parameterized filter on the final traversal target.
    """
    frags = [_hop_traversal(h, node_table) for h in path.hops]
    expr = "".join(frags)
    guard_sql = compile_predicate(path.target_guard, binds)
    if guard_sql:
        expr += f"[WHERE {guard_sql}]"
    return expr


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------


class SurrealDBAdapter:
    """EngineAdapter for SurrealDB (``native_graph`` profile).

    ``table_for`` maps a lens entity-type label to a physical table reference.
    The default routes every type to the shared ``entity`` table and filters by
    the ``entity_type`` column — so the adapter holds no per-domain table names.
    A deployment with one table per type can inject its own resolver.
    """

    def __init__(
        self,
        *,
        table_for: Callable[[str | None], str] | None = None,
        node_table: str = "entity",
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._table_for = table_for or _default_table_for
        self._node_table = node_table
        self._circuit_breaker = circuit_breaker

    # ---- EngineAdapter Protocol -------------------------------------

    def capabilities(self) -> BackendCapabilities:
        return SURREALDB_CAPABILITIES

    def supports(self, primitive: JoinPrimitive) -> Resolution:
        return SURREALDB_CAPABILITIES.resolve_primitive(primitive)

    def plan(self, spec: JoinSpec) -> SurrealPlan:
        """Compile ``spec`` to an :class:`ExecutionPlan` + concrete SurrealQL.

        Raises :class:`~kgspin_loom.engine.compiler.UnsupportedJoinSpecError`
        (from the compiler) if SurrealDB rejects a required primitive.
        """
        execution_plan = compile_join_spec(
            spec, SURREALDB_CAPABILITIES, circuit_breaker=self._circuit_breaker
        )
        query = self.compile_query(spec)
        return SurrealPlan(execution_plan=execution_plan, query=query)

    # ---- query generation -------------------------------------------

    def compile_query(self, spec: JoinSpec) -> CompiledQuery:
        """Generate the parameterized SurrealQL for ``spec``.

        Shape::

            SELECT *, <traversals> AS <path_name>
            FROM <seed table>
            WHERE <seed predicate>
            LIMIT <seed limit>
            FETCH <path targets>

        Seed entity-type and predicate drive ``FROM``/``WHERE``; each path's
        hop sequence becomes a traversal projection; projected path targets are
        ``FETCH``ed so the join is resolved server-side (push-down).
        """
        binds = _BindAllocator()
        seed = spec.seed_retrieval

        from_table = self._table_for(seed.entity_type)

        where_parts: list[str] = []
        # entity_type filter only when routed through the shared table.
        type_filter = _entity_type_filter(seed.entity_type, from_table, binds)
        if type_filter:
            where_parts.append(type_filter)
        seed_pred = compile_predicate(seed.predicate, binds)
        if seed_pred:
            where_parts.append(seed_pred)

        # Path projections + FETCH targets.
        projections: list[str] = []
        fetch_names: list[str] = []
        for i, path in enumerate(spec.structural_join.paths):
            name = path.name or f"path_{i}"
            ident = _quote_ident(name)
            projections.append(f"{compile_path(path, binds, self._node_table)} AS {ident}")
            fetch_names.append(ident)

        select_cols = "*"
        if projections:
            select_cols = "*, " + ", ".join(projections)

        surql = f"SELECT {select_cols} FROM {from_table}"
        if where_parts:
            surql += " WHERE " + " AND ".join(where_parts)

        # result limit: seed limit, else the structural guard's max_results.
        limit = seed.limit
        if limit is None:
            limit = spec.structural_join.guards.max_results
        if limit is None:
            limit = seed.guards.max_results
        if limit is not None:
            surql += f" LIMIT {int(limit)}"

        if fetch_names:
            surql += " FETCH " + ", ".join(fetch_names)

        surql += ";"
        return CompiledQuery(surql=surql, binds=binds.binds)

    # ---- live execution (push-down) ---------------------------------

    def execute(self, spec: JoinSpec, client) -> list[dict]:
        """Run the compiled push-down query against a live SurrealDB ``client``.

        ``client`` is any object exposing ``query(surql, binds)`` (the loom
        the injected store client does, as does the
        :class:`~kgspin_loom.stitch.repository.CountingClient` wrapper). Returns
        the raw result rows. Multi-pass execution (degraded specs) is out of
        scope for the push-down executor and is governed separately by the
        plan's circuit breaker.
        """
        compiled = self.compile_query(spec)
        return client.query(compiled.surql, compiled.binds)


def _default_table_for(entity_type: str | None) -> str:
    """Default physical-table resolver: everything lives in ``entity``.

    Domain-agnostic by construction — no per-type table names. Type selectivity
    is applied as an ``entity_type`` filter (see :func:`_entity_type_filter`).
    """
    return "entity"


def _entity_type_filter(
    entity_type: str | None, from_table: str, binds: _BindAllocator
) -> str | None:
    """Filter on ``entity_type`` only when routed through the shared table.

    If a custom ``table_for`` mapped the type to its own table, the type is
    already selected by ``FROM`` and no column filter is needed.
    """
    if entity_type is None:
        return None
    if from_table != "entity":
        return None
    return f"entity_type = {binds.add(entity_type)}"
