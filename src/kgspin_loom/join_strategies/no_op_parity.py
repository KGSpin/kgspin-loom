"""No-op parity baseline (domain vocabulary injected by the caller).

This is the anchor of the join refactor. Before the join is refactored to be
metadata-driven, we must prove the new compiler/adapter architecture can
reproduce the **exact** legacy hard-coded stitch with zero drift. The strategy
here does that:

1. :func:`legacy_no_op_join_spec` expresses a legacy two-hop stitch — seed
   ``--left-pred-->`` bridge ``--right-pred-->`` target — as a portable
   :class:`~kgspin_interface.join_spec.JoinSpec`. This proves the legacy
   behavior is representable in the contract.
2. :func:`run_no_op_parity` compiles that spec against the SurrealDB adapter
   (proving it resolves to a native push-down plan) and then executes the join
   **driven by parameters read out of the spec** — not hard-coded — over the
   World's domain graphs, using loom's verbatim stitcher
   (:func:`kgspin_loom.stitch.stitch_two_hop`). Because the spec encodes exactly
   the caller's legacy values, the produced ``StitchedPath`` list is
   byte-identical to :attr:`World.stitched_paths` (which the legacy
   ``assemble_world`` computed).

The "no-op" is precisely that the predicates/types that were previously magic
constants inside the stitcher now arrive *through the contract*; the algorithm
underneath is untouched, so parity is exact by construction and verified by a
diff test.

Domain note: this module previously
shipped the legacy lens constants (``LEGACY_BRIDGE_TYPE`` and friends). It no
longer does — loom ships ZERO domain vocabulary. The caller supplies the seed/
bridge/target types and hop predicates (the same values it injects into
``assemble_world`` via ``StitchSpec``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kgspin_interface.join_spec import (
    ComparisonOperator,
    ComparisonPredicate,
    Guards,
    Hop,
    HopDirection,
    JoinSpec,
    PathDefinition,
    SeedRetrieval,
    StructuralJoin,
)

from kgspin_loom.build.world_graph import World
from kgspin_loom.removed_names import no_such_field
from kgspin_loom.engine.adapters import SurrealDBAdapter
from kgspin_loom.engine.compiler import ExecutionPlan
from kgspin_loom.stitch import StitchSpec, StitchedPath, stitch_two_hop

__all__ = [
    "NoOpJoinParams",
    "ParityResult",
    "join_params_from_spec",
    "legacy_no_op_join_spec",
    "run_no_op_parity",
]


def legacy_no_op_join_spec(stitch: StitchSpec) -> JoinSpec:
    """A legacy two-hop stitch, expressed as a portable Join-Spec.

    ``seed --left_pred--> (bridge) --right_pred--> target``:

    * ``seed_retrieval`` starts at the injected seed entity type.
    * ``structural_join`` has one path: an outbound left-predicate hop then an
      outbound right-predicate hop, with a target guard requiring the final
      node to be the injected target type.

    The intermediate bridge type is carried by the caller's ``stitch`` spec and
    recovered by :func:`join_params_from_spec`; the contract types edges, not
    intermediate nodes, so the bridge type travels as strategy configuration.
    """
    return JoinSpec(
        join_spec_version="1.0",
        name="loom-legacy-no-op-parity",
        seed_retrieval=SeedRetrieval(
            entity_type=stitch.seed_type,
            guards=Guards(),
        ),
        structural_join=StructuralJoin(
            paths=[
                PathDefinition(
                    name="two_hop_seed_bridge_target",
                    hops=[
                        Hop(edge_type=stitch.left_predicate, direction=HopDirection.OUTBOUND),
                        Hop(edge_type=stitch.right_predicate, direction=HopDirection.OUTBOUND),
                    ],
                    target_guard=ComparisonPredicate(
                        field="entity_type",
                        operator=ComparisonOperator.EQ,
                        value=stitch.target_type,
                    ),
                )
            ],
            guards=Guards(),
        ),
    )


@dataclass(frozen=True)
class NoOpJoinParams:
    """Legacy stitch parameters recovered from a no-op join spec.

    Spec-driven: the two predicates come straight from the path's hop edge
    types; the target type from the path's target guard; the bridge type from
    the caller's stitch config (the contract types edges, not intermediate
    nodes).

    The pre-rename, domain-flavored attribute names for the two predicates were
    removed; reading one raises an :class:`AttributeError`
    naming the canonical fields.
    """

    left_predicate: str
    right_predicate: str
    bridge_type: str
    target_type: str

    def __getattr__(self, name: str):  # pragma: no cover - error path only
        raise no_such_field(self, name)


def join_params_from_spec(spec: JoinSpec, *, bridge_type: str, target_type: str = "") -> NoOpJoinParams:
    """Recover the legacy two-hop stitch parameters from a join spec.

    Reads the left/right hop predicates from the (two) hop edge types of the
    first path, and the target type from its target guard (falling back to the
    caller's ``target_type``). ``bridge_type`` is REQUIRED caller config —
    loom ships no domain default. This is what makes
    the parity run *spec-driven*: the values the legacy stitcher hard-coded are
    now read out of the contract / injected config.
    """
    path = spec.structural_join.paths[0]
    if len(path.hops) != 2:
        raise ValueError(
            f"no-op parity expects a 2-hop path; got {len(path.hops)} hop(s)"
        )
    left_pred = path.hops[0].edge_type
    right_pred = path.hops[1].edge_type

    guard = path.target_guard
    if isinstance(guard, ComparisonPredicate) and guard.field == "entity_type":
        target_type = str(guard.value)

    return NoOpJoinParams(
        left_predicate=left_pred,
        right_predicate=right_pred,
        bridge_type=bridge_type,
        target_type=target_type,
    )


@dataclass
class ParityResult:
    """The result + trace of a no-op parity run."""

    plan: ExecutionPlan
    params: NoOpJoinParams
    stitched_paths: list[StitchedPath]
    trace: dict[str, Any] = field(default_factory=dict)


def run_no_op_parity(
    world: World,
    *,
    left_lens: str,
    right_lens: str,
    stitch: StitchSpec | None = None,
    spec: JoinSpec | None = None,
    adapter: SurrealDBAdapter | None = None,
) -> ParityResult:
    """Execute the legacy two-hop stitch through the new spec-driven path.

    Compiles ``spec`` (default: :func:`legacy_no_op_join_spec` over the
    caller's ``stitch`` vocabulary) against the SurrealDB adapter, recovers the
    stitch parameters from the spec, and runs loom's verbatim
    :func:`stitch_two_hop` over the World's ``left_lens`` and ``right_lens``
    domain graphs (reusing the World's existing join guard so the
    earned-evidence / frequency policy is identical to the legacy run).

    ``left_lens`` / ``right_lens`` AND the stitch vocabulary are **required,
    injected** by the caller — no domain-string default (loom names no
    domain). ``stitch`` defaults to the World's own injected
    ``stitch_spec`` (the values ``assemble_world`` stitched with), so a parity
    run over an assembled world needs no re-declaration.

    Returns a :class:`ParityResult` whose ``stitched_paths`` must equal
    ``world.stitched_paths`` (the legacy output) — proven by the parity test.
    """
    stitch = stitch or world.stitch_spec
    if stitch is None:
        raise ValueError(
            "run_no_op_parity: no stitch vocabulary — pass stitch=StitchSpec(...) "
            "or run over a World assembled with one (loom ships no domain default)"
        )
    spec = spec or legacy_no_op_join_spec(stitch)
    adapter = adapter or SurrealDBAdapter()

    surreal_plan = adapter.plan(spec)
    plan = surreal_plan.execution_plan
    params = join_params_from_spec(
        spec, bridge_type=stitch.bridge_type, target_type=stitch.target_type
    )

    left = world.domain_graphs.get(left_lens)
    right = world.domain_graphs.get(right_lens)
    if left is None or right is None:
        raise ValueError(
            f"world lacks required domain graphs {left_lens!r}/{right_lens!r}; "
            f"present: {sorted(world.domain_graphs)}"
        )

    stitched = stitch_two_hop(
        left,
        right,
        bridge_type=params.bridge_type,
        left_predicate=params.left_predicate,
        right_predicate=params.right_predicate,
        guard=world.join_guard,
        predicate_mapping=dict(stitch.predicate_mapping),
    )

    trace = {
        "spec_name": spec.name,
        "compiled": plan.describe(),
        "generated_surql": surreal_plan.query.surql,
        "params": {
            "left_predicate": params.left_predicate,
            "right_predicate": params.right_predicate,
            "bridge_type": params.bridge_type,
            "target_type": params.target_type,
        },
        "stitched_path_count": len(stitched),
    }
    return ParityResult(plan=plan, params=params, stitched_paths=stitched, trace=trace)
