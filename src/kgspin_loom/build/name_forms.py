"""Fold nodes whose names differ only by a trailing entity form, with no master list.

:func:`kgspin_loom.build.world_graph.node_id` keys a node on its whole surface, and the caller's
:class:`~kgspin_loom.snapping.normalize.NormalizationPolicy` is read only when a surface is matched to a master. So
without a master ``"Zephyr Dynamics"`` and ``"Zephyr Dynamics Inc"`` stay two nodes. This pass applies the same policy
between the nodes themselves: nodes of one type whose surfaces are equal once the policy's suffixes are peeled become
one node, through :func:`~kgspin_loom.build.entity_resolution.canonicalize_world`, so edges, documents and lineage are
rebuilt the one way loom does it. An empty policy, or a type not named in ``surface_types``, changes nothing.
"""

from __future__ import annotations

from collections.abc import Iterable

from kgspin_loom.build.entity_resolution import CanonicalizationReport, canonicalize_world
from kgspin_loom.build.world_graph import World
from kgspin_loom.snapping.candidates import InMemoryCandidateProvider
from kgspin_loom.snapping.engine import SnappingEngine
from kgspin_loom.snapping.models.resolution import MasterCandidate
from kgspin_loom.snapping.normalize import NormalizationPolicy, normalize_for_match, scoped_policy
from kgspin_loom.snapping.type_policy import TypeClass, TypeCompatibilityPolicy


def fold_name_forms(world: World, policy: NormalizationPolicy, *, surface_types: Iterable[str]) -> CanonicalizationReport:
    """Fold the nodes of ``surface_types`` by their peeled name, in place. The id is ``TYPE|<peeled name>``."""
    types = {t.strip().upper() for t in surface_types} if policy else set()
    forms: dict[str, MasterCandidate] = {}
    with scoped_policy(policy):
        for node in world.nodes.values():
            name = normalize_for_match(node["label"])
            if node["node_type"] not in types or not name:
                continue
            fid = f"{node['node_type']}|{name}"
            if fid not in forms or len(node["label"]) > len(forms[fid].canonical_surface):
                forms[fid] = MasterCandidate(canonical_id=fid, master_type=node["node_type"], canonical_surface=node["label"],
                                             exact_keys=[(name, "name")], search_terms=[name])
        same_type = TypeCompatibilityPolicy(classes=tuple(
            TypeClass(name=t, members=frozenset({t}), master_types=frozenset({t})) for t in sorted(types)))
        engine = SnappingEngine(InMemoryCandidateProvider(forms.values(), policy=same_type))
        report = canonicalize_world(world, engine, surface_types=types)
    for fid in forms:                       # a peeled name is a key, not a master identity
        if fid in world.nodes:
            world.nodes[fid]["canonical_id"] = world.nodes[fid]["master_type"] = None
    return report
