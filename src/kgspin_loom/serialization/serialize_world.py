"""Schema-declared metadata serialization.

Downstream consumers (a client UI, the discovery scorer, the trust dial)
need a *stable, schema-backed* contract for the two query-critical entity
metadata columns — ``master_type`` and ``corroboration_status`` — on every node
**and** every edge of the serialized world payload. Historically these traveled
as ad-hoc side-channel overlays computed at the call site; this module retires
that by emitting them as first-class fields sourced from the World's own
node/edge state (which is, in turn, populated from the store's indexed
columns).

The whitelist is **explicit and closed** (:data:`SCHEMA_METADATA_WHITELIST`):
exactly the two indexed columns are exposed, nothing else. Adding a field
to the contract is a deliberate edit here, not an accident of whatever happened
to be in a node dict — which is what makes this a *contract* rather than a leak.

**Transitional wire ALIAS.** The corroboration
column was renamed ``verification_status`` → ``corroboration_status`` with new
ladder wire values. To keep existing readers of the old key byte-unchanged,
every node/edge ALSO carries the deprecated
``verification_status`` key with its OLD wire value
(``uncorroborated→"unverified"``, ``corroborated→"corroborated"``,
``authoritative→"verified"``). Migrating those readers to the new key and dropping
this alias is planned, not yet done.

The structural payload (nodes/edges/stitched_paths/stats, the BFS-bounded
neighborhood) is produced by the bounded serializer in
:mod:`kgspin_loom.build.world_graph`; this module wraps it and augments each
node and edge with the metadata whitelist. The node/edge *set* is therefore
byte-identical to the legacy payload — the only delta is the two added fields —
so the no-op parity baseline still holds on the structural graph.
"""

from __future__ import annotations

from typing import Any

from kgspin_loom.build.world_graph import World
from kgspin_loom.build.world_graph import serialize_world as _serialize_structural
from kgspin_loom.corroboration import LEGACY_CORROBORATION_KEY, to_legacy_wire

# The schema-declared metadata whitelist (the indexed columns; the
# corroboration column renamed). Closed set: exactly these fields
# are the CANONICAL contract exposed on nodes and edges, by name. Adding one is a
# deliberate edit here. Order is the stable emission order.
SCHEMA_METADATA_WHITELIST: tuple[str, ...] = ("master_type", "corroboration_status")

__all__ = [
    "SCHEMA_METADATA_WHITELIST",
    "edge_metadata",
    "node_metadata",
    "serialize_world",
]


def _project_metadata(src: dict) -> dict[str, Any]:
    """The canonical whitelist + the transitional ``verification_status`` alias.

    Missing keys default to ``None`` (the schema columns are ``option<string>``), so
    the contract shape is identical whether or not the source row carried a value.
    The deprecated ``verification_status`` key mirrors ``corroboration_status`` with
    its OLD wire value so existing readers stay byte-unchanged until
    they migrate. Nothing outside the whitelist + that alias can leak.
    """
    out = {key: src.get(key) for key in SCHEMA_METADATA_WHITELIST}
    out[LEGACY_CORROBORATION_KEY] = to_legacy_wire(src.get("corroboration_status"))
    return out


def node_metadata(node: dict) -> dict[str, Any]:
    """Project the schema-declared whitelist (+ transitional alias) off a World node."""
    return _project_metadata(node)


def edge_metadata(edge: dict) -> dict[str, Any]:
    """Project the schema-declared whitelist (+ transitional alias) off a World edge."""
    return _project_metadata(edge)


def serialize_world(
    world: World,
    *,
    lenses: set[str] | None = None,
    trust: str = "all",
    hops: int | None = None,
    focus=None,
    max_hops: int | None = None,
    node_cap: int | None = None,
) -> dict:
    """Serialize a bounded neighborhood, with the metadata whitelist on every
    node and edge.

    Delegates the structural (BFS-bounded, capped) serialization to the
    verbatim-ported :func:`kgspin_loom.build.world_graph.serialize_world`, then
    augments each emitted node and edge with ``master_type`` /
    ``corroboration_status`` (plus the deprecated ``verification_status`` wire alias)
    read from the World's own state. The returned payload is the legacy payload plus
    those fields per node/edge — no other change.

    The focus-narrowing parameters (``focus`` / ``max_hops`` / ``node_cap``)
    pass straight through to the structural serializer, so the
    domain-agnostic surface exposes bounded subgraph assembly with a first-class
    ``status`` / ``audit_log`` (honest empty on an invalid seed, never a crash).

    Domain-agnostic: when ``lenses`` is omitted, every lens the World actually
    holds is served (the allowed-lens vocabulary is the World's own domains), so
    this serializer carries no fixed industry lens names.
    """
    world_lenses = set(world.domain_graphs) | {e.get("domain", "") for e in world.edges.values()}
    world_lenses.discard("")
    effective_lenses = lenses if lenses is not None else (world_lenses or None)

    payload = _serialize_structural(
        world,
        lenses=effective_lenses,
        trust=trust,
        hops=hops,
        valid_lenses=world_lenses or None,
        focus=focus,
        max_hops=max_hops,
        node_cap=node_cap,
    )

    for node in payload["nodes"]:
        src = world.nodes.get(node["id"], {})
        node.update(node_metadata(src))

    for edge in payload["edges"]:
        src = world.edges.get(edge["id"], {})
        edge.update(edge_metadata(src))

    # Surface the contract itself in stats so a consumer can discover exactly
    # which metadata fields are schema-guaranteed (no guessing at the shape).
    payload["stats"]["schema_metadata_whitelist"] = list(SCHEMA_METADATA_WHITELIST)
    return payload
