"""Schema-declared metadata serialization for the world graph."""

from kgspin_loom.serialization.serialize_world import (
    SCHEMA_METADATA_WHITELIST,
    edge_metadata,
    node_metadata,
    serialize_world,
)

__all__ = [
    "SCHEMA_METADATA_WHITELIST",
    "edge_metadata",
    "node_metadata",
    "serialize_world",
]
