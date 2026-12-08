"""Loom data models — the typed records the engine persists and resolves.

Currently the world-graph manifest family: a world-graph is a
persisted *reference manifest* (``source_graph_ids`` + frontier + provenance),
NOT a flattened entity/relationship dump. See :mod:`kgspin_loom.models.manifest`.
"""

from kgspin_loom.models.manifest import (
    Frontier,
    Provenance,
    WorldGraphManifest,
    new_wg_id,
)

__all__ = ["Frontier", "Provenance", "WorldGraphManifest", "new_wg_id"]
