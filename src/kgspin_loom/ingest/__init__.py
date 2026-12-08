"""Ingestion layer — the domain-agnostic batch runner (the public ingest contract).

:mod:`kgspin_loom.ingest.batch_runner` is the DOMAIN-AGNOSTIC orchestration
(provenance-stamped, ``unverified``-enforcing, checkpointed, never-fatal). It
writes through an INJECTED store client — loom owns no database, connection, or
SurrealDB import. The application resolves the concrete
``GraphStore`` and hands :func:`run_ingestion_batch` a connected client; External
landers build the runner's neutral ``IngestSource`` objects from already-extracted
document rows and submit them here. loom owns no domain data-source wiring (the
AI-corpus glue left the repo in the boundary-correction strip).
"""

from kgspin_loom.ingest.batch_runner import (
    BatchIngestResult,
    IngestSource,
    Provenance,
    run_ingestion_batch,
    stamp_provenance,
)

__all__ = [
    "BatchIngestResult",
    "IngestSource",
    "Provenance",
    "run_ingestion_batch",
    "stamp_provenance",
]
