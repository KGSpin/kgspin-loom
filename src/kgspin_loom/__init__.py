"""kgspin-loom — the DB-agnostic world-graph stitcher + join engine + builder.

Loom owns the "how we grow and stitch KGs into world graphs" logic: the
cross-corpus join + guards (``stitch``), the metadata-driven join engine
(``engine``), the agentic builder + investigation scorer (``build``), the unified
retrieval logic (``retrieval``), and the dependency-free data contracts
(``schemas``). It does the join/stitch on data structures and emits the joined
graph as data + IDs.

It owns NO database, connection, or by-id read — it never imports ``surrealdb``.
When a capability needs storage, the application resolves a ``GraphStore`` (a graph
store implementing the kgspin-interface contract) and injects it. It owns NO data
and NO extraction (that is kgspin-core's job): it depends on the extractor's OUTPUT
shapes, never on its internals.
"""

__version__ = "0.1.0"
