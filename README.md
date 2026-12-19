# kgspin-loom

Loom joins per-document knowledge graphs into one federated graph by the
canonical entities they share. Each document's graph keeps its identity: every
edge in the joined graph still names the document it came from, and the joined
graph is emitted as plain data (nodes, edges and their ids) that you can store
or render however you like.

**No LLM in the join.** Loom's join path (stitching, assembly, snapping,
membership gating, scoring, serialization) is deterministic and makes no model
calls. The same inputs and the same join spec give the same joined graph.
`kgspin_loom.provenance` can compute a join spec's content hash, but no build
path stamps that hash into the result yet.

**No database, no extraction.** Loom never imports a database driver and never
opens a connection (a test enforces that it never imports `surrealdb`). Features
that need storage take a store object you inject. The graph-of-graphs engine
takes any graph store implementing the `GraphStore` protocol from
[kgspin-interface](https://github.com/kgspin/kgspin-interface); some other
modules need a SurrealDB client (see Known limitations). Loom does not extract
entities from text either; it consumes graphs an extractor such as kgspin-core
already produced.

## What is in the package

| Package | What it does |
|---|---|
| `kgspin_loom.build` | `World` assembly of per-document edge records, bounded serialization, caps, the investigation-worthiness scorer |
| `kgspin_loom.stitch` | the cross-corpus join (`naive_join`) with earned-evidence and frequency guards |
| `kgspin_loom.engine` | the join engine: a compiler from a join spec plus backend capabilities to an execution plan, and the graph-of-graphs assembly, expansion and view resolution over an injected `GraphStore` |
| `kgspin_loom.join_strategies` | the no-op parity strategy (the legacy stitch expressed as a join spec) |
| `kgspin_loom.snapping` | conservative exact-first resolution of extracted surfaces to master records, with an opt-in fuzzy tier and a dry-run mode |
| `kgspin_loom.gates`, `kgspin_loom.gate` | the spec-driven membership gate, and the write gate for `uncorroborated` to `corroborated` promotions |
| `kgspin_loom.serialization` | the schema-declared metadata serializer (`master_type`, `corroboration_status` on every node and edge) |
| `kgspin_loom.provenance` | the join-spec content hash and the evidence contract |
| `kgspin_loom.ingest` | `run_ingestion_batch`, the provenance-stamped, checkpointed ingest contract over an injected store client |
| `kgspin_loom.retrieval` | BM25 + vector + RRF ranking, sent as SurrealDB queries through an injected client |
| `kgspin_loom.eval` | the Wilson lower-bound measurement and the divergence logger |
| `kgspin_loom.sdk` | the one public import surface: `from kgspin_loom.sdk import ...` |

`docs/ENTRY-POINTS.md` lists every command and every SDK name with its
description; it is generated from the code.

## Install

Python 3.11 or later. Tested on macOS (Apple silicon). The release workflow runs the tests on Linux with Python 3.11
to 3.13. Windows is untested.
Most users should install `kgspin` with the `loom` extra, which brings in kgspin-core,
kgspin-blueprint and this package together:

```bash
pip install "kgspin[loom]"
```

Install kgspin-loom on its own only when you have a reason: you are adding resolution to an existing kgspin-core
install, or you join graphs that were extracted elsewhere.

```bash
pip install kgspin-loom
```

This also installs its runtime dependencies, `kgspin-interface` and `PyYAML`.
For hybrid retrieval, install the optional extra:

```bash
pip install "kgspin-loom[retrieval]"
```

The `retrieval` extra adds `sentence-transformers`, `rank-bm25` and `numpy`; on
a machine without a GPU, install PyTorch from its CPU index first to avoid the
CUDA wheels.

To work on loom itself, install a clone in editable mode with the test extra:

```bash
git clone https://github.com/kgspin/kgspin-loom
cd kgspin-loom
pip install -e ".[test]"        # add ",retrieval" for hybrid retrieval
```

## Quickstart

Two per-document graphs that both mention NVIDIA, joined into one world graph:

```python
from kgspin_loom.build.world_graph import World
from kgspin_loom.serialization import serialize_world

world = World()
world.add_edge_record("tech", "doc-a", "deterministic", "example", {
    "subject": "NVIDIA", "subject_type": "COMPANY",
    "predicate": "produces", "object": "H100", "object_type": "PRODUCT"})
world.add_edge_record("tech", "doc-b", "deterministic", "example", {
    "subject": "Acme Cloud", "subject_type": "COMPANY",
    "predicate": "partners_with", "object": "NVIDIA", "object_type": "COMPANY"})

payload = serialize_world(world)
print(len(payload["nodes"]), "nodes,", len(payload["edges"]), "edges")
for e in payload["edges"]:
    print(e["from"], e["predicate"], e["to"])
```

Output: 3 nodes and 2 edges. NVIDIA appears once and both documents' edges
attach to it:

```
3 nodes, 2 edges
COMPANY|acme cloud partners_with COMPANY|nvidia
COMPANY|nvidia produces PRODUCT|h100
```

Each edge record carries its extraction class and method (here
`"deterministic"`, `"example"`), so you can filter the joined graph by how each
edge was produced. For the graph-of-graphs engine over a store, see
`kgspin_loom.engine.service.build_world_graph`; the tests in
`tests/test_gog_*.py` drive it against an in-memory fake store
(`tests/gog_fakes.py`).

## Tests

From a source checkout installed as above:

```bash
pytest -q
```

The suite is offline: no database, no network, no model download. Tests marked
`live_db` need a live graph store and always skip here.

## Commands

Two console commands are installed. Both run the repository's own scripts by
path, so they need a source checkout installed editable (`pip install -e`):

- `kgspin-loom-graph build | trace | regen | check [--strict]`: regenerate and
  check the data-flow graph of loom's pipeline
  (`docs/architecture/loom-dataflow-graph/`). The same targets are in the
  `Makefile` (`make graph-check`).
- `kgspin-loom-entry-points build | check`: regenerate or check
  `docs/ENTRY-POINTS.md`.

## Known limitations

- The console commands, the default bundle-registry path
  (`kgspin_loom.gate.registry.DEFAULT_REGISTRY_PATH`) and the data-flow graph
  tooling resolve paths relative to a source checkout. Point
  `LOOM_BUNDLE_REGISTRY` at your own registry file, or pass a path to
  `BundleRegistry.from_file`; no registry file ships. The variable is read once,
  when `kgspin_loom.gate.registry` is first imported, and `~` is not expanded.
- `kgspin_loom.engine.adapters.SurrealDBAdapter` is deprecated and kept only for
  the parity test; storage-backed code should go through an injected
  `GraphStore`.
- Not every storage feature goes through `GraphStore` yet. These modules send
  SurrealDB queries (SurrealQL) through the client you pass and need a SurrealDB
  store with loom's tables: `LoomAPI`, `kgspin_loom.retrieval`,
  `kgspin_loom.engine.manifest_store` (the `manifest_store` argument of
  `build_world_graph`), `kgspin_loom.engine.cache`, `kgspin_loom.build.builder`,
  `kgspin_loom.stitch.repository`, `kgspin_loom.stitch.er.bridge`,
  `kgspin_loom.api`, `kgspin_loom.gate.repository`,
  `kgspin_loom.registries.anti_alias`, `kgspin_loom.storage.views`,
  `kgspin_loom.snapping.candidates` and `kgspin_loom.jobs.cleanup`.
- Some test file names carry historical stage labels (`test_a3_unit.py`,
  `test_b2_*.py`); they are kept as they are.
- The default embedder for vector search is `hash_embedder`: an offline
  token-hash embedder with no semantic similarity, even with the `retrieval`
  extra installed. To use `sentence-transformers/all-MiniLM-L6-v2`, pass
  `embed_fn=real_embedder` (from `kgspin_loom.retrieval.surreal_retrieval`). It
  downloads the model on first use; the revision is not pinned and the weights
  are not hash-checked (see `NOTICE` and `SECURITY.md`).

## Licence and contacts

Copyright 2026 Pireno, LLC. Licensed under the Apache License, Version 2.0; see
`LICENSE` and `NOTICE`.

- Questions and contributions: info@kgspin.pro (see `CONTRIBUTING.md` and
  `CODE_OF_CONDUCT.md`)
- Security reports: security@kgspin.pro (see `SECURITY.md`)

This project is built with AI-assisted development, using an
[agentic workflow template](https://github.com/apireno/agent-workflow-template).
