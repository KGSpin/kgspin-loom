# loom Pipeline Data-Flow Graph (canonical, governed artifact)

**Status:** LIVING — must be amended whenever loom's stitch/assemble/resolve/snap
pipeline changes.
**Owner:** pipeline-code authors (amend in the same PR).
**Origin:** adapted from kgspin-core's `docs/architecture/pipeline-dataflow-graph/`.
This directory is the maintained copy.

## What this is

A **data-flow graph of loom's whole pipeline** — how a change to the
**stitch → assemble → `resolve_view` → snap/corroborate → world-graph** code
propagates to the rendered output. This is the layer where loom's connect/render
RCAs land (orphan-suppression, membership-by-relationship-endpoint, the
`resolve_view` union / edge-evidence aggregation), so the graph is the machine-
checked ground truth those RCAs are debugged against.

**Start at [`graph/GRAPH-SUMMARY.md`](graph/GRAPH-SUMMARY.md)** — the human entry
point (node/edge counts, per-entry reachability, the dynamic-confirmation roll-up).

## How it's built — two layers

1. **Static, code-derived (`ast_build.py`).** Walks loom's pipeline source with the
   Python `ast` module and *derives* the graph from the code. **Not hand-curated** —
   re-running it regenerates the graph byte-for-byte, so it cannot silently drift.
   Stdlib-only (`ast`/`json`/`pathlib`), deterministic, CI-safe. Scope:
   `src/kgspin_loom/{engine,stitch,snapping,join_strategies,build}/**` +
   `corroboration.py` + `storage/views.py` +
   `provenance/{stitch_provenance,contract}.py`. Emits everything under `graph/*.json`.
2. **Dynamic, real-run (`ast_trace.py` + `reconcile.py`).** Read-only `sys.settrace`
   over the REAL loom seams, run against ≥2 in-memory source-graphs that share ≥1
   canonical entity. **Zero network, zero model backend, no model calls**,
   strict mode (no lenient flag).
   `reconcile.py` diffs the trace against the static skeleton (a pure static graph
   over-approximates the per-seam subgraph; the trace gives the precise
   runtime-confirmed sets) and the node-level
   DYN_CONFIRMED/CONTRADICTED/UNOBSERVED confirmation.

```bash
# static (deterministic, CI-safe):
python docs/architecture/loom-dataflow-graph/ast_build.py
# dynamic (in-memory, ~1s for the 10-run seam matrix; strict, no lenient flag):
python docs/architecture/loom-dataflow-graph/ast_trace.py
python docs/architecture/loom-dataflow-graph/reconcile.py
# or, all of it:
make graph-regen
```

## The seams the dynamic trace exercises (the RCA coverage)

| loom seam | RCA seam it makes graph-backed |
|---|---|
| `resolve_view_union` | membership (`by_canonical_key`) + `resolve_view` union + intrinsic dedup + edge-evidence aggregation + corroboration propagation (master-snap / RIS / CCA) |
| `from_graph_view` | the `source_doc_id` partition + the **orphan-suppression** render-guard (an edge with `source_doc_id is None` renders only when both endpoints are nodes) |
| `stitch_two_hop` | the cross-domain two-hop join + JoinGuard (earned-evidence + cross-issuer frequency) + near-misses |
| `assemble_world` | world-graph build + bounded BFS serialize + focus-narrowing / honest-empty (orphan suppression at render time) |
| `snap_corroborate` | the snapping pipeline (candidate-gen → EXACT → attribute-flow) feeding the master-snap corroboration signal + `same_as` identity edges through `resolve_view` (the snap/stitch path) |

## The artifacts (`graph/`)

| file | content |
|---|---|
| `nodes.json` | every module / class / function / method; `id` (`module.Class.func`), `file:line`, signature, `reads_state[]`/`writes_state[]` (ACCUM document-state) |
| `call_edges.json` | call edges; `resolution=static` vs `resolution=dynamic` (the dispatch seams — provider/engine/store/registry, flagged not dropped) + `candidates[]` |
| `inheritance.json` / `imports.json` | class→base and module→import edges |
| `config_field_sites.json` | every `config.X` / `policy.X` / `caps["X"]` toggle read site (the loom analog of core's bundle-field sites) |
| `gate_nodes.json` | non-compositional nodes: GATE / THRESHOLD / EARLY_RETURN / AGGREGATION / LLM / SELF_REF + which entries each is on |
| `pipeline_pathways.json` | static reachable subgraph per pipeline entry + cross-entry diff |
| `reachability.json` | config-field → reachable-output per entry, dead-end ontology (REACHABLE / PIPELINE_GATED / STRUCTURAL_DEAD) |
| `trace_capture_all.json` | the raw dynamic seam capture (5 seams × 2 scenarios; fired nodes/edges, seam metrics, probe hits) |
| `pipeline_pathways_dynamic.json` | the dynamically-confirmed per-seam subgraphs + static↔dynamic deltas + the node-level DYN_CONFIRMED/CONTRADICTED/UNOBSERVED confirmation |
| `dynamic_trace_reconciliation.md` | the reconciliation report + the RCA-coverage verdicts |
| `GRAPH-SUMMARY.md` | the human entry point — counts, per-entry reachability, dynamic roll-up |

## When you MUST amend this graph

If your change touches loom's pipeline — any file under
`src/kgspin_loom/{engine,stitch,snapping,join_strategies,build}/`, or
`corroboration.py` / `storage/views.py` / `provenance/{stitch_provenance,contract}.py`
— then in the **same PR** you must:
1. Re-run `ast_build.py` (static, code-derived). If a stitch/assemble/resolve/snap
   **seam's behaviour** changed, also re-run `ast_trace.py` + `reconcile.py` (dynamic).
2. Commit the regenerated `graph/*.json` + `graph/GRAPH-SUMMARY.md`.
3. Check the PR checklist item (`.github/pull_request_template.md`).

A stale data-flow graph silently invalidates the loom data-flow RCAs built on it —
this is why it is governed, not best-effort.

## Automated enforcement

Run all layers locally with **`make graph-check`** (advisory) or **`make graph-check-strict`** (blocking).

- **PRIMARY — path-coupling (blocking).** `scripts/ci/check_graph_amended.sh`. If a
  PR's changed files intersect the loom pipeline above and do NOT also touch this
  dir, the build **fails**. The gate's trigger set mirrors `ast_build.py`'s scan
  scope, so a NEW pipeline module trips it automatically.
  - **Override** for a genuine no-graph-impact change (any one): a `graph-noop`
    **label**, `graph-noop` in the **PR body**, `graph-noop` in a **commit message**,
    or locally `GRAPH_GATE_OVERRIDE=1`.
- **SECONDARY — static-consistency (real drift gate).**
  `scripts/ci/graph_static_consistency.py`. Regenerates from source and asserts
  **committed graph == code-derived graph** (both directions). Advisory
  by default; promote-to-blocking once it runs clean across ≥3
  consecutive pipeline-touching PRs.
- **TERTIARY — trace-freshness (local-loop guard).**
  `scripts/ci/graph_trace_freshness.py`. Flags a committed dynamic trace older than
  the pipeline source. Advisory (mtime is a local signal — a no-op in a fresh CI
  checkout, by design).
