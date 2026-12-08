# loom Data-Flow Graph — Summary (the human entry point)

**Governance:** [README](../README.md) (adapted from kgspin-core)  
**Status:** LIVING — amend on every change to loom's stitch/assemble/resolve/snap pipeline.

This graph models how a change to loom's **stitch → assemble → `resolve_view` → snap/corroborate → world-graph** pipeline propagates through the code to the rendered output — the place loom data-flow RCAs land. It is built two ways and reconciled: a static, code-derived AST skeleton (`ast_build.py`) and a dynamic, real-run trace (`ast_trace.py` + `reconcile.py`).

## Static graph (code-derived, deterministic)

- **643 nodes** — 63 modules, 106 classes, 205 functions, 259 methods, 10 nested.
- **558 call edges** — 419 static / 139 dynamic-dispatch (the runtime seams).
- **122 gate nodes** (GATE / THRESHOLD / EARLY_RETURN / AGGREGATION / LLM / SELF_REF).
- **63 config-field read sites** across 44 distinct toggles — the loom analog of core's bundle-field sites (the dials that gate pipeline behaviour: `enable_fuzzy`, `frequency_k`, `bypass_dedupe`, `default_hops`, `max_nodes`, `max_n`/`max_k`, …).
- **11 of 11 pipeline entries resolved** in the source.

### Per-entry static reachability

| pipeline entry | reachable nodes |
|---|--:|
| `assemble_world` | 36 |
| `assembly_from_graph_view` | 3 |
| `assembly_from_rows` | 5 |
| `assembly_from_store` | 34 |
| `build_world_graph` | 171 |
| `cluster_view_by_policy` | 22 |
| `corroborate_node` | 6 |
| `resolve_view` | 45 |
| `serialize_world` | 19 |
| `snap_propose` | 52 |
| `stitch_two_hop` | 15 |

## Dynamic confirmation (real runs, in-memory / strict)

10 runs (5 seams × 2 scenarios), 0 errors. Node-level confirmation against the static skeleton:

- **DYN_CONFIRMED: 101** (statically reachable AND fired)
- **DYN_CONTRADICTED: 52** (fired but statically unreachable — dispatch/instantiation seams: {'DISPATCH_SEAM': 49, 'INSTANTIATION_SEAM': 3})
- **DYN_UNOBSERVED: 110** (reachable, not fired in this sample)

### Per-seam static↔dynamic deltas

| seam | dyn nodes | dyn edges | dead static | dynamic-only | resolved dyn seams |
|---|--:|--:|--:|--:|--:|
| `assemble_world` | 60 | 70 | 8 | 23 | 6 |
| `from_graph_view` | 31 | 43 | 16 | 12 | 2 |
| `resolve_view_union` | 141 | 107 | 8 | 73 | 2 |
| `snap_corroborate` | 60 | 74 | 30 | 23 | 4 |
| `stitch_two_hop` | 25 | 32 | 6 | 13 | 3 |

See [`dynamic_trace_reconciliation.md`](dynamic_trace_reconciliation.md) for the full per-seam × scenario report and the RCA-coverage verdicts.

## Artifacts (`graph/`)

| file | content | layer |
|---|---|---|
| `nodes.json` | every module/class/function/method | static |
| `call_edges.json` | resolved + dynamic-dispatch call edges | static |
| `inheritance.json` / `imports.json` | class→base, module→import | static |
| `config_field_sites.json` | config/policy toggle read sites | static |
| `gate_nodes.json` | non-compositional nodes | static |
| `pipeline_pathways.json` | per-entry reachable subgraph + cross diff | static |
| `reachability.json` | config-field → reachable-output map | static |
| `trace_capture_all.json` | raw dynamic seam capture | dynamic |
| `pipeline_pathways_dynamic.json` | dyn-confirmed subgraphs + node confirmation | dynamic |
| `dynamic_trace_reconciliation.md` | the reconciliation report + verdicts | dynamic |

## Regenerate

```bash
make graph-regen     # static (ast_build) + dynamic (ast_trace + reconcile)
make graph-check     # data-flow graph gates (advisory)
```
