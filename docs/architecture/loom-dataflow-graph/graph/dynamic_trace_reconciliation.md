# Dynamic-Trace Reconciliation — loom stitch/assemble/resolve/snap seams

**Ported from:** kgspin-core docs/architecture/pipeline-dataflow-graph/ast_trace.py  
**Backend:** in-memory; ZERO network / ZERO model backend (no model calls)  
**Scenarios:** pharma (financial(PFE)+clinical(NCT) sharing COMMERCIAL_OFFERING|paxlovid), tech (financial(NVDA)+research(arxiv) sharing CHIP|h100)  
**Isolation:** read-only sys.settrace; no production mutation; strict mode (no lenient flag).

Method: build the static AST skeleton (`ast_build.py`), then run each loom pipeline seam under read-only `sys.settrace` over ≥2 in-memory source-graphs that share ≥1 canonical entity, and reconcile. A pure static graph over-approximates the per-seam subgraph (short-name / dynamic-dispatch candidate edges); these runs give the precise, runtime-confirmed sets.

## Seams exercised — coverage

| loom seam | behaviour it makes graph-backed |
|---|---|
| `resolve_view_union` | membership (`by_canonical_key`) + resolve_view union + intrinsic dedup + edge-evidence aggregation + corroboration propagation (master-snap / RIS / CCA). |
| `from_graph_view` | the `from_graph_view` `source_doc_id` partition + the ORPHAN-SUPPRESSION render-guard (an edge with `source_doc_id is None` renders only when both endpoints are nodes; never dangled / bridged). |
| `stitch_two_hop` | the cross-domain two-hop join + JoinGuard (earned-evidence + cross-issuer frequency) + near-misses. |
| `assemble_world` | world-graph build + bounded BFS serialize + focus-narrowing / honest-empty (orphan suppression at render time). |
| `snap_corroborate` | the snapping pipeline (candidate-gen → EXACT → attribute-flow) feeding the master-snap corroboration signal + `same_as` identity edges back through resolve_view (the snap/stitch path). |

## Node-level dynamic confirmation of the static reachability skeleton

Every static node that is reachable from a pipeline entry OR fired in a trace is cross-referenced against the dynamic capture (211 of 643 static nodes are statically reachable from the 11 loom entries).

- **DYN_CONFIRMED: 101** — statically reachable AND fired: the live path is corroborated by a real run.
- **DYN_CONTRADICTED: 52** — fired but statically unreachable from every entry (a dispatch/instantiation seam the AST could not resolve). Split: {'DISPATCH_SEAM': 49, 'INSTANTIATION_SEAM': 3}.
- **DYN_UNOBSERVED: 110** — statically reachable but never fired in these seam fixtures (a SAMPLE — neither confirm nor deny; treat as lower-confidence).

### DYN_CONTRADICTED — fired where static reachability said unreachable

Every fired node executed during the seam call. The split tells you the MECHANISM — **do NOT read the headline as 'N graph bugs':**

- **DISPATCH_SEAM: 49** — reached ONLY via a genuine runtime dispatch (a provider/engine/store/registry indirection) the AST flags `resolution=dynamic` without a resolved target. These are the rubric-critical corrections.
- **INSTANTIATION_SEAM: 3** — reachable once the graph is credited with the `ClassName(...)`→`__init__` / `__post_init__` / nested-scope edges a pure AST walker omits. A known edge-resolution gap, not a hidden dispatch branch.

<details><summary>DISPATCH_SEAM nodes</summary>


`BuilderDeps`, `CanonicalizationReport`, `MergeRecord`, `PairwiseMergeAudit`, `PartitionSpec`, `_pick_type`, `source_from_edge_list`, `AssemblyIndex`, `_bridge_of`, `_edge_score`, `_endpoint`, `corroborated`, `CalibrationMap`, `MergePolicy`, `MergeTier`, `_empty_tier_signals`, `PrecisionReadout`, `CandidateProvider`, `__init__`, `MasterRowSpec`, `SurrealCandidateProvider`, `__init__`, `propose_many`, `ReadOnlyGuardClient`, `ShadowWriter`, `Matcher`, `ExactMatcher`, `__init__`, `FuzzyMatcher`, `snapped`, `NormalizationPolicy`, `all_suffixes`, `InheritedEdgeSpec`, `OriginGraphIndex`, `OriginMaster`, `OriginSnapConfig`, `OriginSnapper`, `PortCandidateProvider`, `ReadTimeSnapper`, `SearchResults`, `SearchSectionNote`, `hops`, `TrustPolicy`, `__post_init__`, `JoinGuard`, `_earn`, `total_merges`, `NodeIndex`, `StitchSpec`

</details>

<details><summary>INSTANTIATION_SEAM nodes</summary>


`__init__`, `AuditResult`, `__post_init__`

</details>

> **Honest framing:** the seam fixtures are a SAMPLE (2 scenarios × 5 seams). DYN_CONFIRMED = corroborated on these runs, not 'validated for all inputs'. DYN_UNOBSERVED nodes are exactly the cells a rubric must treat as lower-confidence.

## Per-seam × scenario measurements

| seam | scenario | fired nodes | fired edges | probes fired | wall(s) | err | key metrics |
|---|---|--:|--:|--:|--:|---|---|
| resolve_view_union | pharma | 141 | 105 | 6 | 0.779 | ok | dedup_count=1, stitched_count=1, corroborated_count=2, max_edge_evidence_count=1 |
| from_graph_view | pharma | 31 | 43 | 6 | 0.001 | ok | unkeyed_relationships=1, dedup_count=1, orphan_edges_rendered=1 |
| stitch_two_hop | pharma | 25 | 32 | 3 | 0.001 | ok | stitched_paths=1 |
| assemble_world | pharma | 60 | 70 | 6 | 0.009 | ok | stitched_paths=1, full_status=full, empty_status=empty |
| snap_corroborate | pharma | 60 | 72 | 9 | 0.002 | ok | snapped=2, no_snap=1, master_snap_corroborated_nodes=1 |
| resolve_view_union | tech | 30 | 44 | 6 | 0.001 | ok | dedup_count=1, stitched_count=1, corroborated_count=2, max_edge_evidence_count=2 |
| from_graph_view | tech | 31 | 43 | 6 | 0.001 | ok | unkeyed_relationships=1, dedup_count=1, orphan_edges_rendered=1 |
| stitch_two_hop | tech | 25 | 32 | 3 | 0.001 | ok | stitched_paths=1 |
| assemble_world | tech | 45 | 64 | 6 | 0.001 | ok | stitched_paths=1, full_status=full, empty_status=empty |
| snap_corroborate | tech | 60 | 74 | 9 | 0.002 | ok | snapped=2, no_snap=1, master_snap_corroborated_nodes=1 |

## Static ↔ dynamic deltas (per seam, union over scenarios)

| seam | dyn-confirmed nodes | dyn-confirmed edges | dead static edges | dynamic-only edges | resolved dyn seams |
|---|--:|--:|--:|--:|--:|
| assemble_world | 60 | 70 | 8 | 23 | 6 |
| from_graph_view | 31 | 43 | 16 | 12 | 2 |
| resolve_view_union | 141 | 107 | 8 | 73 | 2 |
| snap_corroborate | 60 | 74 | 30 | 23 | 4 |
| stitch_two_hop | 25 | 32 | 6 | 13 | 3 |

- **dead static edges** = static call edges whose source fired but whose target did not (the branch wasn't taken on these runs).
- **dynamic-only edges** = edges that fired but the static resolver did not emit (runtime dispatch the AST couldn't see).
- **resolved dyn seams** = static `resolution=dynamic` edges that DID fire → the dispatch seam's runtime target is confirmed.

## VERDICT — did each RCA seam's load-bearing function actually execute?

Measured by the named seam-probes (`ast_trace.SEAM_PROBES`) firing during the run.

| seam | scenarios | probes that fired |
|---|---|---|
| `resolve_view_union` | pharma, tech | bridge_key, corroborate_node, edge_corroboration_min, membership.from_rows, promote_corroboration, resolve_view |
| `from_graph_view` | pharma, tech | bridge_key, corroborate_node, edge_corroboration_min, membership.from_graph_view, promote_corroboration, resolve_view |
| `stitch_two_hop` | pharma, tech | join_guard_build, near_misses, stitch_two_hop |
| `assemble_world` | pharma, tech | assemble_world, bfs_bounded, join_guard_build, near_misses, serialize_world, stitch_two_hop |
| `snap_corroborate` | pharma, tech | bridge_key, candidate_gen, corroborate_node, edge_corroboration_min, exact_match, membership.from_rows, promote_corroboration, resolve_view, snap_propose |

All five seams — membership/`from_graph_view`, `resolve_view` union, orphan-suppression, the snap/stitch path — fire their load-bearing functions on every scenario, so the loom data-flow graph is now dynamically corroborated, not just statically derived.
