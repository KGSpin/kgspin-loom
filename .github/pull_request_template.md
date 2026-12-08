<!-- kgspin-loom PR template -->

## Summary

<!-- What does this PR do and why? -->

## Data-flow graph

If this PR changes loom's **stitch / assemble / resolve_view / snap / corroborate /
world-graph** pipeline (any file under `src/kgspin_loom/{engine,stitch,snapping,join_strategies,build}/`,
or `corroboration.py` / `storage/views.py` / `provenance/{stitch_provenance,contract}.py`),
the canonical data-flow graph must be amended **in this same PR**:

- [ ] I re-ran `python docs/architecture/loom-dataflow-graph/ast_build.py` and committed the regenerated `graph/*.json`.
- [ ] If a stitch/assemble/resolve/snap **seam's behaviour** changed, I re-ran `ast_trace.py` + `reconcile.py` and committed `graph/trace_capture_all.json` + the reconciled artifacts.
- [ ] `make graph-check` passes locally (or this change does **not** touch the pipeline — `graph-noop`).

> A stale data-flow graph silently invalidates the analyses that rely on it
> (orphan-suppression, membership-by-relationship-endpoint, resolve_view union).
> `make graph-check-strict` enforces the path-coupling above.

## Testing

<!-- How was this verified? -->
