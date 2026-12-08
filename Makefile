# kgspin-loom — developer entry points.
#
# graph-check / graph-check-strict run the data-flow-graph gates
# locally (the parity of the CI dataflow-graph-gate workflow). Run these before
# pushing a change to loom's stitch/assemble/resolve/snap pipeline.

GRAPH_DIR := docs/architecture/loom-dataflow-graph

.PHONY: graph-build graph-trace graph-check graph-check-strict graph-regen

## graph-build — regenerate the static, code-derived graph (deterministic).
graph-build:
	python $(GRAPH_DIR)/ast_build.py

## graph-trace — re-run the dynamic seam trace + reconcile (in-memory, no model calls).
graph-trace:
	python $(GRAPH_DIR)/ast_trace.py
	python $(GRAPH_DIR)/reconcile.py

## graph-regen — full regeneration (static + dynamic + reconcile).
graph-regen: graph-build graph-trace

## graph-check — data-flow graph gates, advisory (local parity of the CI gate).
graph-check:
	bash scripts/ci/check_graph_amended.sh || true
	python scripts/ci/graph_static_consistency.py
	python scripts/ci/graph_trace_freshness.py

## graph-check-strict — promote the consistency + freshness gates to blocking.
graph-check-strict:
	bash scripts/ci/check_graph_amended.sh
	python scripts/ci/graph_static_consistency.py --strict
	python scripts/ci/graph_trace_freshness.py --strict
