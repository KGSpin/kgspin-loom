#!/usr/bin/env bash
# check_graph_amended.sh — loom data-flow graph PRIMARY enforcement: path-coupling gate.
#
# Adapted from kgspin-core scripts/ci/check_graph_amended.sh, re-rooted to
# loom. Compatible with bash 3.2+ (macOS default). Runnable locally and in CI.
#
# The canonical loom data-flow graph (docs/architecture/loom-dataflow-graph/) is a
# governed amend-on-change artifact. This gate asserts COUPLING:
#
#     a PR that changes loom's stitch/assemble/resolve/snap pipeline MUST, in the
#     same PR, also touch the canonical graph dir (regenerate / amend the affected
#     artifacts) — otherwise the build fails.
#
# Why coupling and NOT a regenerate-and-diff: the dynamic trace layer
# (trace_capture_all.json + the reconciled artifacts) is NOT purely machine-
# regenerable in CI (it runs the real seams). The static-consistency tripwire
# (advisory) lives separately in graph_static_consistency.py and DOES regenerate-
# and-diff the static layer (ast_build.py is deterministic). THIS script is the
# robust, real enforcement.
#
# Override (for genuine no-graph-impact changes), any ONE of:
#   - env  GRAPH_GATE_OVERRIDE=1
#   - a "graph-noop" token in any commit message in the diff range
#   - a "graph-noop" token in the PR body          (CI: PR_BODY env)
#   - a "graph-noop" label on the PR               (CI: PR_LABELS env)
#
# Usage:
#   scripts/ci/check_graph_amended.sh [BASE_REF] [HEAD_REF]
# Env overrides:
#   BASE_REF (default: origin/master)   HEAD_REF (default: HEAD)
#   GRAPH_GATE_OVERRIDE, GRAPH_NOOP_TOKEN (default "graph-noop"), PR_BODY, PR_LABELS
#
# Reference: docs/architecture/loom-dataflow-graph/README.md
set -euo pipefail

README="docs/architecture/loom-dataflow-graph/README.md"
GRAPH_DIR_RE='(^|/)docs/architecture/loom-dataflow-graph/'

# The loom pipeline surface. Anchored to src/kgspin_loom so a same-named test
# fixture or doc cannot trip the gate. This MIRRORS ast_build.py's scan scope
# (SCOPE_DIRS + SCOPE_FILES) exactly — so a NEW pipeline module trips the gate
# automatically, with zero per-file maintenance, and the gate's trigger set is the
# graph's own input set (core's broaden-by-default principle).
EXTRACTION_RE='(^|/)src/kgspin_loom/(engine|stitch|snapping|join_strategies|build)/.*\.py$'
# Single-file pipeline modules outside the scanned packages.
EXTRACTION_RE="$EXTRACTION_RE"'|(^|/)src/kgspin_loom/corroboration\.py$'
EXTRACTION_RE="$EXTRACTION_RE"'|(^|/)src/kgspin_loom/storage/views\.py$'
EXTRACTION_RE="$EXTRACTION_RE"'|(^|/)src/kgspin_loom/provenance/(stitch_provenance|contract)\.py$'

# Exclusions — files physically under the scanned packages that are NOT on the
# data-flow (so editing them cannot stale the graph). Keep MINIMAL: an excluded
# file that later grows a dataflow seam is a silent gate hole. When in doubt do NOT
# exclude — a spurious trip is cheap to clear with graph-noop; a missed stale graph
# is the failure mode we are killing.
EXTRACTION_EXCLUDE_RE='(^|/)src/kgspin_loom/(engine|stitch|snapping|join_strategies|build)/.*/__pycache__/'

BASE_REF="${1:-${BASE_REF:-origin/master}}"
HEAD_REF="${2:-${HEAD_REF:-HEAD}}"
TOKEN="${GRAPH_NOOP_TOKEN:-graph-noop}"

# --- resolve diff range ----------------------------------------------------
if ! git rev-parse --verify --quiet "$BASE_REF" >/dev/null; then
  echo "WARN: base ref '$BASE_REF' not found; cannot compute changed-file set." >&2
  echo "      (CI must checkout with fetch-depth: 0 and pass the PR base SHA.)" >&2
  echo "graph-gate: SKIPPED (no base ref) — not failing the build." >&2
  exit 0
fi
MERGE_BASE="$(git merge-base "$BASE_REF" "$HEAD_REF" 2>/dev/null || echo "$BASE_REF")"

if [ "$HEAD_REF" = "HEAD" ]; then
  # local use: working tree (committed + staged + unstaged) vs merge-base
  CHANGED="$(git diff --name-only "$MERGE_BASE")"
else
  # CI use: commit range
  CHANGED="$(git diff --name-only "$MERGE_BASE" "$HEAD_REF")"
fi

EXTRACTION_HITS="$(printf '%s\n' "$CHANGED" | grep -E "$EXTRACTION_RE" | grep -Ev "$EXTRACTION_EXCLUDE_RE" || true)"
GRAPH_HITS="$(printf '%s\n' "$CHANGED" | grep -E "$GRAPH_DIR_RE" || true)"

# --- pass paths ------------------------------------------------------------
if [ -z "$EXTRACTION_HITS" ]; then
  echo "graph-gate: PASS — no loom pipeline files changed (graph amendment not required)."
  exit 0
fi
if [ -n "$GRAPH_HITS" ]; then
  echo "graph-gate: PASS — loom pipeline changed AND canonical graph dir touched:"
  printf '  pipeline:\n'; printf '    %s\n' $EXTRACTION_HITS
  printf '  graph:\n';    printf '    %s\n' $GRAPH_HITS
  exit 0
fi

# --- pipeline changed, graph NOT touched: check override -------------------
override=0; reason=""
if [ "${GRAPH_GATE_OVERRIDE:-0}" = "1" ]; then override=1; reason="GRAPH_GATE_OVERRIDE=1"; fi
if [ $override -eq 0 ] && git log --format=%B "${MERGE_BASE}..${HEAD_REF}" 2>/dev/null | grep -qi "$TOKEN"; then
  override=1; reason="'$TOKEN' token in a commit message"
fi
if [ $override -eq 0 ] && printf '%s' "${PR_BODY:-}" | grep -qi "$TOKEN"; then
  override=1; reason="'$TOKEN' token in PR body"
fi
if [ $override -eq 0 ] && printf '%s' "${PR_LABELS:-}" | tr ',' ' ' | grep -qiw "$TOKEN"; then
  override=1; reason="'$TOKEN' label on PR"
fi

if [ $override -eq 1 ]; then
  echo "graph-gate: PASS (OVERRIDDEN via $reason) — loom pipeline changed without a graph amendment."
  echo "  Overridden files:"; printf '    %s\n' $EXTRACTION_HITS
  echo "  Trusting the author's assertion that these changes do not affect the data-flow graph."
  exit 0
fi

cat >&2 <<EOF

graph-gate: FAIL — data-flow graph amend-on-change violation.

This PR changes loom's stitch/assemble/resolve/snap pipeline but does NOT touch the
canonical loom data-flow graph. The graph is where loom data-flow RCAs land
(orphan-suppression, membership-by-relationship-endpoint, resolve_view union); if
the pipeline changes and the graph silently goes stale, those RCAs are graph-backed
by a lie.

  Loom pipeline files changed in this PR:
$(printf '    %s\n' $EXTRACTION_HITS)

  Required (same PR): amend docs/architecture/loom-dataflow-graph/
    1. re-run ast_build.py (static, code-derived — regenerates graph/*.json);
       re-run ast_trace.py + reconcile.py if a stitch/assemble/resolve/snap seam's
       behaviour changed (dynamic re-validation)
    2. update the affected graph/*.json + graph/GRAPH-SUMMARY.md
    3. check the PR-template graph item

  If this change genuinely does NOT affect the data-flow graph, override with
  ANY ONE of:
    - add a "$TOKEN" label to the PR
    - put "$TOKEN" in the PR body
    - include "$TOKEN" in a commit message
    - (local) GRAPH_GATE_OVERRIDE=1 scripts/ci/check_graph_amended.sh

  See:  $README
EOF
exit 1
