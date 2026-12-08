#!/usr/bin/env python3
"""ast_build.py — the REAL, code-introspecting AST data-flow graph builder (loom).

Adapted from kgspin-core's ``docs/architecture/pipeline-dataflow-graph/ast_build.py``,
re-rooted to ``kgspin_loom`` and pointed at loom's pipeline surface —
the **stitch → assemble → resolve_view → snap/corroborate → world-graph** layer.
The generic AST machinery (ModuleAnalyzer / GraphBuilder / reachability) is byte-for-
byte the core instrument; only the *configuration* block below is loom's.

It walks loom's pipeline source with the Python ``ast`` module and DERIVES the
graph from the code itself, so re-running it after a code change regenerates a
graph that reflects the code — it cannot silently go stale (the CI drift gate,
``scripts/ci/graph_static_consistency.py``, relies on this determinism).

What it emits (all under ``<this dir>/graph/``):
  * nodes.json              every module / class / function / method
  * call_edges.json         resolved + dynamic-dispatch call edges
  * inheritance.json        class -> base edges
  * imports.json            module -> imported module/symbol edges
  * config_field_sites.json every config/policy toggle read site (the loom analog
                            of core's bundle-field sites — the dials that gate
                            stitch/assemble/resolve/snap behaviour: enable_fuzzy,
                            frequency_k, bypass_dedupe, trust, caps, default_n/k …)
  * pipeline_pathways.json  reachable subgraph per pipeline entry + cross diff
  * gate_nodes.json         non-compositional nodes (GATE/THRESHOLD/EARLY_RETURN/
                            AGGREGATION/LLM/SELF_REF)
  * reachability.json       config-field -> reachable-output per entry, dead-end map

Scope (loom's pipeline surface):
  src/kgspin_loom/engine/**            (assembly, service, expansion, cache, …)
  src/kgspin_loom/stitch/**            (naive_join, repository, er/**)
  src/kgspin_loom/snapping/**          (engine, readtime, candidates, matchers/**, …)
  src/kgspin_loom/join_strategies/**
  src/kgspin_loom/build/**             (world_graph, builder, entity_resolution, …)
  src/kgspin_loom/corroboration.py
  src/kgspin_loom/storage/views.py
  src/kgspin_loom/provenance/stitch_provenance.py
  src/kgspin_loom/provenance/contract.py

The gate's trigger set (``scripts/ci/check_graph_amended.sh`` EXTRACTION_RE) mirrors
exactly this scan scope, so a NEW pipeline module trips the gate automatically.

Determinism: stdlib only (ast, json, pathlib). All collections sorted before
serialization. Re-run == byte-for-byte identical output.

Usage:
    python docs/architecture/loom-dataflow-graph/ast_build.py
    python docs/architecture/loom-dataflow-graph/ast_build.py --out /tmp/g
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

# --------------------------------------------------------------------------
# Configuration  (the ONLY loom-specific block; the rest is the core instrument)
# --------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]  # docs/architecture/loom-dataflow-graph -> repo root
SRC = REPO / "src"
PKG = "kgspin_loom"

# Module sub-trees to introspect (whole packages). Relative to SRC/kgspin_loom.
SCOPE_DIRS = ("engine", "stitch", "snapping", "join_strategies", "build")
# Individual pipeline modules outside the scanned packages (relative to SRC/kgspin_loom).
SCOPE_FILES = (
    "corroboration.py",
    "storage/views.py",
    "provenance/stitch_provenance.py",
    "provenance/contract.py",
)

# The loom pipeline entry points (the dataflow's public seams — the analog of
# core's 6 extractor ``extract`` entries). Reachability/pathways/gate-membership
# are computed from these. A seam absent at build time is reported, not fatal.
PIPELINE_ENTRIES = {
    # assembly / membership (the by_canonical_key inverted bridge index)
    "assembly_from_rows": f"{PKG}.engine.assembly.AssemblyIndex.from_rows",
    "assembly_from_graph_view": f"{PKG}.engine.assembly.AssemblyIndex.from_graph_view",
    "assembly_from_store": f"{PKG}.engine.assembly.AssemblyIndex.from_store",
    # resolve_view (the §3 view-time union + dedup + corroboration)
    "resolve_view": f"{PKG}.engine.assembly.resolve_view",
    # corroboration propagation (multi-signal master-snap / RIS / CCA)
    "corroborate_node": f"{PKG}.engine.corroboration_propagation.corroborate_node",
    # tiered-merge clustering (master-anchored, policy-driven)
    "cluster_view_by_policy": f"{PKG}.engine.merge_policy.cluster_view_by_policy",
    # world-graph build (assemble + serialize the joined World)
    "assemble_world": f"{PKG}.build.world_graph.assemble_world",
    "serialize_world": f"{PKG}.build.world_graph.serialize_world",
    # stitch / two-hop join
    "stitch_two_hop": f"{PKG}.stitch.naive_join.stitch_two_hop",
    # snapping (surface -> master, propose/measure)
    "snap_propose": f"{PKG}.snapping.engine.SnappingEngine.propose",
    # service orchestrator (the build_world_graph end-to-end seam)
    "build_world_graph": f"{PKG}.engine.service.build_world_graph",
}

# Document-state accumulators (ACCUM scope). Writes/reads to these on a ``self`` /
# ``idx`` / ``world`` / ``index`` receiver are tracked as document-state flow.
# Curated from loom's load-bearing in-memory maps: the assembly inverted index,
# the World node/edge accumulators, the per-source postings.
ACCUMULATORS = frozenset({
    "by_canonical_key", "key_meta", "ckey_to_bkey", "source_graphs",
    "snapped_bridge_keys", "pending_source_graphs", "unkeyed_relationships",
    "source_meta", "entities", "relationships", "nodes", "edges", "adjacency",
    "domain_graphs", "stitched_paths", "near_misses", "lens_sources",
    "postings", "node_sources", "edges_by_key", "treats_by_offering",
})

# Builtins / stdlib names we never record as project call edges.
_BUILTIN_NAMES = frozenset({
    "len", "list", "dict", "set", "tuple", "str", "int", "float", "bool",
    "print", "range", "enumerate", "zip", "map", "filter", "sorted", "reversed",
    "min", "max", "sum", "any", "all", "abs", "round", "isinstance",
    "issubclass", "getattr", "setattr", "hasattr", "delattr", "type", "repr",
    "format", "open", "iter", "next", "frozenset", "bytes", "bytearray",
    "super", "property", "staticmethod", "classmethod", "id", "hash", "vars",
    "dir", "callable", "ord", "chr", "hex", "oct", "bin", "divmod", "pow",
    "slice", "object", "Exception", "ValueError", "TypeError", "KeyError",
    "RuntimeError", "AttributeError", "IndexError", "StopIteration",
    "NotImplementedError", "append", "extend", "add", "update", "get", "pop",
    "keys", "values", "items", "join", "split", "strip", "lower", "upper",
    "startswith", "endswith", "replace", "format", "encode", "decode", "copy",
    "setdefault", "sort", "discard", "union", "intersection", "difference",
})

# Receiver var names that signal a runtime-dynamic dispatch seam (provider/engine/
# matcher/store/registry, getattr-bound). Calls on these are resolution=dynamic.
_DYNAMIC_RECEIVERS = frozenset({
    "registry", "runner", "rule", "spec", "producer", "enricher", "backend",
    "provider", "engine", "snapper", "matcher", "guard", "store", "client",
    "adapter", "resolver", "policy", "loader", "handler", "callback", "cls",
    "type_policy", "trust_policy", "bridge_rule", "candidate_provider",
})

# Config/policy receivers whose attribute reads are the loom analog of core's
# bundle-field read sites — the toggles that GATE pipeline behaviour. A read of
# ``config.enable_fuzzy`` / ``policy.frequency_k`` / ``caps["max_nodes"]`` is a
# governing-field read site (the mutation-impact map).
_CONFIG_RECEIVERS = frozenset({
    "config", "cfg", "snap_config", "snap_cfg", "policy", "join_policy",
    "caps", "gog_config", "type_policy", "trust_policy", "self.config",
})


# --------------------------------------------------------------------------
# Module discovery
# --------------------------------------------------------------------------

def _module_name(path: Path) -> str:
    """src/kgspin_loom/engine/assembly.py -> kgspin_loom.engine.assembly."""
    rel = path.relative_to(SRC).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def discover_modules() -> list[tuple[str, Path]]:
    mods: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for sub in SCOPE_DIRS:
        root = SRC / PKG / sub
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            if path not in seen:
                seen.add(path)
                mods.append((_module_name(path), path))
    for rel in SCOPE_FILES:
        path = SRC / PKG / rel
        if path.exists() and path not in seen:
            seen.add(path)
            mods.append((_module_name(path), path))
    return sorted(mods)


# --------------------------------------------------------------------------
# AST walking
# --------------------------------------------------------------------------

def _sig(node: ast.AST) -> str:
    """Best-effort signature string for a def node."""
    try:
        args = ast.unparse(node.args)  # type: ignore[attr-defined]
    except Exception:
        args = "..."
    return f"({args})"


def _is_accumulator(attr: str) -> bool:
    if attr in ACCUMULATORS:
        return True
    # side-channel convention: ._<x>_relationships / _<x>_cache / _<x>_index
    return attr.startswith("_") and (
        attr.endswith("_relationships")
        or attr.endswith("_pass_cache")
        or attr.endswith("_entities")
        or attr.endswith("_index")
    )


class ModuleAnalyzer:
    """Walks one module's AST, emitting nodes, edges, sites for that module."""

    def __init__(self, module: str, path: Path, source: str):
        self.module = module
        self.path = path
        self.rel = str(path.relative_to(REPO))
        self.tree = ast.parse(source, filename=str(path))

        # local name -> fully-qualified target (module or symbol)
        self.import_map: dict[str, str] = {}
        # local name -> True if it's a module alias (vs symbol)
        self.import_is_module: dict[str, bool] = {}

        self.nodes: list[dict] = []
        self.inheritance: list[dict] = []
        self.imports: list[dict] = []
        self.config_sites: list[dict] = []
        # raw calls captured per enclosing function scope: (from_id, callnode)
        self.raw_calls: list[tuple[str, ast.Call]] = []
        # class short name -> base name strings (for inheritance resolution)
        self.class_bases: dict[str, list[str]] = {}
        # fid -> {"kinds": set, "evidence": [str]} non-compositional tags
        self.gate_tags: dict[str, dict] = {}

    # -- pass 1: imports ----------------------------------------------------
    def collect_imports(self) -> None:
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    local = a.asname or a.name.split(".")[0]
                    target = a.name
                    self.import_map[local] = target
                    self.import_is_module[local] = True
                    self.imports.append({
                        "from_module": self.module, "to": target,
                        "kind": "import", "alias": a.asname or None,
                    })
            elif isinstance(n, ast.ImportFrom):
                if n.level:  # relative import — resolve against this package
                    base = self.module.rsplit(".", n.level)[0] if n.level <= self.module.count(".") + 1 else ""
                    mod = (base + "." + n.module) if n.module else base
                else:
                    mod = n.module or ""
                for a in n.names:
                    if a.name == "*":
                        continue
                    local = a.asname or a.name
                    target = f"{mod}.{a.name}" if mod else a.name
                    self.import_map[local] = target
                    self.import_is_module[local] = False
                    self.imports.append({
                        "from_module": self.module, "to": target,
                        "kind": "from_import", "alias": a.asname or None,
                    })

    # -- pass 2: nodes + edges + sites -------------------------------------
    def collect(self) -> None:
        # module node
        self.nodes.append({
            "id": self.module, "name": self.module.split(".")[-1],
            "file": self.rel, "line": 1, "kind": "module",
            "signature": "", "reads_state": [], "writes_state": [],
        })
        self._walk_body(self.tree.body, scope_id=self.module,
                        class_name=None, func_id=None)

    def _walk_body(self, body, scope_id, class_name, func_id):
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                self._handle_class(stmt, scope_id)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._handle_func(stmt, scope_id, class_name)

    def _handle_class(self, node: ast.ClassDef, scope_id: str):
        cid = f"{self.module}.{node.name}"
        bases = [self._name_of(b) for b in node.bases]
        bases = [b for b in bases if b]
        self.class_bases[node.name] = bases
        self.nodes.append({
            "id": cid, "name": node.name, "file": self.rel,
            "line": node.lineno, "kind": "class", "signature": "",
            "bases": bases, "reads_state": [], "writes_state": [],
        })
        for b in bases:
            self.inheritance.append({"from": cid, "base": b, "to_resolved": None})
        # methods
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._handle_func(stmt, cid, node.name)
            elif isinstance(stmt, ast.ClassDef):
                self._handle_class(stmt, cid)

    def _handle_func(self, node, scope_id, class_name):
        if class_name:
            fid = f"{self.module}.{class_name}.{node.name}"
            kind = "method"
        else:
            fid = f"{self.module}.{node.name}"
            kind = "function"
        reads, writes = self._state_flow(node)
        self.nodes.append({
            "id": fid, "name": node.name, "file": self.rel,
            "line": node.lineno, "kind": kind, "signature": _sig(node),
            "class": class_name, "reads_state": reads, "writes_state": writes,
        })
        self._detect_gates(node, fid)
        # capture calls + config sites attributed to THIS function scope,
        # descending into the body but re-attributing nested defs to themselves.
        self._scan_calls_and_sites(node, fid, class_name)
        # nested defs
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested_id = f"{fid}.{stmt.name}"
                self.nodes.append({
                    "id": nested_id, "name": stmt.name, "file": self.rel,
                    "line": stmt.lineno, "kind": "nested_function",
                    "signature": _sig(stmt), "class": class_name,
                    "reads_state": [], "writes_state": [],
                })
                self._scan_calls_and_sites(stmt, nested_id, class_name)
            elif isinstance(stmt, ast.ClassDef):
                self._handle_class(stmt, fid)

    def _scan_calls_and_sites(self, func_node, fid, class_name):
        """Walk func body for Call + config-field sites, NOT descending into
        nested function/class defs (those are attributed separately)."""
        for child in func_node.body:
            for n in self._iter_no_nested(child):
                if isinstance(n, ast.Call):
                    self.raw_calls.append((fid, n))
                    self._maybe_config_call_site(n, fid)
                elif isinstance(n, ast.Attribute):
                    self._maybe_config_attr_site(n, fid)

    @staticmethod
    def _iter_no_nested(node):
        """Yield node + descendants, but do not descend into nested def/class."""
        stack = [node]
        while stack:
            cur = stack.pop()
            yield cur
            for child in ast.iter_child_nodes(cur):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef)):
                    continue
                stack.append(child)

    # -- config/policy toggle read sites (loom analog of bundle-field sites) --
    def _maybe_config_attr_site(self, attr: ast.Attribute, fid: str):
        # config.X  / self.config.X / policy.X / snap_config.X / caps.X
        if isinstance(attr.ctx, ast.Store):
            return  # an assignment TO the field is not a governing read
        if self._receiver_is_config(attr.value):
            self.config_sites.append({
                "field": attr.attr, "node": fid,
                "site": f"{self.rel}:{attr.lineno}", "via": "attribute",
                "receiver": self._receiver_label(attr.value),
            })

    def _maybe_config_call_site(self, call: ast.Call, fid: str):
        fn = call.func
        # getattr(config, "X", default) / config.get("X")
        if isinstance(fn, ast.Name) and fn.id == "getattr" and len(call.args) >= 2:
            recv, key = call.args[0], call.args[1]
            if self._receiver_is_config(recv) and isinstance(key, ast.Constant) \
                    and isinstance(key.value, str):
                self.config_sites.append({
                    "field": key.value, "node": fid,
                    "site": f"{self.rel}:{call.lineno}", "via": "getattr",
                    "receiver": self._receiver_label(recv),
                })
        # caps.get("max_nodes") / config.get("default_hops")
        if isinstance(fn, ast.Attribute) and fn.attr == "get" \
                and self._receiver_is_config(fn.value) and call.args \
                and isinstance(call.args[0], ast.Constant) \
                and isinstance(call.args[0].value, str):
            self.config_sites.append({
                "field": call.args[0].value, "node": fid,
                "site": f"{self.rel}:{call.lineno}", "via": "get",
                "receiver": self._receiver_label(fn.value),
            })

    @staticmethod
    def _receiver_is_config(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in _CONFIG_RECEIVERS
        if isinstance(node, ast.Attribute):
            # self.config.X  (receiver of the inner attribute is self.config)
            return node.attr in _CONFIG_RECEIVERS
        # caps["max_nodes"] handled as Subscript only when caps is the receiver
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return node.value.id in _CONFIG_RECEIVERS
        return False

    @staticmethod
    def _receiver_label(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return node.value.id
        return "?"

    # -- state flow (accumulator reads/writes) ------------------------------
    def _state_flow(self, func_node):
        reads: list[dict] = []
        writes: list[dict] = []
        seen_r, seen_w = set(), set()
        for child in func_node.body:
            for n in self._iter_no_nested(child):
                if isinstance(n, ast.Attribute) and self._accum_receiver(n.value):
                    if _is_accumulator(n.attr):
                        ctx = n.ctx
                        if isinstance(ctx, ast.Store):
                            if n.attr not in seen_w:
                                seen_w.add(n.attr)
                                writes.append({"state": n.attr, "scope": "ACCUM"})
                        else:
                            if n.attr not in seen_r:
                                seen_r.add(n.attr)
                                reads.append({"state": n.attr, "scope": "ACCUM"})
        return reads, writes

    @staticmethod
    def _accum_receiver(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in ("self", "idx", "index", "world", "kge", "orchestrator")
        return False

    # -- gate / non-compositional tagging (static AST patterns) ------------
    _LLM_CALL_NAMES = frozenset({
        "create_backend", "generate", "complete", "invoke", "ainvoke",
        "chat", "acomplete", "run_agent", "call_llm", "classify_nli",
    })
    _LLM_NAME_HINTS = ("agentic", "flash", "analyst", "_llm", "nli_enricher",
                       "gemini", "llm_derived")
    _AGG_NAMES = ("merge", "coalesce", "collapse", "fuse", "dedup",
                  "aggregate", "stitch", "reconcile", "consolidat",
                  "corroborat", "fold", "assemble", "resolve_view")
    _SELFREF_HINTS = ("self_ref", "self_reference", "selfref")

    def _detect_gates(self, node, fid):
        kinds: set[str] = set()
        ev: list[str] = []
        name = node.name.lower()

        # AGGREGATION — by function name
        if any(h in name for h in self._AGG_NAMES):
            kinds.add("AGGREGATION")
            ev.append(f"name~aggregation ({node.name})")
        # SELF_REF
        if any(h in name for h in self._SELFREF_HINTS):
            kinds.add("SELF_REF")
            ev.append(f"name~self-ref ({node.name})")
        # LLM — by function name hint
        if any(h in name for h in self._LLM_NAME_HINTS):
            kinds.add("LLM")
            ev.append(f"name~llm ({node.name})")

        # early-return-on-empty: a top-level `if <empty-ish>: return`
        for stmt in node.body[:6]:
            if isinstance(stmt, ast.If):
                if self._is_empty_guard(stmt.test) and self._has_return(stmt.body):
                    kinds.add("EARLY_RETURN")
                    ev.append(f"early-return guard @L{stmt.lineno}")
                    break

        # scan body (no nested) for thresholds, LLM calls, env/config gates
        for child in node.body:
            for n in self._iter_no_nested(child):
                if isinstance(n, ast.Compare) and self._is_threshold_cmp(n):
                    kinds.add("THRESHOLD")
                    ev.append(f"threshold compare @L{n.lineno}")
                elif isinstance(n, ast.Call):
                    fn = n.func
                    fname = fn.attr if isinstance(fn, ast.Attribute) else (
                        fn.id if isinstance(fn, ast.Name) else "")
                    if fname in self._LLM_CALL_NAMES:
                        kinds.add("LLM")
                        ev.append(f"llm call {fname}() @L{n.lineno}")
                    # env toggle gate: os.environ.get("KGSPIN_...") / ("LOOM_...")
                    if fname == "get" and n.args and isinstance(n.args[0], ast.Constant) \
                            and isinstance(n.args[0].value, str) \
                            and n.args[0].value.startswith(("KGSPIN_", "LOOM_")):
                        kinds.add("GATE")
                        ev.append(f"env toggle {n.args[0].value} @L{n.lineno}")
                elif isinstance(n, ast.Attribute) and n.attr == "environ":
                    kinds.add("GATE")
                    ev.append(f"os.environ gate @L{n.lineno}")
                # config-toggle gate: a read of a known config receiver field on a
                # branch test (enable_fuzzy / bypass_dedupe / trust …).
                elif isinstance(n, ast.Attribute) and self._receiver_is_config(n.value) \
                        and not isinstance(n.ctx, ast.Store):
                    kinds.add("GATE")
                    ev.append(f"config toggle {self._receiver_label(n.value)}.{n.attr} @L{n.lineno}")

        if kinds:
            self.gate_tags[fid] = {"kinds": sorted(kinds),
                                   "evidence": sorted(set(ev))}

    @staticmethod
    def _is_empty_guard(test) -> bool:
        # `not X`, `X is None`, `len(X) == 0`, `not X or ...`
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return True
        if isinstance(test, ast.Compare):
            for c in test.comparators:
                if isinstance(c, ast.Constant) and c.value in (None, 0, "", [], {}):
                    return True
        if isinstance(test, ast.BoolOp):
            return any(ModuleAnalyzer._is_empty_guard(v) for v in test.values)
        return False

    @staticmethod
    def _has_return(body) -> bool:
        return any(isinstance(s, ast.Return) for s in body)

    @staticmethod
    def _is_threshold_cmp(node: ast.Compare) -> bool:
        # numeric/confidence comparison: X >=/>/</<= <number or *floor/threshold/min/conf*>
        if not any(isinstance(op, (ast.GtE, ast.Gt, ast.Lt, ast.LtE))
                   for op in node.ops):
            return False
        operands = [node.left, *node.comparators]
        for o in operands:
            if isinstance(o, ast.Constant) and isinstance(o.value, (int, float)) \
                    and not isinstance(o.value, bool):
                return True
            nm = ""
            if isinstance(o, ast.Attribute):
                nm = o.attr.lower()
            elif isinstance(o, ast.Name):
                nm = o.id.lower()
            if any(h in nm for h in ("floor", "threshold", "min_conf",
                                      "confidence", "_min", "score", "cutoff",
                                      "rank", "frequency_k", "similarity")):
                return True
        return False

    # -- name resolution helpers -------------------------------------------
    def _name_of(self, node: ast.AST) -> str:
        """Dotted name string for a Name/Attribute expr (best effort)."""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = self._name_of(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        return ""


# --------------------------------------------------------------------------
# Cross-module resolution  (byte-for-byte the core instrument)
# --------------------------------------------------------------------------

class GraphBuilder:
    def __init__(self):
        self.analyzers: list[ModuleAnalyzer] = []
        self.node_ids: set[str] = set()
        # short name -> set of node ids (functions + methods) for dynamic resolve
        self.short_func: dict[str, set[str]] = defaultdict(set)
        self.short_method: dict[str, set[str]] = defaultdict(set)
        self.short_class: dict[str, set[str]] = defaultdict(set)
        self.class_methods: dict[str, set[str]] = defaultdict(set)  # classid -> method short names
        self.class_bases_global: dict[str, list[str]] = {}  # classid -> base names
        # module name -> its import_map / module-alias flags, for re-export chains
        self.module_imports: dict[str, dict[str, str]] = {}
        self.module_is_module: dict[str, dict[str, bool]] = {}

    def add(self, an: ModuleAnalyzer):
        self.analyzers.append(an)
        self.module_imports[an.module] = an.import_map
        self.module_is_module[an.module] = an.import_is_module
        for node in an.nodes:
            self.node_ids.add(node["id"])
            if node["kind"] == "function":
                self.short_func[node["name"]].add(node["id"])
            elif node["kind"] == "method":
                self.short_method[node["name"]].add(node["id"])
                cid = f"{an.module}.{node['class']}"
                self.class_methods[cid].add(node["name"])
            elif node["kind"] == "class":
                self.short_class[node["name"]].add(node["id"])
                self.class_bases_global[node["id"]] = node.get("bases", [])

    # ---- resolve one call into 0..n edges --------------------------------
    def resolve_call(self, an: ModuleAnalyzer, fid: str, call: ast.Call):
        fn = call.func
        line = call.lineno
        site = f"{an.rel}:{line}"

        if isinstance(fn, ast.Name):
            return self._resolve_name_call(an, fid, fn.id, site)
        if isinstance(fn, ast.Attribute):
            return self._resolve_attr_call(an, fid, fn, site)
        # call on a call result, subscript, lambda -> dynamic, no clear target
        if isinstance(fn, (ast.Call, ast.Subscript)):
            return [self._edge(fid, "<dynamic:computed-callee>", site,
                               resolution="dynamic", kind="dispatch",
                               note="callee computed at runtime (getattr()()/d[k]())")]
        return []

    def _resolve_name_call(self, an, fid, name, site):
        if name in _BUILTIN_NAMES:
            return []
        # same-module function?
        cand = f"{an.module}.{name}"
        if cand in self.node_ids:
            return [self._edge(fid, cand, site, resolution="static", kind="call")]
        # imported symbol?
        if name in an.import_map and not an.import_is_module.get(name, False):
            target = an.import_map[name]
            if target in self.node_ids:
                kind = "construct" if target in self._all_class_ids() else "call"
                return [self._edge(fid, target, site, resolution="static", kind=kind)]
            # re-export chain: follow the alias to the defining node
            resolved = self._follow_reexport(target)
            if resolved:
                kind = "construct" if resolved in self._all_class_ids() else "call"
                return [self._edge(fid, resolved, site, resolution="static",
                                   kind=kind, note="re-export resolved")]
            # imported but target outside scope (external) -> drop
            return []
        # bare class constructor in-module?
        cls_cand = f"{an.module}.{name}"
        if name in an.class_bases or cls_cand in self.class_bases_global:
            return [self._edge(fid, cls_cand, site, resolution="static",
                               kind="construct")]
        # short-name fan-out (could be a class imported via *, etc.)
        if name in self.short_class:
            ids = sorted(self.short_class[name])
            return [self._edge(fid, ids[0], site, resolution="dynamic",
                               kind="construct", candidates=ids,
                               note="class resolved by short name")]
        if name in self.short_func and len(self.short_func[name]) == 1:
            tid = next(iter(self.short_func[name]))
            return [self._edge(fid, tid, site, resolution="dynamic", kind="call",
                               candidates=[tid], note="fn resolved by short name")]
        return []

    def _follow_reexport(self, target: str, _depth: int = 0) -> str | None:
        """Resolve a re-exported symbol to its defining node (bounded depth)."""
        if target in self.node_ids:
            return target
        if _depth >= 5 or "." not in target:
            return None
        mod, _, sym = target.rpartition(".")
        imp = self.module_imports.get(mod)
        if imp and sym in imp and not self.module_is_module.get(mod, {}).get(sym, False):
            nxt = imp[sym]
            if nxt != target:
                return self._follow_reexport(nxt, _depth + 1)
        return None

    def _resolve_attr_call(self, an, fid, fn: ast.Attribute, site):
        recv = fn.value
        meth = fn.attr
        # self.method(...) / cls.method(...)
        if isinstance(recv, ast.Name) and recv.id in ("self", "cls"):
            tid = self._resolve_self_method(an, fid, meth)
            if tid:
                return [self._edge(fid, tid, site, resolution="static",
                                   kind="call")]
            # maybe inherited from an external/unknown base
            return [self._edge(fid, f"<self>.{meth}", site, resolution="dynamic",
                               kind="call", note="self-method not found in class/bases (inherited?)")] if self._meth_known(meth) else []
        # module_alias.func(...)
        if isinstance(recv, ast.Name) and recv.id in an.import_map \
                and an.import_is_module.get(recv.id, False):
            target = f"{an.import_map[recv.id]}.{meth}"
            if target in self.node_ids:
                return [self._edge(fid, target, site, resolution="static",
                                   kind="call")]
        # from-imported module symbol then .attr
        if isinstance(recv, ast.Name) and recv.id in an.import_map \
                and not an.import_is_module.get(recv.id, False):
            target = f"{an.import_map[recv.id]}.{meth}"
            if target in self.node_ids:
                return [self._edge(fid, target, site, resolution="static",
                                   kind="call")]
        # known dynamic receiver (provider/engine/store/registry...) -> dispatch
        recv_name = recv.id if isinstance(recv, ast.Name) else None
        if recv_name in _DYNAMIC_RECEIVERS or (recv_name and recv_name.endswith(("_registry", "_rule", "_plan", "_provider", "_engine"))):
            cands = sorted(self.short_method.get(meth, set()))
            return [self._edge(fid, cands[0] if cands else f"<dispatch>.{meth}",
                               site, resolution="dynamic", kind="dispatch",
                               candidates=cands or None,
                               note=f"runtime dispatch on '{recv_name}'.{meth}()")]
        # generic attribute call: resolve by unique method short-name
        if self._meth_known(meth):
            cands = sorted(self.short_method.get(meth, set()))
            if len(cands) == 1:
                return [self._edge(fid, cands[0], site, resolution="dynamic",
                                   kind="call", candidates=cands,
                                   note="method resolved by unique short name")]
            if len(cands) > 1:
                return [self._edge(fid, cands[0], site, resolution="dynamic",
                                   kind="call", candidates=cands,
                                   note="method ambiguous by short name")]
        return []

    def _resolve_self_method(self, an, fid, meth):
        # current class id = fid minus the trailing .method
        parts = fid.split(".")
        cls_id = ".".join(parts[:-1])
        if meth in self.class_methods.get(cls_id, set()):
            return f"{cls_id}.{meth}"
        # walk bases
        for base in self.class_bases_global.get(cls_id, []):
            bid = self._resolve_base_id(an, base)
            if bid and meth in self.class_methods.get(bid, set()):
                return f"{bid}.{meth}"
        return None

    def _resolve_base_id(self, an, base_name):
        short = base_name.split(".")[-1]
        if short in self.short_class:
            ids = self.short_class[short]
            if len(ids) == 1:
                return next(iter(ids))
        if base_name in an.import_map:
            t = an.import_map[base_name]
            if t in self.node_ids:
                return t
        return None

    def _meth_known(self, meth):
        return meth in self.short_method and meth not in _BUILTIN_NAMES

    def _all_class_ids(self):
        if not hasattr(self, "_cls_ids_cache"):
            self._cls_ids_cache = set()
            for ids in self.short_class.values():
                self._cls_ids_cache |= ids
        return self._cls_ids_cache

    @staticmethod
    def _edge(frm, to, site, resolution, kind, candidates=None, note=None):
        e = {"from": frm, "to": to, "site": site,
             "resolution": resolution, "kind": kind}
        if candidates:
            e["candidates"] = candidates
        if note:
            e["note"] = note
        return e

    # ---- resolve inheritance base ids ------------------------------------
    def resolve_inheritance(self):
        out = []
        for an in self.analyzers:
            for e in an.inheritance:
                bid = self._resolve_base_id(an, e["base"])
                out.append({"from": e["from"], "base": e["base"],
                            "to": bid, "resolution": "static" if bid else "external"})
        return out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

_META = {
    "schema_version": "2.0",
    "builder": "ast_build.py (code-introspecting; regenerates from source)",
    "ported_from": "kgspin-core docs/architecture/pipeline-dataflow-graph/ast_build.py",
    "node_id_convention": "module.Class.func (full dotted module under kgspin_loom)",
    "source_root": "src/kgspin_loom/{engine,stitch,snapping,join_strategies,build}/ "
                   "+ corroboration.py + storage/views.py + provenance/{stitch_provenance,contract}.py",
    "scope": "the loom stitch -> assemble -> resolve_view -> snap/corroborate -> world-graph pipeline",
    "determinism": "stdlib ast+json only; sorted output; re-run == identical.",
}

# Output-sink classifier: a node that contributes to relationships / entities / nodes.
_REL_SINK_HINTS = ("relationship", "_rel", "stitch", "edge", "predicate",
                   "offers", "two_hop", "bridge", "path", "join")
_ENT_SINK_HINTS = ("entity", "entities", "node", "canonical", "master",
                   "snap", "resolve", "corroborat", "dedup", "merge")


def _sink_kinds(node_id: str) -> set[str]:
    nid = node_id.lower()
    out = set()
    if any(h in nid for h in _REL_SINK_HINTS):
        out.add("relationships")
    if any(h in nid for h in _ENT_SINK_HINTS):
        out.add("entities")
    return out


def _adjacency(edges):
    adj = defaultdict(set)
    for e in edges:
        adj[e["from"]].add(e["to"])
        for c in e.get("candidates", []) or []:
            adj[e["from"]].add(c)
    return adj


def _reachable(entry, adj, node_ids):
    seen = set()
    stack = [entry]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for nxt in adj.get(cur, ()):  # noqa
            if nxt not in seen:
                stack.append(nxt)
    return seen & node_ids


def compute_pathways(nodes, edges, node_ids):
    adj = _adjacency(edges)
    edge_index = defaultdict(list)
    for e in edges:
        edge_index[e["from"]].append(e)
    per = {}
    reach_sets = {}
    for pname, entry in sorted(PIPELINE_ENTRIES.items()):
        if entry not in node_ids:
            per[pname] = {"entry": entry, "error": "entry-not-found"}
            continue
        reach = _reachable(entry, adj, node_ids)
        reach_sets[pname] = reach
        live = dyn = 0
        seams = set()
        for nid in reach:
            for e in edge_index.get(nid, ()):
                if e["to"] in reach or any(c in reach for c in e.get("candidates", []) or []):
                    if e["resolution"] == "static":
                        live += 1
                    else:
                        dyn += 1
                        seams.add(f"{e['from'].split('.')[-1]}->{e['to'].split('.')[-1]}")
        per[pname] = {
            "entry": entry,
            "reachable_nodes": len(reach),
            "live_edges": live,
            "dynamic_unresolved_edges": dyn,
            "dynamic_seams_sample": sorted(seams)[:40],
        }
    # cross-pipeline diff
    all_sets = list(reach_sets.values())
    shared = set.intersection(*all_sets) if all_sets else set()
    union = set.union(*all_sets) if all_sets else set()
    unique = {p: sorted(reach_sets[p] - set.union(
        *[s for q, s in reach_sets.items() if q != p]) if len(reach_sets) > 1 else reach_sets[p])
        for p in reach_sets}
    cross = {
        "shared_by_all_entries": len(shared),
        "union_all_entries": len(union),
        "per_entry_unique_counts": {p: len(u) for p, u in unique.items()},
        "n_entries_resolved": len(reach_sets),
    }
    return per, cross, reach_sets


def compute_gate_nodes(gate_tags, reach_sets):
    out = []
    for fid, info in sorted(gate_tags.items()):
        in_pipes = sorted(p for p, s in reach_sets.items() if fid in s)
        out.append({
            "node": fid,
            "kinds": info["kinds"],
            "evidence": info["evidence"],
            "reachable_in_pipelines": in_pipes,
            "on_live_path": bool(in_pipes),
        })
    return out


def compute_reachability(config_sites, edges, node_ids, reach_sets):
    adj = _adjacency(edges)
    # field -> set of read-site node ids
    field_sites = defaultdict(set)
    for s in config_sites:
        field_sites[s["field"]].add(s["node"])
    out = []
    for field in sorted(field_sites):
        sites = field_sites[field]
        per_pipe = {}
        any_reachable = False
        for pname, reach in sorted(reach_sets.items()):
            live_sites = sites & reach
            if not live_sites:
                per_pipe[pname] = {"reachable": False, "outputs": []}
                continue
            any_reachable = True
            outputs = set()
            seen = set()
            stack = list(live_sites)
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                outputs |= _sink_kinds(cur)
                for nxt in adj.get(cur, ()):  # noqa
                    if nxt in reach and nxt not in seen:
                        stack.append(nxt)
            per_pipe[pname] = {"reachable": True,
                               "outputs": sorted(outputs) or ["consumed-no-clear-sink"],
                               "live_sites": sorted(live_sites)}
        reach_pipes = [p for p, v in per_pipe.items() if v["reachable"]]
        if not any_reachable:
            dead = "STRUCTURAL_DEAD"
        elif len(reach_pipes) == len(reach_sets):
            dead = "REACHABLE"
        else:
            dead = "PIPELINE_GATED"
        out.append({
            "field": field,
            "dead_class": dead,
            "reachable_in_pipelines": sorted(reach_pipes),
            "n_read_sites": len(sites),
            "per_pipeline": per_pipe,
        })
    return out


def build(out_dir: Path) -> dict:
    mods = discover_modules()
    gb = GraphBuilder()
    parsed = []
    for module, path in mods:
        try:
            src = path.read_text(encoding="utf-8")
            an = ModuleAnalyzer(module, path, src)
            an.collect_imports()
            an.collect()
            parsed.append(an)
            gb.add(an)
        except SyntaxError as exc:
            print(f"[WARN] skip {path}: {exc}", file=sys.stderr)

    # resolve edges
    edges: list[dict] = []
    for an in parsed:
        for fid, call in an.raw_calls:
            edges.extend(gb.resolve_call(an, fid, call))
    # dedup edges by (from,to,resolution,kind)
    seen = {}
    for e in edges:
        key = (e["from"], e["to"], e["resolution"], e["kind"])
        if key in seen:
            seen[key]["count"] = seen[key].get("count", 1) + 1
        else:
            e["count"] = 1
            seen[key] = e
    edges = sorted(seen.values(), key=lambda e: (e["from"], e["to"], e["kind"]))

    nodes = sorted((n for an in parsed for n in an.nodes), key=lambda n: n["id"])
    inheritance = sorted(gb.resolve_inheritance(),
                         key=lambda e: (e["from"], e["base"]))
    imports = sorted((i for an in parsed for i in an.imports),
                     key=lambda i: (i["from_module"], i["to"]))
    config_sites = sorted((s for an in parsed for s in an.config_sites),
                          key=lambda s: (s["field"], s["node"], s["site"]))

    out_dir.mkdir(parents=True, exist_ok=True)

    def dump(name, payload):
        (out_dir / name).write_text(
            json.dumps(payload, indent=2, sort_keys=False) + "\n",
            encoding="utf-8")

    counts = {
        "modules": sum(1 for n in nodes if n["kind"] == "module"),
        "classes": sum(1 for n in nodes if n["kind"] == "class"),
        "functions": sum(1 for n in nodes if n["kind"] == "function"),
        "methods": sum(1 for n in nodes if n["kind"] == "method"),
        "nested": sum(1 for n in nodes if n["kind"] == "nested_function"),
    }
    static_edges = sum(1 for e in edges if e["resolution"] == "static")
    dyn_edges = sum(1 for e in edges if e["resolution"] == "dynamic")

    dump("nodes.json", {"_meta": _META, "count": len(nodes),
                        "by_kind": counts, "nodes": nodes})
    dump("call_edges.json", {"_meta": _META, "count": len(edges),
                             "static": static_edges, "dynamic": dyn_edges,
                             "edges": edges})
    dump("inheritance.json", {"_meta": _META, "count": len(inheritance),
                              "edges": inheritance})
    dump("imports.json", {"_meta": _META, "count": len(imports),
                          "edges": imports})
    dump("config_field_sites.json", {"_meta": _META, "count": len(config_sites),
                                      "distinct_fields": sorted({s["field"] for s in config_sites}),
                                      "sites": config_sites})

    # ---- derived static passes -------------------------------------------
    node_ids = {n["id"] for n in nodes}
    pathways, cross, reach_sets = compute_pathways(nodes, edges, node_ids)
    gate_tags = {}
    for an in parsed:
        gate_tags.update(an.gate_tags)
    gate_nodes = compute_gate_nodes(gate_tags, reach_sets)
    reachability = compute_reachability(config_sites, edges, node_ids, reach_sets)

    dump("pipeline_pathways.json", {
        "_meta": _META, "pipelines": pathways, "cross_pipeline": cross,
        "note": "Reachable subgraph per entry over static+dynamic-candidate "
                "call edges. Static skeleton — dynamic dispatch may prune some "
                "edges at runtime (see dynamic_trace_reconciliation.md).",
    })
    dump("gate_nodes.json", {
        "_meta": _META, "count": len(gate_nodes),
        "kinds_legend": ["GATE", "THRESHOLD", "EARLY_RETURN", "AGGREGATION",
                         "LLM", "SELF_REF"],
        "gate_nodes": gate_nodes,
    })
    dump("reachability.json", {
        "_meta": _META, "count": len(reachability),
        "dead_class_legend": {
            "STRUCTURAL_DEAD": "no read-site reachable from any pipeline entry",
            "REACHABLE": "read on the live path of all resolved pipeline entries",
            "PIPELINE_GATED": "read on some entries' live paths, not others",
        },
        "reachability": reachability,
    })

    summary = {
        "nodes": len(nodes), "node_kinds": counts,
        "call_edges": len(edges), "static_edges": static_edges,
        "dynamic_edges": dyn_edges, "inheritance_edges": len(inheritance),
        "import_edges": len(imports), "config_field_sites": len(config_sites),
        "distinct_config_fields": len({s["field"] for s in config_sites}),
        "gate_nodes": len(gate_nodes),
        "pipeline_entries_resolved": cross.get("n_entries_resolved"),
        "pipeline_reachable_nodes": {p: v.get("reachable_nodes")
                                     for p, v in pathways.items()},
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "graph"),
                    help="output dir (default: <this dir>/graph)")
    ap.add_argument("--json", action="store_true", help="print summary as JSON")
    args = ap.parse_args()
    summary = build(Path(args.out))
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("ast_build.py — code-derived AST graph (loom)")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
