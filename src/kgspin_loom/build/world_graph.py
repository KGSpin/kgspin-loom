"""World-graph build + bounded serialization.

Ported from an internal prototype without behaviour change. The
join itself is loom's stitcher (:mod:`kgspin_loom.stitch`); this module
is the I/O + assembly around it. The key refactor for loom: World assembly is
extracted into :func:`assemble_world`, which takes a list of *source dicts* —
so the SAME assembly runs over corpus JSON (:func:`build_world_from_corpus`) and
over SurrealDB rows (``kgspin_loom.build.builder.world_from_surreal``). That
shared seam is what makes the stitcher-parity baseline a delta = 0.

Scope (self-contained): the ``edge_list`` and ``collapsed_triples`` corpus
formats. Which two lenses are stitched together is **not named in this module** —
it arrives as data (the ``stitch_pair`` argument, supplied by the caller / the
corpus manifest / a join-spec). Loom names no domain: the
engine stitches whatever ``(left, right)`` lens pair it is told to. Unrecognized
corpus formats are skipped with a log line (the stochastic ``graph-v0`` extras
and a live ``news`` lens are examples of formats this path does not load).
"""

from __future__ import annotations

import glob
import hashlib
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from kgspin_interface.graph_store import CorroborationStatus

from kgspin_loom.build.extract_document import source_from_extract_document
from kgspin_loom.relation_direction import (
    UNDIRECTED,
    canonical_endpoints,
    carry_direction,
    is_undirected,
)
from kgspin_loom.removed_names import REMOVED_BY
from kgspin_loom.stitch.naive_join import (
    Graph,
    JoinGuard,
    JoinPolicy,
    StitchSpec,
    canonical_predicate,
    join_statistics,
    key_normalize,
    near_misses,
    normalize_surface,
    stitch_two_hop,
)

logger = logging.getLogger("kgspin_loom.build.world_graph")

# Trust dial semantics: deterministic + curated form the verified backbone;
# stochastic (LLM-extracted) edges are what the dial filters out.
VERIFIED_CLASSES = frozenset({"deterministic", "curated"})
VALID_TRUST = ("all", "verified")
_MAX_HOPS = 3
# OOM guard: the per-hop frontier candidate buffer is hard-capped
# BEFORE any in-memory sort, so a pathologically dense node can never balloon the
# heap even when ``node_cap`` is large. A frontier wider than this is truncated
# (and the payload is flagged ``truncated``) rather than fully materialized.
_FRONTIER_HARD_LIMIT = 50_000
# Class rank for the deterministic frontier sort: the verified backbone outranks
# stochastic edges, so a capped frontier is biased toward high-trust nodes (a
# disclosed, acceptable stratification).
_CLASS_RANK = {"deterministic": 2, "curated": 2, "stochastic": 0}


def _edge_id(domain: str, source_id: str, skey: str, pred: str, okey: str) -> str:
    raw = "|".join((domain, source_id, skey, pred, okey))
    return "e" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def node_id(entity_type: str, surface: str) -> str:
    return f"{entity_type.strip().upper()}|{normalize_surface(surface)}"


def corroboration_status_for_class(extraction_class: str) -> str:
    """Map an extraction class to the ``corroboration_status`` ladder.

    The verified backbone (deterministic + curated, :data:`VERIFIED_CLASSES`) is
    born ``authoritative``; everything else (LLM-asserted / stochastic) is
    ``uncorroborated`` until a snapping gate corroborates its identity.
    Wire values are the interface
    :class:`~kgspin_interface.graph_store.CorroborationStatus` ladder, replacing the
    old conflated ``verification_status`` vocabulary (``verified`` →
    ``authoritative``, ``unverified`` → ``uncorroborated``).
    """
    return str(
        CorroborationStatus.AUTHORITATIVE
        if extraction_class in VERIFIED_CLASSES
        else CorroborationStatus.UNCORROBORATED
    )


# ---------------------------------------------------------------------------
# Partition axis
# ---------------------------------------------------------------------------
#
# The cross-source frequency guard groups the left lens by the source's OWNER —
# the party whose documents an assertion came from. That axis used to be welded
# to one domain's own word for it, in the source dict, the node metadata and the
# physical column. It is now the generic "partition" axis; which
# PHYSICAL column carries it is caller-injected data (:class:`PartitionSpec`,
# the MasterTableSpec pattern), and loom's default is no partition axis at all.

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class PartitionSpec:
    """Which physical column carries the partition (source-owner) axis.

    ``column`` is the deployment's own column name — loom ships none. It is
    put into queries as an identifier (an identifier cannot be bound as a
    parameter), so it must be a bare one: letters, digits and ``_``, not
    starting with a digit.
    ``payload_key`` names the field the source
    dict / node metadata carries it under; it defaults to the generic
    ``partition`` and should normally be left alone.
    """

    column: str
    payload_key: str = "partition"

    def __post_init__(self) -> None:
        if not str(self.column).strip():
            raise ValueError("PartitionSpec.column must name a physical column")
        if not _IDENTIFIER_RE.fullmatch(str(self.column)):
            raise ValueError(f"PartitionSpec.column is not a valid column identifier: {self.column!r}")


def partition_of(src: Mapping, default: str = "") -> str:
    """The source dict's partition value under the canonical ``partition`` key.

    The pre-rename, domain-flavored spelling was removed: a
    source dict still carrying it simply has no partition here and takes
    ``default``, which for corpus assembly is the source's own id — the
    documented "no partition axis" degradation, never a silent domain read.
    """
    return str(src.get("partition") or default)


# ---------------------------------------------------------------------------
# Source loaders — each yields a "source dict":
#   {lens, source_id, partition, extraction_class, extraction_method,
#    entities, relationships, records}
# where records carry provenance the join layer ignores but the canvas needs.
# ---------------------------------------------------------------------------

def _pick_type(types_by_surface: dict[str, list[str]], surface: str) -> str:
    types = types_by_surface.get(normalize_surface(surface))
    return sorted(set(types))[0] if types else "UNKNOWN"


def source_from_edge_list(data: dict, src: dict) -> dict:
    """An entity/relationship edge-list graph → a source dict (behavior-preserving).

    The lens this source belongs to is **data**: it is read from ``src["lens"]``
    (the manifest groups its sources under a lens key), never named in code.
    """
    entities = [
        {"text": e.get("text", ""), "entity_type": e.get("entity_type", "UNKNOWN")}
        for e in data.get("entities", [])
    ]
    relationships = [
        carry_direction({
            "subject": r.get("subject", ""),
            "predicate": r.get("predicate", ""),
            "object": r.get("object", ""),
        }, r)
        for r in data.get("relationships", [])
    ]
    types_by_surface: dict[str, list[str]] = {}
    for e in entities:
        types_by_surface.setdefault(normalize_surface(e["text"]), []).append(
            e["entity_type"].strip().upper()
        )
    records = []
    for r in relationships:
        records.append(carry_direction({
            "subject": r["subject"],
            "subject_type": _pick_type(types_by_surface, r["subject"]),
            "predicate": r["predicate"],
            "object": r["object"],
            "object_type": _pick_type(types_by_surface, r["object"]),
            "confidence": None,
            "evidence_text": "",
            "doc_id": src.get("doc_id", ""),
            "doc_path": src.get("doc_path", ""),
        }, r))
    return {
        "lens": src.get("lens", ""),
        "source_id": src.get("id", ""),
        "partition": partition_of(src, src.get("id", "")),
        "extraction_class": src.get("extraction_class", "deterministic"),
        "extraction_method": src.get("extraction_method", ""),
        "entities": entities,
        "relationships": relationships,
        "records": records,
    }


def source_from_collapsed_triples(data: dict, src: dict) -> dict:
    """A collapsed-triples (``mvp_collapsed_triples``) graph → a source dict.

    The lens is **data** (``src["lens"]``), never named in code (see
    :func:`source_from_edge_list`). The per-record identity field is also
    DATA: the source config names it via
    ``record_id_field`` (e.g. a registry id column) and an optional
    ``title_field``; loom hard-codes neither. The ``doc_path_template``
    placeholder is the record-id field's own name (``{<record_id_field>}``).
    """
    rid_field = src.get("record_id_field", "")
    rid = str(data.get(rid_field) or "") if rid_field else ""
    title_field = src.get("title_field", "")
    title = (data.get(title_field) if title_field else None) or rid
    # The doc-path layout is data (the manifest's ``doc_path_template``), not a
    # hard-coded corpus prefix in code — loom names no domain directory.
    template = src.get("doc_path_template", "")
    doc_path = template.format(**{rid_field: rid}) if (template and rid) else ""
    entities, relationships, records = [], [], []
    for t in data.get("mvp_collapsed_triples", []):
        entities.append({"text": t["subject_text"], "entity_type": t["subject_type"]})
        entities.append({"text": t["object_text"], "entity_type": t["object_type"]})
        relationships.append(carry_direction({
            "subject": t["subject_text"], "predicate": t["predicate"], "object": t["object_text"],
        }, t))
        records.append(carry_direction({
            "subject": t["subject_text"],
            "subject_type": t["subject_type"],
            "predicate": t["predicate"],
            "object": t["object_text"],
            "object_type": t["object_type"],
            "confidence": t.get("confidence"),
            "evidence_text": "",
            "doc_id": f"{rid} — {title}" if rid else title,
            "doc_path": doc_path,
        }, t))
    return {
        "lens": src.get("lens", ""),
        "source_id": src.get("id", rid),
        "partition": "",
        "extraction_class": src.get("extraction_class", "curated"),
        "extraction_method": src.get("extraction_method", ""),
        "entities": entities,
        "relationships": relationships,
        "records": records,
        # the record-level source metadata travels for the loader's VARIANT stamp
        "record_metadata": data.get("metadata") or {},
        "record_id": rid,
        "record_id_field": rid_field,
    }


#: The built-in format dispatch map — data, keyed by file shape. A caller with
#: another shape passes its own ``{format_name: callable}`` map instead
#: (``build_world_from_corpus(format_loaders=...)`` /
#: ``load_corpus(format_loaders=...)``); loom special-cases no format name.
FORMAT_LOADERS = {
    "edge_list": source_from_edge_list,
    "collapsed_triples": source_from_collapsed_triples,
    "extract_document": source_from_extract_document,
}
# Any corpus format without a registered loader is skipped with a log line
# (the manifest may legitimately reference formats this path does not load —
# e.g. stochastic graph extras or a live lens). The set of loadable formats is
# data (the registry above), so no format/lens name is special-cased in code.


def resolve_format_loader(fmt: str, loaders: Mapping | None = None):
    """The loader registered for a manifest FORMAT, or ``None``.

    Lookup is a plain registry read — the pre-rename format names (one a tool
    name, one a domain name) were removed. ``None`` means "this
    path does not load that shape", which the caller may legitimately skip; the
    loud failure for a manifest whose formats ALL went unrecognized is raised by
    :func:`build_world_from_corpus`, where the canonical names can be listed.
    """
    registry = FORMAT_LOADERS if loaders is None else loaders
    return registry.get(fmt)


# Backwards-compatible module-private alias (in-repo callers use FORMAT_LOADERS).
_FORMAT_LOADERS = FORMAT_LOADERS


# ---------------------------------------------------------------------------
# World assembly (the shared seam: corpus JSON and SurrealDB both feed this)
# ---------------------------------------------------------------------------

class World:
    """The joined world graph: union nodes/edges + stitch artifacts."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        self.edges: dict[str, dict] = {}
        self.adjacency: dict[str, set[str]] = {}
        self.domain_graphs: dict[str, Graph] = {}
        self.stitched_paths: list = []
        self.near_misses: list = []
        self.join_stats = None
        self.generic_exclusions: list[dict] = []
        self.blocked_merges: list[dict] = []
        self.caps: dict = {"default_hops": 2, "max_nodes": 500}
        self.roadmap_lenses: list[str] = []
        self.join_guard: JoinGuard | None = None
        self.lens_sources: dict[str, list[dict]] = {}
        # The caller-injected stitch vocabulary:
        # bridge/seed/target types, hop predicates, predicate-equivalence map.
        # None → no stitch, identity predicate canonicalization, no partition
        # counting (loom names no domain vocabulary of its own).
        self.stitch_spec: StitchSpec | None = None
        self.predicate_mapping: dict = {}

    def set_stitch_spec(self, spec: StitchSpec | None) -> None:
        """Install the injected stitch vocabulary BEFORE edge records are added
        (predicate canonicalization + partition counting read it)."""
        self.stitch_spec = spec
        self.predicate_mapping = dict(spec.predicate_mapping) if spec else {}

    def _touch_node(self, entity_type: str, surface: str, domain: str) -> str:
        nid = node_id(entity_type, surface)
        node = self.nodes.get(nid)
        if node is None:
            # master_type / corroboration_status are the schema-declared metadata
            # whitelist (corroboration_status was renamed from the old
            # verification_status). Default None; populated
            # from the authoritative entity rows via set_node_metadata so the
            # serialized payload carries them as first-class fields, not a
            # side-channel. canonical_id / merge_lineage are the node-schema
            # fields the entity-resolution pass (kgspin_loom.build.entity_resolution)
            # populates when it folds duplicate surfaces onto one canonical master.
            # Default null / [] for an un-canonicalized node so the schema is uniform
            # and the serialized payload always carries them (auditable + reversible).
            node = {"id": nid, "label": surface.strip(), "node_type": entity_type.strip().upper(),
                    "domains": set(), "master_type": None, "corroboration_status": None,
                    "canonical_id": None, "merge_lineage": []}
            self.nodes[nid] = node
        node["domains"].add(domain)
        if len(surface.strip()) > len(node["label"]):
            node["label"] = surface.strip()
        return nid

    def set_node_metadata(self, entity_type: str, surface: str, *,
                          master_type: str | None = None,
                          corroboration_status: str | None = None) -> bool:
        """Stamp the schema-declared metadata whitelist onto a node.

        Sources the values from the authoritative ``entity`` rows (the
        ``master_type`` / ``corroboration_status`` columns; corroboration_status was
        renamed from verification_status). Only overwrites a field
        when a non-null value is supplied, so a later authoritative row cannot blank
        an earlier one. Returns True if the node exists.
        """
        nid = node_id(entity_type, surface)
        node = self.nodes.get(nid)
        if node is None:
            return False
        if master_type is not None:
            node["master_type"] = master_type
        if corroboration_status is not None:
            node["corroboration_status"] = corroboration_status
        return True

    def add_edge_record(self, domain: str, source_id: str, extraction_class: str,
                        method: str, rec: dict, partition: str = "") -> None:
        snid = self._touch_node(rec["subject_type"], rec["subject"], domain)
        onid = self._touch_node(rec["object_type"], rec["object"], domain)
        if partition:
            # Partition counting applies to the stitch spec's SEED type — the
            # entity type that carries per-partition provenance. No spec → no
            # counting (the type was a hard-coded domain literal pre-R2).
            seed_type = self.stitch_spec.seed_type if self.stitch_spec else None
            for nid in (snid, onid):
                node = self.nodes[nid]
                if seed_type is not None and node["node_type"] == seed_type:
                    counts = node.setdefault("partition_counts", {})
                    counts[partition] = counts.get(partition, 0) + 1
        if snid == onid:
            return
        pred = canonical_predicate(rec["predicate"], self.predicate_mapping)
        # An UNDIRECTED edge is one fact on its canonical (lo, hi)
        # pair — both proposal orders land on ONE edge id, never a second row. A
        # record with no ``direction`` is directed and keeps its order (byte-identical).
        undirected = is_undirected(rec)
        if undirected:
            snid, onid, _ = canonical_endpoints(rec, snid, onid,
                                                rec["subject"], rec["object"])
        eid = _edge_id(domain, source_id, snid, pred, onid)
        edge = self.edges.get(eid)
        if edge is None:
            edge = {
                "id": eid, "from": snid, "to": onid, "predicate": pred,
                "predicate_raw": rec["predicate"], "domain": domain, "source_id": source_id,
                "extraction_class": extraction_class, "extraction_method": method,
                "confidence": rec.get("confidence"),
                "calibrated": False if extraction_class == "stochastic" else None,
                # schema-declared metadata whitelist on edges.
                # An edge is a relationship, not a registered master, so
                # master_type is null unless the row carries one. corroboration_
                # status (the denormalized edge projection)
                # follows the row when present, else derives from the extraction
                # class (deterministic/curated = born-authoritative backbone).
                "master_type": rec.get("master_type"),
                "corroboration_status": (
                    rec.get("corroboration_status")
                    or corroboration_status_for_class(extraction_class)
                ),
                "doc_refs": [],
            }
            if undirected:
                edge["direction"] = UNDIRECTED
            self.edges[eid] = edge
            self.adjacency.setdefault(snid, set()).add(eid)
            self.adjacency.setdefault(onid, set()).add(eid)
        # a record that names no document came from its source: the source id is the document it names
        ref = {
            "doc_id": rec.get("doc_id") or source_id, "doc_path": rec.get("doc_path", ""),
            "evidence_text": rec.get("evidence_text", ""),
        }
        # what else the record says about this stating sentence (spans, dates, fields, formations): kept as given
        if rec.get("assertion"):
            ref["assertion"] = dict(rec["assertion"])
        if ref not in edge["doc_refs"]:
            edge["doc_refs"].append(ref)


def assemble_world(sources: list[dict], *, gazetteer_surfaces: frozenset[str] | None = None,
                   caps: dict | None = None,
                   stitch_pair: tuple[str, str] | None = None,
                   stitch_spec: StitchSpec | None = None) -> World:
    """Build the joined World from source dicts — the shared assembly seam.

    Both :func:`build_world_from_corpus` (JSON) and the SurrealDB path produce
    the same ``sources`` shape and call this, so the two routes yield identical
    Worlds (the parity baseline): per-lens union, per-PARTITION graphs for
    the cross-partition frequency guard (K=1), earned-evidence + frequency join
    guards, stitch, near-misses.

    **Which lenses are stitched is data, not code**. ``stitch_pair``
    is the ``(left, right)`` lens pair to two-hop-stitch — supplied by the caller
    (corpus manifest / join-spec / application). When it is ``None`` no stitch runs
    (loom never guesses a domain): the per-lens unions are still assembled, but
    ``stitched_paths`` / ``near_misses`` / ``join_guard`` stay empty. The
    per-partition frequency sources are grouped from the sources of the **left**
    lens of that pair — again data-driven, never a hard-coded lens name.

    **The stitch VOCABULARY is also data**: a
    ``stitch_pair`` REQUIRES a ``stitch_spec`` naming the bridge/seed/target
    types and hop predicates — loom ships no domain default, so a pair without
    a spec fails loud rather than silently stitching nothing.
    """
    world = World()
    if caps:
        world.caps = dict(caps)
    if stitch_pair is not None and stitch_spec is None:
        raise ValueError(
            "assemble_world: stitch_pair requires a stitch_spec (bridge/seed/"
            "target types + hop predicates) — loom ships no domain vocabulary"
            "; inject it, e.g. via the corpus "
            "manifest's stitch_spec or StitchSpec(...)"
        )
    world.set_stitch_spec(stitch_spec)
    left_lens = stitch_pair[0] if stitch_pair else None

    per_domain: dict[str, tuple[list, list]] = {}
    per_partition_left: dict[str, tuple[list, list]] = {}

    for src in sources:
        lens = src["lens"]
        ents_all, rels_all = per_domain.setdefault(lens, ([], []))
        ents_all.extend(src.get("entities", []))
        rels_all.extend(src.get("relationships", []))
        world.lens_sources.setdefault(lens, []).append({
            "id": src.get("source_id", ""),
            "extraction_class": src.get("extraction_class", "deterministic"),
            "extraction_method": src.get("extraction_method", ""),
            "partition": partition_of(src),
        })
        if left_lens is not None and lens == left_lens:
            partition = partition_of(src) or src.get("source_id", "")
            ie, ir = per_partition_left.setdefault(partition, ([], []))
            ie.extend(src.get("entities", []))
            ir.extend(src.get("relationships", []))
        for rec in src.get("records", []):
            world.add_edge_record(lens, src.get("source_id", ""),
                                  src.get("extraction_class", "deterministic"),
                                  src.get("extraction_method", ""), rec,
                                  partition=partition_of(src))

    for lens, (ents, rels) in per_domain.items():
        world.domain_graphs[lens] = Graph(domain=lens, entities=ents, relationships=rels)

    left = world.domain_graphs.get(stitch_pair[0]) if stitch_pair else None
    right = world.domain_graphs.get(stitch_pair[1]) if stitch_pair else None
    if left is not None and right is not None:
        if gazetteer_surfaces is None:
            gazetteer_surfaces = frozenset()
        partition_graphs = [
            Graph(domain=f"{left_lens}:{partition}", entities=ents, relationships=rels)
            for partition, (ents, rels) in sorted(per_partition_left.items())
        ]
        guard = JoinGuard.build(
            [left, right],
            policy=JoinPolicy(
                provenance_allowlist=gazetteer_surfaces,
                frequency_k=1,
                frequency_guard_types=stitch_spec.frequency_guard_types,
            ),
            frequency_sources=partition_graphs or None,
        )
        world.generic_exclusions = [
            {"surface": s, "count": n} for s, n in sorted(guard.generic_exclusions.items())
        ]
        world.stitched_paths = stitch_two_hop(
            left, right,
            bridge_type=stitch_spec.bridge_type,
            left_predicate=stitch_spec.left_predicate,
            right_predicate=stitch_spec.right_predicate,
            guard=guard,
            predicate_mapping=world.predicate_mapping,
        )
        left_for_near_miss = Graph(
            domain=left.domain,
            entities=[
                e for e in left.entities
                if not (e["entity_type"].strip().upper() == stitch_spec.bridge_type
                        and len(normalize_surface(e["text"])) < 4)
            ],
            relationships=left.relationships,
        )
        world.near_misses = near_misses(
            left_for_near_miss, right,
            bridge_type=stitch_spec.bridge_type,
            right_predicate=stitch_spec.right_predicate,
            predicate_mapping=world.predicate_mapping,
        )
        world.join_stats = join_statistics(left, right, guard=guard)
        world.blocked_merges = [
            {"type": etype, "surface": surface, "reason": reason}
            for etype, blocked in sorted(world.join_stats.blocked_merges.items())
            for surface, reason in blocked
        ]
        world.join_guard = guard
    return world


def build_world_from_corpus(root: Path | str, *, gazetteer_surfaces: frozenset[str] | None = None,
                            stitch_pair: tuple[str, str] | None = None,
                            stitch_spec: StitchSpec | None = None,
                            source_config: dict[str, dict] | None = None,
                            format_loaders: Mapping | None = None) -> World:
    """Read a world-graph manifest + files → source dicts → :func:`assemble_world`.

    The legacy/JSON route. The lens a source belongs to is taken from the manifest
    structure (its ``lenses`` key) and stamped onto each source dict — code names
    no lens. Formats without a registered loader are skipped with a log line.

    ``stitch_pair`` (the ``(left, right)`` lens pair to stitch) is **data the caller
    supplies**: the corpus owner / join-spec decides which lenses
    join; loom never guesses. When ``None`` no stitch runs. If the manifest itself
    declares a ``stitch`` pair, that is used as the default when the caller passes
    none — keeping the join declaration with the corpus data, not in loom code.

    ``stitch_spec`` is the injected stitch VOCABULARY;
    when the caller passes none, a manifest ``stitch_spec`` entry is parsed via
    :meth:`StitchSpec.from_dict` — data with the corpus, never a loom literal.

    ``source_config`` maps a source FORMAT to extra per-source config keys
    (e.g. ``{"collapsed_triples": {"record_id_field": ..., "title_field": ...}}``)
    merged over each matching manifest source entry — how a caller supplies
    loader parameters a generated, read-only manifest does not carry.

    ``format_loaders`` is the caller's own ``{format_name: callable}`` dispatch
    map; ``None`` uses loom's built-in shape-named
    registry :data:`FORMAT_LOADERS`.

    A manifest may legitimately declare formats this path does not load (a
    stochastic-graph extra, a live lens) — those sources are skipped with a log
    line. But a manifest whose sources ALL went unrecognized would assemble an
    EMPTY world and report success, so that case raises and names the formats
    the registry does know. That is the shape a manifest still written in the
    removed pre-rename format names has.
    """
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if stitch_pair is None and manifest.get("stitch"):
        s = manifest["stitch"]
        stitch_pair = (s[0], s[1])
    if stitch_spec is None and manifest.get("stitch_spec"):
        stitch_spec = StitchSpec.from_dict(manifest["stitch_spec"])
    overlays = source_config or {}
    sources: list[dict] = []
    declared = 0
    resolved = 0
    unresolved: set[str] = set()
    for lens, cfg in manifest.get("lenses", {}).items():
        for src in cfg.get("sources", []):
            declared += 1
            fmt = src.get("format", "")
            loader = resolve_format_loader(fmt, format_loaders)
            if loader is None:
                unresolved.add(fmt)
                logger.info("skipping source %s: no loader for format %r",
                            src.get("id"), fmt)
                continue
            resolved += 1
            overlay = overlays.get(fmt, {})
            src = {**src, **overlay, "lens": lens}
            for path in _resolve_source_paths(root, src):
                if not path.exists():
                    continue
                sources.append(loader(json.loads(path.read_text()), src))
    if declared and not resolved:
        known = FORMAT_LOADERS if format_loaders is None else format_loaders
        raise ValueError(
            f"corpus manifest at {root} declares {declared} source(s) but no "
            f"declared format resolved to a loader; manifest formats "
            f"{sorted(unresolved)}, known formats {sorted(known)} "
            f"— {REMOVED_BY}"
        )
    return assemble_world(sources, gazetteer_surfaces=gazetteer_surfaces,
                          caps=manifest.get("serialization_caps"),
                          stitch_pair=stitch_pair, stitch_spec=stitch_spec)


def _resolve_source_paths(root: Path, src: dict) -> list[Path]:
    if "path" in src:
        return [root / src["path"]]
    if "path_glob" in src:
        return sorted(Path(p) for p in glob.glob(str(root / src["path_glob"])))
    return []


# ---------------------------------------------------------------------------
# Bounded serialization (hop-capped, node-capped)
# ---------------------------------------------------------------------------

def _active_edges(world: World, lenses: set[str], trust: str) -> dict[str, dict]:
    out = {}
    for eid, e in world.edges.items():
        if e["domain"] not in lenses:
            continue
        if trust == "verified" and e["extraction_class"] not in VERIFIED_CLASSES:
            continue
        out[eid] = e
    return out


def _degree_order(world: World, active: dict[str, dict]) -> list[str]:
    deg: dict[str, int] = {}
    for e in active.values():
        deg[e["from"]] = deg.get(e["from"], 0) + 1
        deg[e["to"]] = deg.get(e["to"], 0) + 1
    return sorted(deg, key=lambda n: (-deg[n], n))


def _edge_sort_key(edge: dict) -> tuple[int, float]:
    """Deterministic-truncation priority for an edge (higher = kept first).

    A capped frontier must be selected by a DETERMINISTIC ranking —
    never DB/index return order — so the bounded subgraph is reproducible and free
    of selection bias. We rank by (verified-backbone class, extraction confidence);
    the node-id tiebreak in :func:`_bfs_bounded` makes ties total. Bias toward
    high-trust / high-confidence nodes is intentional and disclosed.
    """
    return (_CLASS_RANK.get(edge.get("extraction_class", ""), 1),
            float(edge.get("confidence") or 0.0))


def _bfs_bounded(world: World, active: dict[str, dict], seeds: list[str],
                 hops: int, max_nodes: int, *, node_cap: int | None = None) -> tuple[set[str], bool]:
    """BFS a bounded neighborhood out of ``seeds`` over the active edges.

    O(1) set-based ``seen`` (``served``). ``max_nodes`` is the global hard cap;
    ``node_cap`` (optional) is the **per-hop** frontier cap applied AFTER a
    deterministic sort (:func:`_edge_sort_key`, node-id tiebreak), so truncation is
    reproducible. The raw candidate buffer is hard-limited (:data:`_FRONTIER_HARD_LIMIT`)
    BEFORE the sort — the OOM guard for a pathologically dense node.
    """
    served: set[str] = set()
    truncated = False
    frontier: list[str] = []
    for nid in seeds:
        if nid not in world.nodes or nid in served:
            continue
        if len(served) >= max_nodes:
            truncated = True
            break
        served.add(nid)
        frontier.append(nid)
    for _ in range(hops):
        # gather candidate next-frontier nodes with their best (highest-priority)
        # incoming edge, deduped — the value is the sort key used for capping.
        candidates: dict[str, tuple[int, float]] = {}
        buffer_full = False
        for nid in frontier:
            for eid in sorted(world.adjacency.get(nid, ())):
                e = active.get(eid)
                if e is None:
                    continue
                key = _edge_sort_key(e)
                for other in (e["from"], e["to"]):
                    if other in served or other == nid:
                        continue
                    prev = candidates.get(other)
                    if prev is None or key > prev:
                        candidates[other] = key
                    if prev is None and len(candidates) >= _FRONTIER_HARD_LIMIT:
                        buffer_full = True  # OOM guard: stop buffering, flag truncation
                        break
                if buffer_full:
                    break
            if buffer_full:
                break
        if buffer_full:
            truncated = True
        # deterministic order: priority desc, then node id asc (total, reproducible)
        ordered = sorted(candidates, key=lambda n: (-candidates[n][0], -candidates[n][1], n))
        if node_cap is not None and len(ordered) > node_cap:
            ordered = ordered[:node_cap]
            truncated = True
        next_frontier: list[str] = []
        for other in ordered:
            if len(served) >= max_nodes:
                truncated = True
                break
            served.add(other)
            next_frontier.append(other)
        frontier = next_frontier
        if not frontier:
            break
    return served, truncated


def _stitched_seed_ids(world: World) -> list[str]:
    """Seed node ids for the stitched cross-domain paths.

    ``StitchedPath`` surfaces are FOLDED join keys
    (``key_normalize``) while world node ids are minted UNFOLDED
    (``node_id``/``normalize_surface``) — so a direct ``node_id`` lookup
    silently dropped every plural-surface seed ("chips" minted
    ``…|chips``, the path carried ``chip``). Both sides now speak the folded
    form: nodes are indexed by their folded (type, key) once, and every node
    in a path surface's folded equivalence class becomes a seed. The seed/
    bridge/target TYPES come from the injected stitch spec —
    no paths without a spec, so the guard below is just belt-and-braces.
    """
    spec = world.stitch_spec
    if spec is None or not world.stitched_paths:
        return []
    by_folded: dict[tuple[str, str], list[str]] = {}
    for nid, node in world.nodes.items():
        by_folded.setdefault(
            (node["node_type"], key_normalize(node["label"])), []
        ).append(nid)
    seeds: list[str] = []
    seen: set[str] = set()
    for p in world.stitched_paths:
        for surface, etype in (
            (p.seed, spec.seed_type),
            (p.bridge, spec.bridge_type),
            (p.target, spec.target_type),
        ):
            for nid in sorted(by_folded.get((etype, key_normalize(surface)), ())):
                if nid not in seen:
                    seen.add(nid)
                    seeds.append(nid)
    return seeds


def _resolve_focus_seeds(world: World, focus) -> tuple[list[str], list]:
    """Resolve a caller ``focus`` to concrete seed node ids that exist in the world.

    ``focus`` items may be node ids (``"COMPANY|nvidia"``), bare surface strings
    (``"NVIDIA"`` — matched against any node's normalized surface), or
    ``(entity_type, surface)`` pairs. Returns ``(seeds, unresolved)`` where
    ``unresolved`` lists the focus items that matched no node (an invalid seed
    yields an honest empty, never a crash).
    """
    seeds: list[str] = []
    unresolved: list = []
    # index of normalized-surface -> node ids (built once; cheap relative to BFS)
    by_norm: dict[str, list[str]] = {}
    for nid, node in world.nodes.items():
        by_norm.setdefault(normalize_surface(node["label"]), []).append(nid)
    for item in focus:
        matched: list[str] = []
        if isinstance(item, tuple) and len(item) == 2:
            nid = node_id(item[0], item[1])
            if nid in world.nodes:
                matched = [nid]
        elif isinstance(item, str):
            if item in world.nodes:           # exact node id
                matched = [item]
            else:                              # bare surface → any matching node(s)
                matched = list(by_norm.get(normalize_surface(item), ()))
        if matched:
            for nid in matched:
                if nid not in seeds:
                    seeds.append(nid)
        else:
            unresolved.append(item)
    return seeds, unresolved


def serialize_world(world: World, *, lenses: set[str] | None = None, trust: str = "all",
                    hops: int | None = None, valid_lenses: set[str] | None = None,
                    focus=None, max_hops: int | None = None,
                    node_cap: int | None = None) -> dict:
    """Serialize a bounded neighborhood of the world (ported, news-lens dropped).

    Never returns the full joined graph: the served set is BFS-bounded (``hops``
    radius, ``max_nodes`` hard cap).

    **Focus-narrowing.** When ``focus`` is given, BFS seeds from the
    resolved focus nodes and the served set is the bounded neighborhood out to
    ``max_hops`` (alias/override of ``hops``), with an optional **per-hop**
    ``node_cap`` applied after a deterministic sort. The semantics:

    * ``focus is None`` — legacy behavior: stitched cross-domain seeds + highest-
      degree filler up to ``max_nodes`` (the "full graph" view; parity preserved).
    * ``focus == []`` — empty focus → empty graph (first-class honest empty).
    * ``focus`` with no resolvable seed (invalid) → honest empty, never a crash.
    * ``focus`` with resolvable seeds → the bounded neighborhood, NO degree filler.

    The payload carries a first-class ``status`` (``full`` / ``ok`` / ``empty``)
    and ``audit_log`` so a soft/empty result is structural, never a swallowed
    ``None`` (soft-lead, not silent).

    ``valid_lenses`` is the allowed-lens vocabulary the requested ``lenses`` are
    intersected against. It defaults to **the lenses actually present in this
    World** (its ``domain_graphs`` ∪ the lenses on its edges) — data-driven, so
    the serializer names no domain. ``lenses`` (the requested subset) defaults to
    all allowed lenses.
    """
    world_lenses = set(world.domain_graphs) | {e["domain"] for e in world.edges.values()}
    allowed = valid_lenses if valid_lenses is not None else world_lenses
    lenses = {l for l in (lenses if lenses is not None else allowed) if l in allowed}
    if trust not in VALID_TRUST:
        raise ValueError(f"trust={trust!r}; expected one of {VALID_TRUST}")
    max_nodes = int(world.caps.get("max_nodes", 500))
    effective_hops = max_hops if max_hops is not None else hops
    if effective_hops is None:
        effective_hops = int(world.caps.get("default_hops", 2))
    hops = max(1, min(_MAX_HOPS, int(effective_hops)))

    active = _active_edges(world, lenses, trust)
    lens_active_all = _active_edges(world, lenses, "all")
    class_counts = {"deterministic": 0, "curated": 0, "stochastic": 0}
    for e in lens_active_all.values():
        class_counts[e["extraction_class"]] = class_counts.get(e["extraction_class"], 0) + 1

    audit_log: list[str] = []
    unresolved: list = []
    focus_mode = focus is not None
    if not focus_mode:
        seeds = _stitched_seed_ids(world)
        status = "full"
        audit_log.append("no focus: full bounded graph (stitched seeds + degree filler)")
    else:
        seeds, unresolved = _resolve_focus_seeds(world, list(focus))
        if not focus:
            status = "empty"
            audit_log.append("empty focus set → empty graph (first-class honest empty)")
        elif not seeds:
            status = "empty"
            audit_log.append(
                f"focus {list(focus)!r} resolved no node in the world → honest empty "
                "(invalid seed; gate did not fail closed / crash)"
            )
        else:
            status = "ok"
            audit_log.append(f"focus resolved to {len(seeds)} seed node(s); "
                             f"BFS max_hops={hops} node_cap={node_cap}")
            if unresolved:
                audit_log.append(f"unresolved focus items (no matching node): {unresolved!r}")

    served, truncated = _bfs_bounded(
        world, active, seeds, hops, max_nodes,
        node_cap=node_cap if focus_mode else None,
    )
    if not focus_mode and len(served) < max_nodes:
        for nid in _degree_order(world, active):
            if len(served) >= max_nodes:
                truncated = True
                break
            served.add(nid)

    served_edges = [e for e in active.values() if e["from"] in served and e["to"] in served]
    served_edges.sort(key=lambda e: e["id"])
    seam_ids = {nid for nid in served if len(world.nodes[nid]["domains"]) > 1}

    return {
        "status": status,
        "audit_log": audit_log,
        "nodes": [
            {"id": nid, "label": world.nodes[nid]["label"],
             "node_type": world.nodes[nid]["node_type"],
             "domains": sorted(world.nodes[nid]["domains"]), "seam": nid in seam_ids,
             "canonical_id": world.nodes[nid].get("canonical_id"),
             "merge_lineage": list(world.nodes[nid].get("merge_lineage") or [])}
            for nid in sorted(served)
        ],
        "edges": [
            {"id": e["id"], "from": e["from"], "to": e["to"], "predicate": e["predicate"],
             "domain": e["domain"], "extraction_class": e["extraction_class"],
             "extraction_method": e["extraction_method"], "confidence": e["confidence"],
             "doc_ids": [r["doc_id"] for r in e["doc_refs"]][:3]}
            for e in served_edges
        ],
        "stitched_paths": [
            # Canonical, domain-agnostic wire names:
            # seed / bridge / bridge_key / target. "bridge" carries the REAL
            # (unfolded) surface — the pre-fold display contract; the folded join key rides along as "bridge_key" for consumers
            # that join on it. The retired, domain-flavored spellings were
            # REMOVED: a payload written in them is refused by
            # StitchedPath.from_wire rather than read as an empty path.
            p.as_wire()
            for p in world.stitched_paths
        ],
        "stats": {
            "total_nodes_joined": len(world.nodes),
            "total_edges_joined": len(world.edges),
            "served_nodes": len(served),
            "served_edges": len(served_edges),
            "edge_class_counts_lens_active": class_counts,
            "verified_backbone_edges": class_counts["deterministic"] + class_counts["curated"],
            "join_merges_by_type": dict(world.join_stats.merges_by_type) if world.join_stats else {},
            "generic_exclusions": world.generic_exclusions,
            "blocked_merges": world.blocked_merges,
            "cap": {"hops": hops, "max_nodes": max_nodes, "node_cap": node_cap,
                    "truncated": truncated},
            "focus": {
                "requested": list(focus) if focus_mode else None,
                "resolved_seeds": sorted(seeds),
                "unresolved": unresolved,
            },
        },
    }
