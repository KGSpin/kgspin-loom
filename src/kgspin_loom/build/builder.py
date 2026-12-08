"""Builder orchestration seam — membership gate + SurrealDB→World assembly.

The deterministic core of a world builder, ported from an internal prototype and
self-contained over an injected store client. Live multi-hop external extraction
(on-demand document hops, a shadow-LLM loop) is not implemented here; this module
holds the deterministic gate/assembly/scorer.

Leak-guard: every external surface is an injectable PORT on
:class:`BuilderDeps`, so tests and callers supply fakes and the build never touches
the network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from kgspin_loom.build.world_graph import PartitionSpec, World, assemble_world
from kgspin_loom.relation_direction import carry_direction
from kgspin_loom.removed_names import unexpected_kwargs
from kgspin_loom.gates import MembershipGate, MembershipSpec


def looks_like_key(focus: str, *, key_shape: str | re.Pattern) -> bool:
    """Does ``focus`` match the deployment's short-key shape (vs a full name)?

    ``key_shape`` is a REQUIRED, caller-injected regex — loom ships no key-shape
    default (a hard-coded exchange-ticker pattern would be domain vocabulary).
    Pass the pattern the deployment's own identifier scheme uses.
    """
    pattern = re.compile(key_shape) if isinstance(key_shape, str) else key_shape
    return bool(pattern.match(focus.strip()))


@dataclass(init=False)
class BuilderDeps:
    """Every external surface the gate touches, as injectable callables.

    ``lake_search(query, k, filters) -> list[dict]`` — span/entity relevance over
    SurrealDB (a span carries the record's class code);
    ``class_code_fallback(member_key) -> class_code | None`` — an
    external-authority fallback for a member key the lake doesn't hold. Tests
    inject fakes; a real deployment wires these to loom retrieval + its own
    authority port (which authority — and which key
    column the lake filters on, ``lake_filter_key`` on the world definition's
    membership block — is deployment config, not a loom literal).

    The pre-rename constructor spelling of ``class_code_fallback`` was
    removed; passing it raises a ``TypeError`` naming this one.
    """

    lake_search: Callable[[str, int, dict | None], list[dict]]
    class_code_fallback: Callable[[str], str | None] | None = None

    def __init__(
        self,
        lake_search: Callable[[str, int, dict | None], list[dict]],
        class_code_fallback: Callable[[str], str | None] | None = None,
        **removed,
    ) -> None:
        if removed:
            raise unexpected_kwargs("BuilderDeps", removed, ("class_code_fallback",))
        object.__setattr__(self, "lake_search", lake_search)
        object.__setattr__(self, "class_code_fallback", class_code_fallback)


def check_membership(world_def: dict, member_key: str, deps: BuilderDeps) -> dict:
    """Is ``member_key`` a member of the world? A LAKE QUERY, never a hand list.

    Thin adapter over the canonical, domain-agnostic
    :class:`~kgspin_loom.gates.MembershipGate`: it builds the gate from the
    world definition's admitted classes (data) and wires the builder's
    injectable lake-search / authority-fallback ports into the gate's lookup
    callables. The lake answers first; the fallback answers for a key the lake
    doesn't hold; an unknown class code fails CLOSED. The payload's key-field
    label, the lake filter column and the class-code column all come from the
    world definition's membership block (``key_label`` / ``lake_filter_key`` /
    ``code_field`` — data, defaulting to the generic ``member_key`` /
    ``class_code``), so no domain column is named here.
    """
    gate = MembershipGate(MembershipSpec.from_world_definition(world_def))
    membership = world_def.get("membership") or {}
    key_label = membership.get("key_label", "member_key")
    filter_key = membership.get("lake_filter_key", key_label)
    code_field = membership.get("code_field", "class_code")

    def _lake_lookup(k: str) -> dict | None:
        hits = deps.lake_search(k, 1, {filter_key: k})
        if not hits:
            return None
        hit = dict(hits[0])
        # normalize the lake's span id into the gate's generic evidence field
        hit.setdefault("span_id", hit.get("span_id", "?"))
        return hit

    decision = gate.decide(
        member_key,
        lake_lookup=_lake_lookup,
        class_code_fallback=deps.class_code_fallback,
        code_field=code_field,
    )
    return decision.as_dict(member_key.upper(), key_label=key_label)


# ---------------------------------------------------------------------------
# SurrealDB → World (the parity counterpart to build_world_from_corpus)
# ---------------------------------------------------------------------------

def sources_from_surreal(client, *, partition: PartitionSpec | None = None) -> list[dict]:
    """Reconstruct the builder's source dicts from SurrealDB in TWO bulk reads.

    One query over ``entity`` and one over ``relationship`` (no per-row N+1).
    Rows are regrouped in Python by (lens, source_id) so :func:`assemble_world`
    sees the same shape ``build_world_from_corpus`` produces — guaranteeing the
    SurrealDB-backed World is identical to the JSON-backed one (parity).

    ``partition`` names the PHYSICAL column carrying the source-owner axis
    (:class:`~kgspin_loom.build.world_graph.PartitionSpec`) — caller-injected
    data. ``None`` (loom's default) means the deployment
    declares no partition axis: the column is not selected and the
    cross-partition frequency guard degrades to per-source grouping.
    """
    column = partition.column if partition is not None else None
    part_col = f"{column}, " if column else ""
    ent_rows = client.query(
        f"SELECT canonical_surface, entity_type, domain, source_id, {part_col}"
        "extraction_class, extraction_method FROM entity;"
    )
    rel_rows = client.query(
        "SELECT subject_surface, subject_type, predicate, object_surface, object_type, "
        f"domain, source_id, {part_col}extraction_class, extraction_method, confidence, "
        "doc_id, doc_path, evidence_text, direction FROM relationship;"
    )

    def _partition(row: dict) -> str:
        return str(row.get(column, "") or "") if column else ""

    # group key: (lens, source_id) preserves the per-source grouping build_world used
    sources: dict[tuple[str, str], dict] = {}

    def _src(lens: str, source_id: str, part: str, ec: str, em: str) -> dict:
        key = (lens, source_id)
        s = sources.get(key)
        if s is None:
            s = {
                "lens": lens, "source_id": source_id, "partition": part,
                "extraction_class": ec, "extraction_method": em,
                "entities": [], "relationships": [], "records": [],
            }
            sources[key] = s
        return s

    for r in ent_rows:
        s = _src(r.get("domain", ""), r.get("source_id", ""), _partition(r),
                 r.get("extraction_class", "deterministic"), r.get("extraction_method", ""))
        s["entities"].append({"text": r.get("canonical_surface", ""),
                              "entity_type": r.get("entity_type", "UNKNOWN")})

    for r in rel_rows:
        s = _src(r.get("domain", ""), r.get("source_id", ""), _partition(r),
                 r.get("extraction_class", "deterministic"), r.get("extraction_method", ""))
        # An explicit ``direction`` rides along (absent ⇒ directed).
        s["relationships"].append(carry_direction({
            "subject": r.get("subject_surface", ""), "predicate": r.get("predicate", ""),
            "object": r.get("object_surface", ""),
        }, r))
        s["records"].append(carry_direction({
            "subject": r.get("subject_surface", ""), "subject_type": r.get("subject_type", "UNKNOWN"),
            "predicate": r.get("predicate", ""), "object": r.get("object_surface", ""),
            "object_type": r.get("object_type", "UNKNOWN"), "confidence": r.get("confidence"),
            "evidence_text": r.get("evidence_text", ""), "doc_id": r.get("doc_id", ""),
            "doc_path": r.get("doc_path", ""),
        }, r))

    # deterministic order: sort by (lens, source_id) so assembly is stable
    return [sources[k] for k in sorted(sources)]


def stamp_node_metadata_from_surreal(world: World, client) -> int:
    """Populate the schema-declared metadata whitelist on World nodes.

    One bulk read over ``entity`` pulls the indexed ``master_type`` /
    ``corroboration_status`` columns (corroboration_status,
    renamed from verification_status); each is stamped onto the matching World node
    (keyed by entity_type + canonical_surface). Returns the number of nodes
    stamped. This is what makes those fields first-class in the serialized
    payload rather than a serialize-time side channel — they are sourced
    straight from the authoritative columns. O(1) queries, no N+1.
    """
    rows = client.query(
        "SELECT entity_type, canonical_surface, master_type, corroboration_status "
        "FROM entity;"
    )
    stamped = 0
    for r in rows:
        if world.set_node_metadata(
            r.get("entity_type", ""),
            r.get("canonical_surface", ""),
            master_type=r.get("master_type"),
            corroboration_status=r.get("corroboration_status"),
        ):
            stamped += 1
    return stamped


def world_from_surreal(client, *, gazetteer_surfaces: frozenset[str] | None = None,
                       caps: dict | None = None, stamp_metadata: bool = True,
                       stitch_pair: tuple[str, str] | None = None,
                       stitch_spec=None,
                       partition: PartitionSpec | None = None) -> World:
    """Build the joined World from SurrealDB-stored ents/rels (the unified path).

    When ``stamp_metadata`` is set (default), the schema-declared metadata
    whitelist (``master_type`` / ``corroboration_status``) is stamped onto the
    nodes from the authoritative ``entity`` columns so the serialized payload
    carries them.

    ``stitch_pair`` (the ``(left, right)`` lens pair to stitch) is data supplied
    by the caller — loom names no domain. ``None`` → no stitch.
    ``stitch_spec`` (:class:`~kgspin_loom.stitch.naive_join.StitchSpec`) is the
    injected stitch vocabulary — REQUIRED alongside ``stitch_pair``.
    ``partition`` is the injected physical column
    of the source-owner axis; ``None`` → no partition
    axis, loom's default.
    """
    world = assemble_world(sources_from_surreal(client, partition=partition),
                           gazetteer_surfaces=gazetteer_surfaces, caps=caps,
                           stitch_pair=stitch_pair, stitch_spec=stitch_spec)
    if stamp_metadata:
        stamp_node_metadata_from_surreal(world, client)
    return world
