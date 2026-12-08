"""Idempotent loader: world-graph-v0 JSON corpus → SurrealDB entity/relationship.

Replaces the JSON-glob world source. Reads every manifest source whose FORMAT
has a registered loader and writes it into the loom ``entity`` /
``relationship`` tables.

Format dispatch is DATA, not a domain branch: the built-in registry is keyed by the shape of the file
(``edge_list`` / ``collapsed_triples``), and a caller can pass its own
``{format_name: callable}`` map. The pre-rename keys — one a tool name, one a
domain name — were removed; a manifest still declaring one now matches no loader and its
sources are skipped, exactly like any other unknown shape.

Idempotency + conflict strategy:
  * Rows are written at SOURCE-ASSERTION grain — the stable id is
    ``{source_id}::{canonical_key}`` for entities and
    ``{source_id}::REL::{sha(subject|pred|object)}`` for relationships. Each row
    carries its OWN confidence / extraction_method / provenance (the first-class
    trust columns) — because "company S asserted entity E via method M" is the
    natural unit, not a globally-merged blob.
  * Re-running the loader UPSERTs each source's own rows in place — fully
    idempotent, re-runnable.
  * There is therefore NO destructive cross-source VARIANT merge: a second
    source NEVER silently overwrites a first source's metadata. Canonicalization
    (one logical entity from N source assertions) is a READ-TIME
    ``GROUP BY canonical_key`` — not a lossy write-time last-write-wins.

Fidelity: corpus rows carry the span-NLP LOW-fidelity VARIANT bag
(:func:`kgspin_loom.text.spans.span_nlp_metadata`) — "what's known today" — and
leave the hoisted temporal columns NULL. High-fidelity enrichment of listed ents
from source APIs is the job of external landers (loom owns join/stitch only).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from kgspin_loom.build.world_graph import (
    FORMAT_LOADERS,
    PartitionSpec,
    node_id,
    partition_of,
)
from kgspin_loom.relation_direction import UNDIRECTED, canonical_endpoints, is_undirected
from kgspin_loom.schemas.contracts import flatten_search_terms
from kgspin_loom.text.spans import span_nlp_metadata
from kgspin_loom.stitch.naive_join import has_intrinsic_casing_evidence

# The built-in format registry (shared with world_graph so the JSON and
# SurrealDB routes load identically). Any format without a registered loader is
# skipped — a caller wanting more passes its own ``format_loaders`` map.
_LOADERS = FORMAT_LOADERS


@dataclass
class LoadCounts:
    sources: int = 0
    entity_rows: int = 0
    relationship_rows: int = 0
    distinct_entities: int = 0
    distinct_predicates: int = 0
    by_domain: dict | None = None


def _assertion_context(src: dict) -> str:
    """The within-source assertion context that separates co-located assertions.

    A manifest ``source_id`` can cover MANY assertion contexts: the clinical
    source's one ``source_id`` ("clinical-bootstrap-gold") spans all 20 trials.
    Keying only on ``{source_id}::{canonical_key}`` would make two records that
    both name the same canonical entity (e.g. a shared sponsor) collide on UPSERT
    and silently overwrite each other's per-record provenance — data loss.
    The context (the source loader's generic ``record_id``) makes the key true
    assertion-grain. Empty when the source_id is already 1:1 with its assertion
    context (e.g. each single-document graph is its own source_id)."""
    return str(src.get("record_id") or "")


def _stable_id(src: dict, suffix: str) -> str:
    """Assertion-grain stable id: source_id [:: context] :: suffix."""
    ctx = _assertion_context(src)
    parts = [src["source_id"]] + ([ctx] if ctx else []) + [suffix]
    return "::".join(parts)


def _rel_id(src: dict, subject: str, predicate: str, object_: str) -> str:
    ctx = _assertion_context(src)
    raw = "|".join((src["source_id"], ctx, subject, predicate, object_))
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return _stable_id(src, f"REL::{digest}")


def _entity_rows(src: dict, partition: PartitionSpec | None = None) -> list[dict]:
    rows: dict[str, dict] = {}
    for e in src.get("entities", []):
        ckey = node_id(e["entity_type"], e["text"])
        eid = _stable_id(src, ckey)
        if eid in rows:
            # Same source+context asserting the same canonical twice → ONE row,
            # but keep
            # the surface that maximizes (has-casing-evidence, length). Casing is
            # what the stitcher's earned-evidence guard reads, so collapsing two
            # raw casings ("Paxlovid"/"paxlovid") must never drop the cased one —
            # that is what keeps the SurrealDB-backed stitch identical to JSON.
            prev = rows[eid]["canonical_surface"]
            new = e["text"]
            prev_rank = (has_intrinsic_casing_evidence(prev), len(prev))
            new_rank = (has_intrinsic_casing_evidence(new), len(new))
            if new_rank > prev_rank:
                rows[eid]["canonical_surface"] = new
            continue
        md = span_nlp_metadata(e["text"])
        rows[eid] = {
            "entity_id": eid,
            "canonical_key": ckey,
            "entity_type": e["entity_type"].strip().upper(),
            "canonical_surface": e["text"],
            "canonical_id": None,
            "domain": src["lens"],
            "confidence": None,
            "extraction_method": src.get("extraction_method", ""),
            "extraction_class": src.get("extraction_class", "deterministic"),
            **({partition.column: partition_of(src)} if partition else {}),
            "source_id": src["source_id"],
            # per-record identity column(s) are DATA: the source loader names
            # the column (``record_id_field``) and supplies the value — loom
            # hard-codes no master-key column.
            **(
                {src["record_id_field"]: src.get("record_id")}
                if src.get("record_id_field") else {}
            ),
            "metadata": md,
            "search_terms": flatten_search_terms(md, extra=[e["text"], src.get("record_id")]),
            "ingestion_time": datetime.now(timezone.utc),
        }
    return list(rows.values())


def _relationship_rows(src: dict, partition: PartitionSpec | None = None) -> list[dict]:
    rows: dict[str, dict] = {}
    for rec in src.get("records", []):
        undirected = is_undirected(rec)
        if undirected:
            # An UNDIRECTED edge is written ONCE on its canonical
            # pair — both proposal orders get one rel_id and one row (§6 order on the
            # node id, surface tie-break). A directed record is written as before.
            _, _, swapped = canonical_endpoints(
                rec, node_id(rec["subject_type"], rec["subject"]),
                node_id(rec["object_type"], rec["object"]), rec["subject"], rec["object"])
            if swapped:
                rec = {**rec, "subject": rec["object"], "object": rec["subject"],
                       "subject_type": rec["object_type"], "object_type": rec["subject_type"]}
        rid = _rel_id(src, rec["subject"], rec["predicate"], rec["object"])
        if rid in rows:
            continue
        # span-NLP low-fidelity VARIANT; document_time inherited from the source
        # span/filing — null for the corpus (external landers populate it).
        md = span_nlp_metadata(
            f"{rec['subject']} {rec['predicate']} {rec['object']}", document_time=None
        )
        rows[rid] = {
            "rel_id": rid,
            "predicate": rec["predicate"],
            "predicate_raw": rec["predicate"],
            "subject_id": node_id(rec["subject_type"], rec["subject"]),
            "object_id": node_id(rec["object_type"], rec["object"]),
            "subject_surface": rec["subject"],
            "object_surface": rec["object"],
            "subject_type": rec["subject_type"].strip().upper(),
            "object_type": rec["object_type"].strip().upper(),
            "domain": src["lens"],
            "confidence": rec.get("confidence"),
            "extraction_method": src.get("extraction_method", ""),
            "extraction_class": src.get("extraction_class", "deterministic"),
            **({partition.column: partition_of(src)} if partition else {}),
            "source_id": src["source_id"],
            "doc_id": rec.get("doc_id", ""),
            "doc_path": rec.get("doc_path", ""),
            "evidence_text": rec.get("evidence_text", ""),
            "metadata": md,
            "search_terms": flatten_search_terms(
                md, extra=[rec["subject"], rec["object"], rec["predicate"]]
            ),
            "event_time": None, "document_time": None, "ingestion_time": datetime.now(timezone.utc),
        }
        if undirected:
            rows[rid]["direction"] = UNDIRECTED
    return list(rows.values())


def corpus_sources(root: Path | str, *, format_loaders: dict | None = None) -> list[dict]:
    """The corpus's source dicts (sources whose format has no loader are skipped).

    ``format_loaders`` is the caller's ``{format_name: callable}`` dispatch map;
    ``None`` uses loom's built-in shape-named registry.
    """
    root = Path(root)
    loaders = FORMAT_LOADERS if format_loaders is None else format_loaders
    manifest = json.loads((root / "manifest.json").read_text())
    out: list[dict] = []
    for lens, cfg in manifest.get("lenses", {}).items():
        for src in cfg.get("sources", []):
            fmt = src.get("format", "")
            loader = loaders.get(fmt)
            if loader is None:
                continue  # a format this path does not load
            for path in _resolve_paths(root, src):
                if path.exists():
                    # stamp the lens (manifest structure) onto the source — the
                    # loader reads it from data, never names a lens in code.
                    out.append(loader(json.loads(path.read_text()), {**src, "lens": lens}))
    return out


def _resolve_paths(root: Path, src: dict) -> list[Path]:
    import glob
    if "path" in src:
        return [root / src["path"]]
    if "path_glob" in src:
        return sorted(Path(p) for p in glob.glob(str(root / src["path_glob"])))
    return []


def load_corpus(client, root: Path | str, *, partition: PartitionSpec | None = None,
                format_loaders: dict | None = None) -> LoadCounts:
    """Load the corpus into SurrealDB (idempotent). Returns row + distinct counts.

    ``partition`` names the PHYSICAL column carrying the source-owner axis
    — caller-injected; ``None`` (loom's default) writes no
    partition column at all. ``format_loaders`` overrides the built-in format
    dispatch map.
    """
    sources = corpus_sources(root, format_loaders=format_loaders)
    ent_rows: list[dict] = []
    rel_rows: list[dict] = []
    for src in sources:
        ent_rows.extend(_entity_rows(src, partition))
        rel_rows.extend(_relationship_rows(src, partition))

    client.upsert_entities(ent_rows)
    client.upsert_relationships(rel_rows)

    by_domain: dict[str, dict] = {}
    for r in ent_rows:
        by_domain.setdefault(r["domain"], {"entities": 0, "relationships": 0})["entities"] += 1
    for r in rel_rows:
        by_domain.setdefault(r["domain"], {"entities": 0, "relationships": 0})["relationships"] += 1

    return LoadCounts(
        sources=len(sources),
        entity_rows=len(ent_rows),
        relationship_rows=len(rel_rows),
        distinct_entities=len({r["canonical_key"] for r in ent_rows}),
        distinct_predicates=len({r["predicate"] for r in rel_rows}),
        by_domain=by_domain,
    )
