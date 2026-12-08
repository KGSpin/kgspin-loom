"""The DOMAIN-AGNOSTIC batch ingestion runner.

This module is the ingestion *orchestration*: it takes a list of already-built
:class:`IngestSource` objects (each a named iterable of extraction objects with
``.entities`` / ``.relationships`` / ``.spans``) and writes them through an
INJECTED store client, checkpointed and never-fatal. loom owns no database,
connection, or ``surrealdb`` import: the application resolves the
concrete ``GraphStore`` and hands :func:`run_ingestion_batch` a connected client
exposing ``upsert_entities`` / ``upsert_relationships`` / ``upsert_spans`` /
``checkpoint_get`` / ``checkpoint_save``.

**Domain-agnostic.** Nothing in this file knows what corpus,
entity vocabulary, document type, or bundle build it is ingesting. The bundle
version (and the rest of the provenance triple) arrives as an injected
:class:`Provenance` value object — built by the caller from a CLI arg / config
file — and is stamped opaquely onto every row. The per-domain wiring (which ports,
which vocabulary, the bundle default) lives in the domain adapter module, NOT here.
A meta-test (``test_a3_unit.test_batch_runner_has_no_domain_or_bundle_leak``)
asserts this file contains zero domain/bundle string literals, so the boundary
can't rot.

**Provenance triple.** Every artifact this runner writes carries the
full ``{code_sha, bundle_version, pipeline_version}`` triple as first-class indexed
columns (the schema already defines them on ``entity`` / ``relationship``).

**corroboration_status.** The batch is producing a *candidate* corpus
of cross-source extracted edges that has NOT been source-audited yet. So the runner's
write constructor strictly stamps ``corroboration_status='uncorroborated'`` (the
ladder floor, renamed from the old ``verification_status='unverified'``)
on EVERY row, overriding whatever default a source mapper carried. Nothing this batch
emits asserts corroboration; the label travels with each artifact for the trust dial.
(The reserved edge-CLAIM ``verification_status`` — a separate axis — is untouched.)

**Resource safety.** Connection ownership is the application's job (the
resolved ``GraphStore`` owns connect/close); loom never opens or closes a socket.
Inside the runner the final checkpoint is written in a ``finally`` so a mid-batch
crash still leaves an inspectable, resumable checkpoint rather than a silent zombie.

**Resumability / never-fatal.** Sources already written (in the
checkpoint's ``done_keys``) are skipped on restart; a source that raises is logged,
counted in ``failed``, and the batch CONTINUES.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

logger = logging.getLogger("kgspin_loom.ingest.batch_runner")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── injected provenance (the ONLY place a bundle version enters the runner) ────
@dataclass(frozen=True)
class Provenance:
    """The provenance triple stamped on every artifact this batch writes.

    ``bundle_version`` is OPAQUE to the runner — the caller injects it from a CLI
    arg / config file (the per-domain bundle pin). The runner never reads,
    interprets, or hardcodes it; it only writes it through verbatim.
    """

    code_sha: str
    bundle_version: str | None
    pipeline_version: str

    def as_dict(self) -> dict:
        return {
            "code_sha": self.code_sha,
            "bundle_version": self.bundle_version,
            "pipeline_version": self.pipeline_version,
        }


@dataclass
class IngestSource:
    """A named, lazily-iterable batch of extraction objects to ingest.

    ``extractions`` yields objects exposing ``.entities`` / ``.relationships`` and
    optionally ``.spans`` (lists of row dicts). The runner is blind to how they
    were produced — that is the domain adapter's job.
    """

    name: str
    extractions: Iterable[Any]


@dataclass
class BatchIngestResult:
    run_id: str
    status: str
    sources_total: int
    sources_done: int
    sources_failed: int
    entities: int
    relationships: int
    spans: int
    done_keys: list[str]
    failed_keys: list[str]
    by_source: dict[str, dict] = field(default_factory=dict)


# ── the write constructor: provenance + the strict unverified contract ─────────
def stamp_provenance(rows: list[dict], prov: Provenance) -> list[dict]:
    """Stamp the provenance triple + ``corroboration_status='uncorroborated'`` on rows.

    This is the constructor the provenance and corroboration contracts route through. It mutates each
    row in place (and returns the list for chaining). Applied to entities and
    relationships alike — spans carry provenance via their ``extraction_method``
    and source ids, not these columns, so they are stamped only with the run id.
    """
    triple = prov.as_dict()
    for r in rows:
        r.update(triple)
        # strictly uncorroborated for all writes (the ladder floor)
        r["corroboration_status"] = "uncorroborated"
    return rows


def _embed_spans(spans: list[dict], embed_fn: Callable | None) -> list[dict]:
    """Fill span embeddings before write (the generic ingest write-path helper)."""
    if not spans or embed_fn is None:
        return spans
    texts = [s.get("sentence_text", "") for s in spans]
    for s, emb in zip(spans, embed_fn(texts)):
        s["embedding"] = [float(x) for x in emb]
    return spans


def run_ingestion_batch(
    client,
    sources: list[IngestSource],
    *,
    provenance: Provenance,
    run_id: str,
    embed_fn: Callable | None = None,
    kind: str = "ingestion-batch",
    now_fn: Callable[[], datetime] = _utcnow,
    on_event: Callable[[dict], None] | None = None,
) -> BatchIngestResult:
    """Ingest each source through the injected store client — checkpointed, resumable, never-fatal.

    Every entity/relationship row is run through :func:`stamp_provenance` before
    write, so the provenance triple and the strict ``unverified`` status are
    enforced centrally (a source mapper cannot opt out). After each source the
    checkpoint advances; on restart, sources in ``done_keys`` are skipped.
    """
    cp = client.checkpoint_get(run_id)
    done_keys = set(cp["done_keys"]) if cp else set()
    failed_keys = set(cp["failed_keys"]) if cp else set()
    started_at = cp["started_at"] if cp else now_fn()

    totals = {"entities": 0, "relationships": 0, "spans": 0}
    by_source: dict[str, dict] = {}
    remaining = [s for s in sources if s.name not in done_keys]
    logger.info("ingest batch %s: %d sources, %d already done, %d remaining",
                run_id, len(sources), len(done_keys), len(remaining))

    def _save(status: str, cursor: str) -> None:
        client.checkpoint_save({
            "run_id": run_id, "kind": kind, "status": status, "total": len(sources),
            "completed": len(done_keys), "failed": len(failed_keys),
            "done_keys": sorted(done_keys), "failed_keys": sorted(failed_keys),
            "last_cursor": cursor, "started_at": started_at,
            "last_advance_at": now_fn(), "updated_at": now_fn(),
            "note": (f"{len(done_keys)}/{len(sources)} sources ingested, "
                     f"{len(failed_keys)} failed; bundle={provenance.bundle_version}"),
        })

    status = "running"
    last_cursor = cp["last_cursor"] if cp else ""
    try:
        _save("running", last_cursor)
        for src in remaining:
            last_cursor = src.name  # track the item actually being processed (crash-accurate)
            try:
                ents, rels, spans = [], [], []
                for ex in src.extractions:
                    ents.extend(getattr(ex, "entities", []) or [])
                    rels.extend(getattr(ex, "relationships", []) or [])
                    spans.extend(getattr(ex, "spans", []) or [])
                stamp_provenance(ents, provenance)
                stamp_provenance(rels, provenance)
                if ents:
                    client.upsert_entities(ents)
                if rels:
                    client.upsert_relationships(rels)
                if spans:
                    _embed_spans(spans, embed_fn)
                    client.upsert_spans(spans)
                done_keys.add(src.name)
                counts = {"entities": len(ents), "relationships": len(rels), "spans": len(spans)}
                by_source[src.name] = counts
                for k, v in counts.items():
                    totals[k] += v
            except Exception as exc:  # one bad source never aborts the run (never-fatal)
                failed_keys.add(src.name)
                by_source[src.name] = {"error": str(exc)}
                logger.exception("ingest batch %s: source %s raised (continuing): %s",
                                 run_id, src.name, exc)
            _save("running", src.name)
            if on_event is not None:
                on_event({"run_id": run_id, "source": src.name,
                          "completed": len(done_keys), "failed": len(failed_keys),
                          "total": len(sources), **totals})
        status = "done"
        return BatchIngestResult(
            run_id=run_id, status=status, sources_total=len(sources),
            sources_done=len(done_keys), sources_failed=len(failed_keys),
            entities=totals["entities"], relationships=totals["relationships"],
            spans=totals["spans"], done_keys=sorted(done_keys),
            failed_keys=sorted(failed_keys), by_source=by_source,
        )
    finally:
        # Even if a truly fatal error escapes above, leave an inspectable,
        # resumable checkpoint behind (no silent zombie on crash). The
        # cursor reflects the item actually being processed when the crash hit —
        # not the end of the planned batch.
        _save(status, last_cursor)
        logger.info("ingest batch %s %s: %d/%d sources, ents=%d rels=%d spans=%d",
                    run_id, status, len(done_keys), len(sources),
                    totals["entities"], totals["relationships"], totals["spans"])
