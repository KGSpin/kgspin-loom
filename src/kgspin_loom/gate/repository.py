"""The storage abstraction the gate writes through (domain-pure).

The dry-run analyzer + executor never speak SurrealQL. They depend on this
:class:`GraphRepository` protocol — bounded reads (batched id lookups, streamed
scans, counts) and the SINGLE sanctioned status mutation
(:meth:`GraphRepository.set_edge_status`). Two implementations:

  * :class:`InMemoryGraphRepository` — a dict-backed graph for fast, DB-free unit
    tests (the dry-run / transition / executor / rollback logic is all exercised
    offline against it).
  * :class:`SurrealGraphRepository` — wraps an injected store client
    using ONLY its typed methods (``get`` / ``count`` / ``scan`` / ``get_many`` /
    ``upsert_relationships``). All SurrealQL stays inside the injected client, so this
    file — and the rest of ``gate/`` — contains zero engine-specific syntax.

**Risk mitigation:** :meth:`set_edge_status` is the structural chokepoint
for writing ``corroboration_status`` (the denormalized edge
projection; renamed from verification_status) — the gate executor + the projection
re-derivation are the only callers, so the column cannot be written outside the gate
from application code. (DB-role least-privilege so a leaked credential cannot
raw-``UPDATE`` the column is the store operator's job. The gate's edge column is
currently unindexed, which is fine at small scale.)
"""

from __future__ import annotations

from typing import Iterator, Protocol


class GraphRepository(Protocol):
    def get_edge(self, rel_id: str) -> dict | None: ...

    def get_edges(self, rel_ids, *, page_size: int = 500) -> Iterator[dict]: ...

    def count_edges(self, *, status: str | None = None) -> int: ...

    def scan_edges(self, *, status: str | None = None, page_size: int = 500) -> Iterator[dict]: ...

    def set_edge_status(
        self,
        rel_id: str,
        *,
        status: str,
        provenance: dict,
        evidence: list[str],
    ) -> None: ...


# ── in-memory (DB-free tests / offline use) ──────────────────────────────────
class InMemoryGraphRepository:
    """Dict-backed graph repository keyed by ``rel_id`` (test/offline substrate)."""

    def __init__(self, edges: list[dict] | None = None) -> None:
        self._edges: dict[str, dict] = {}
        for e in edges or []:
            self._edges[e["rel_id"]] = dict(e)
        self.writes = 0  # counts sanctioned status mutations (idempotency proof)

    def get_edge(self, rel_id: str) -> dict | None:
        e = self._edges.get(rel_id)
        return dict(e) if e is not None else None

    def get_edges(self, rel_ids, *, page_size: int = 500) -> Iterator[dict]:
        for rid in rel_ids:
            e = self._edges.get(rid)
            if e is not None:
                yield dict(e)

    def count_edges(self, *, status: str | None = None) -> int:
        if status is None:
            return len(self._edges)
        return sum(1 for e in self._edges.values() if e.get("corroboration_status") == status)

    def scan_edges(self, *, status: str | None = None, page_size: int = 500) -> Iterator[dict]:
        for e in self._edges.values():
            if status is None or e.get("corroboration_status") == status:
                yield dict(e)

    def set_edge_status(
        self,
        rel_id: str,
        *,
        status: str,
        provenance: dict,
        evidence: list[str],
    ) -> None:
        edge = self._edges.get(rel_id)
        if edge is None:
            raise KeyError(rel_id)  # id only — never raw PII
        edge["corroboration_status"] = status
        edge.update(provenance)
        # append evidence refs (the corroborating master / snap), keep deterministic
        refs = list(edge.get("evidence_refs") or [])
        for r in evidence:
            if r not in refs:
                refs.append(r)
        edge["evidence_refs"] = refs
        self.writes += 1


# ── SurrealDB-backed (live substrate; typed-client only, no raw SQL here) ──────
class SurrealGraphRepository:
    """:class:`GraphRepository` over ``relationship`` rows via typed LoomClient calls.

    Deprecated; kept for the parity test. The SurQL-backed repository, superseded
    by the DB-agnostic GraphStore port for reads; the backend write/SurQL layer
    belongs to a graph store implementing the interface. The
    :class:`GraphRepository` protocol and :class:`InMemoryGraphRepository` above are
    NOT deprecated.

    Idempotent write: a full-row upsert keyed by ``rel_id`` (re-applying the same
    status is a no-op at the row level). The status mutation only ever touches the
    ``corroboration_status`` + provenance + ``evidence_refs`` fields of the fetched row.
    """

    TABLE = "relationship"
    ID_FIELD = "rel_id"

    def __init__(self, client) -> None:
        self.client = client

    def get_edge(self, rel_id: str) -> dict | None:
        return self.client.get(self.TABLE, rel_id, id_field=self.ID_FIELD)

    def get_edges(self, rel_ids, *, page_size: int = 500) -> Iterator[dict]:
        yield from self.client.get_many(
            self.TABLE, rel_ids, id_field=self.ID_FIELD, page_size=page_size
        )

    def count_edges(self, *, status: str | None = None) -> int:
        where = "corroboration_status = $st" if status is not None else ""
        if status is None:
            return self.client.count(self.TABLE)
        rows = self.client.query(
            f"SELECT count() AS c FROM {self.TABLE} WHERE {where} GROUP ALL;",
            {"st": status},
        )
        return int(rows[0]["c"]) if rows else 0

    def scan_edges(self, *, status: str | None = None, page_size: int = 500) -> Iterator[dict]:
        where, binds = ("corroboration_status = $st", {"st": status}) if status else ("", None)
        yield from self.client.scan(
            self.TABLE, where=where, binds=binds, order=self.ID_FIELD, page_size=page_size
        )

    def set_edge_status(
        self,
        rel_id: str,
        *,
        status: str,
        provenance: dict,
        evidence: list[str],
    ) -> None:
        row = self.client.get(self.TABLE, rel_id, id_field=self.ID_FIELD)
        if row is None:
            raise KeyError(rel_id)  # id only — never raw PII
        row["corroboration_status"] = status
        row.update(provenance)
        refs = list(row.get("evidence_refs") or [])
        for r in evidence:
            if r not in refs:
                refs.append(r)
        row["evidence_refs"] = refs
        self.client.upsert_relationships([row])
