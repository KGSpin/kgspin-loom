"""The Loom API surface a calling application drives — search + master selectors.

Deliverables:

  * :meth:`LoomAPI.search` — ONE query over the injected master tables + spans,
    returning a MIXED result: master matches are EXACT-match on the master
    searchable fields, span matches are the unified BM25+vector hybrid.
  * :meth:`LoomAPI.list_master` — the selector feed (filterable master rows).

Boundary: loom owns join/stitch execution ONLY — it performs no
fetch and no extraction. Data pulls live in external landers, which ingest through
the public contract (``kgspin_loom.ingest.run_ingestion_batch``); loom exposes NO
domain-specific expand entry point — the master tables are populated only via that
public contract, and ``search`` / ``list_master`` read them.

Domain injection: loom names NO master table, id
column, filter column or sort column. Every physical detail arrives through the
injected :class:`MasterTableSpec` map — one spec per logical domain — with an
EMPTY no-domain default (``search`` then returns spans only; ``list_master``
raises for every domain).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable

from kgspin_loom.retrieval.surreal_retrieval import SurrealRetrieval, hash_embedder

# Column/table names are SQL/SurrealQL IDENTIFIERS and cannot be parameterized
# — every injected identifier is validated against this
# pattern at spec construction, so a hostile "column" can never reach a query.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _require_identifier(value: str, what: str) -> str:
    if not _IDENTIFIER_RE.match(value or ""):
        raise ValueError(f"MasterTableSpec: {what} {value!r} is not a valid identifier")
    return value


@dataclass(frozen=True)
class MasterTableSpec:
    """One logical domain's master-table wiring — caller-injected DATA.

    ``table`` — the physical master table; ``id_field`` — the definitive
    row-identity column (dedup key for search, ORDER BY for the selector
    feed); ``filter_columns`` — the allowlisted, indexed equality-filter
    columns for :meth:`LoomAPI.list_master`; ``result_fields`` — the row
    projection ``search`` returns (empty → the whole row). All identifiers are
    validated (never interpolated raw); VALUES are always bind-parameterized.
    """

    table: str
    id_field: str
    filter_columns: frozenset[str] = frozenset()
    result_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.table, "table")
        _require_identifier(self.id_field, "id_field")
        for col in self.filter_columns:
            _require_identifier(col, "filter column")

    @classmethod
    def from_dict(cls, data: Mapping) -> "MasterTableSpec":
        return cls(
            table=str(data["table"]),
            id_field=str(data["id_field"]),
            filter_columns=frozenset(data.get("filter_columns") or ()),
            result_fields=tuple(data.get("result_fields") or ()),
        )


def _coerce_specs(master_tables: Mapping | None) -> dict[str, MasterTableSpec]:
    specs: dict[str, MasterTableSpec] = {}
    for domain, spec in (master_tables or {}).items():
        if isinstance(spec, MasterTableSpec):
            specs[domain] = spec
        elif isinstance(spec, Mapping):
            specs[domain] = MasterTableSpec.from_dict(spec)
        else:
            raise ValueError(
                f"LoomAPI master_tables[{domain!r}] must be a MasterTableSpec or a "
                f"mapping with table/id_field/... — a bare table name no longer "
                f"carries enough wiring (loom names no domain; the caller injects every "
                f"table and column), got: {spec!r}"
            )
    return specs


class LoomAPI:
    """The application-facing facade over an injected store client.

    ``master_tables`` maps each logical domain to its :class:`MasterTableSpec`
    (or an equivalent dict) — INJECTED by the caller (the deployment),
    never hard-coded here: loom names no domain and no physical column.
    Unknown legacy keyword arguments (the
    retired ``edgar``/``ctgov`` construction-compat slots) are accepted and
    ignored.
    """

    def __init__(self, client, *, embed_fn: Callable | None = None,
                 master_tables: Mapping | None = None, **_inert_compat) -> None:
        self.client = client
        self.embed_fn = embed_fn or hash_embedder
        self.retrieval = SurrealRetrieval(client, embed_fn=self.embed_fn)
        self.master_tables: dict[str, MasterTableSpec] = _coerce_specs(master_tables)

    # ── search: mixed masters + spans ─────────────────────────────────────
    def search(self, query: str, *, k: int = 10, limit_master: int = 10) -> dict:
        """One query → MIXED results: exact master matches per injected domain
        + hybrid spans. ``masters`` is keyed by the injected domain names."""
        q = (query or "").strip()
        masters = {
            domain: self._match_master_rows(q, spec, limit=limit_master)
            for domain, spec in sorted(self.master_tables.items())
        }
        spans = self._match_spans(q, k=k)
        counts = {domain: len(rows) for domain, rows in masters.items()}
        counts["spans"] = len(spans)
        return {"query": q, "masters": masters, "spans": spans, "counts": counts}

    def _match_master_rows(self, query: str, spec: MasterTableSpec, *, limit: int) -> list[dict]:
        # exact-match on ANY indexed master field (case variants tried); rows
        # dedup by the spec's definitive id column.
        seen: dict[str, dict] = {}
        variants: list[str] = []
        for v in (query, query.upper(), query.lower()):
            if v and v not in variants:
                variants.append(v)
        for variant in variants:
            for row in self.client.match_master(variant, table=spec.table, limit=limit):
                rid = str(row.get(spec.id_field, "") or "")
                if not rid:
                    continue
                if spec.result_fields:
                    seen.setdefault(rid, {f: row.get(f) for f in spec.result_fields})
                else:
                    seen.setdefault(rid, dict(row))
        return list(seen.values())[:limit]

    def _match_spans(self, query: str, *, k: int) -> list[dict]:
        node_ids = self.retrieval.hybrid_search(query, k=k)
        if not node_ids:
            return []
        rows = self.client.query(
            "SELECT span_id, node_id, sentence_text, domains FROM span WHERE node_id IN $ids;",
            {"ids": node_ids},
        )
        by_node = {r["node_id"]: r for r in rows}  # one span per node for display
        out = []
        for nid in node_ids:
            r = by_node.get(nid)
            if r:
                out.append({
                    "node_id": r["node_id"], "sentence_text": r["sentence_text"],
                    "domains": r.get("domains", []),
                })
        return out

    # ── master selectors ─────────────────────────────────────────────────
    def list_master(self, domain: str, *, filter: dict | None = None, limit: int = 100) -> list[dict]:
        """The selector feed: master rows for a domain, optionally filtered.

        ``domain`` is resolved to its :class:`MasterTableSpec` through the
        injected :attr:`master_tables` map — loom hard-codes no domain→table
        mapping, no filter allowlist, no sort column. ``filter`` is a dict of column→value applied as indexed
        equality predicates; column names are validated against the spec's
        allowlist (an unknown column raises ``ValueError``; a column name is a
        SQL identifier and cannot be parameterized — so
        only allowlisted, pre-validated identifiers are ever interpolated;
        VALUES are parameterized). An unknown ``domain`` also raises.
        """
        spec = self.master_tables.get(domain)
        if spec is None:
            raise ValueError(
                f"list_master: domain {domain!r} has no master table spec; inject one "
                f"via LoomAPI(master_tables=...) (known: {sorted(self.master_tables)})"
            )
        where, binds = "", {}
        if filter:
            clauses = []
            for i, (col, val) in enumerate(filter.items()):
                if col not in spec.filter_columns:
                    raise ValueError(
                        f"list_master: column {col!r} not filterable on {spec.table} "
                        f"(allowed: {sorted(spec.filter_columns)})"
                    )
                clauses.append(f"{col} = $v{i}")
                binds[f"v{i}"] = val
            where = " WHERE " + " AND ".join(clauses)
        return self.client.query(
            f"SELECT * FROM {spec.table}{where} ORDER BY {spec.id_field} LIMIT {int(limit)};",
            binds,
        )
