"""Store I/O adapter for the stitcher.

The stitch algorithm is unchanged; only the I/O moves: instead
of reading per-domain JSON files into in-memory dicts, the join now materializes
:class:`Graph` objects from the ``entity`` / ``relationship`` tables of an injected store client.

No N+1: the join operates over BULK / set-based
fetches. The whole candidate set for a domain is returned by ONE query over
``entity`` and ONE over ``relationship`` — the query count is O(1) per join, NOT
O(entities). :class:`CountingClient` wraps any client to PROVE this.
"""

from __future__ import annotations

import re

from kgspin_loom.build.world_graph import PartitionSpec
from kgspin_loom.relation_direction import carry_direction
from kgspin_loom.stitch.naive_join import Graph

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _require_identifier(name: str) -> str:
    """A bare SurrealQL identifier, or a loud refusal (never interpolate raw)."""
    if not _IDENTIFIER_RE.match(str(name or "")):
        raise ValueError(f"not a valid column identifier: {name!r}")
    return str(name)


class CountingClient:
    """Transparent wrapper that counts ``query`` calls — the no-N+1 proof.

    Delegates every attribute to the wrapped client, but tallies each ``query``
    so a test can assert the join issues a small constant number of queries
    regardless of how many entities are stored.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.query_count = 0

    def query(self, sql: str, binds: dict | None = None):
        self.query_count += 1
        return self._inner.query(sql, binds)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def graphs_by_domain(client) -> dict[str, Graph]:
    """Materialize one :class:`Graph` per domain from SurrealDB in TWO queries.

    Query 1 pulls every entity (canonical_surface + entity_type + domain).
    Query 2 pulls every relationship (subject/predicate/object surfaces + domain).
    Both are single set-based SELECTs — no per-pair or per-entity lookups.
    """
    ent_rows = client.query(
        "SELECT canonical_surface, entity_type, domain FROM entity;"
    )
    rel_rows = client.query(
        "SELECT subject_surface, predicate, object_surface, domain, direction FROM relationship;"
    )

    ents_by_domain: dict[str, list[dict]] = {}
    for r in ent_rows:
        ents_by_domain.setdefault(r.get("domain", ""), []).append(
            {"text": r.get("canonical_surface", ""), "entity_type": r.get("entity_type", "UNKNOWN")}
        )
    rels_by_domain: dict[str, list[dict]] = {}
    for r in rel_rows:
        rels_by_domain.setdefault(r.get("domain", ""), []).append(
            carry_direction(
                {
                    "subject": r.get("subject_surface", ""),
                    "predicate": r.get("predicate", ""),
                    "object": r.get("object_surface", ""),
                },
                r,
            )
        )

    domains = set(ents_by_domain) | set(rels_by_domain)
    return {
        d: Graph(domain=d, entities=ents_by_domain.get(d, []), relationships=rels_by_domain.get(d, []))
        for d in domains
    }


def partition_graphs(client, *, domain: str, partition: PartitionSpec) -> list[Graph]:
    """Per-partition graphs (for one lens) for the cross-partition frequency guard.

    ``domain`` and ``partition`` are **required, injected** by the caller — no
    domain-string default and no physical column name in loom code (loom names neither the
    domain nor the deployment's column). One bulk query, grouped in Python by
    the injected partition column — still O(1) queries, not O(partitions).

    The column name is validated as a bare identifier before interpolation (it
    is a SurrealQL identifier, which cannot be bind-parameterized); the VALUE is
    always bound.
    """
    column = _require_identifier(partition.column)
    rows = client.query(
        f"SELECT canonical_surface, entity_type, {column} FROM entity WHERE domain = $d;",
        {"d": domain},
    )
    by_partition: dict[str, list[dict]] = {}
    for r in rows:
        key = r.get(column) or r.get("canonical_surface", "")
        by_partition.setdefault(key, []).append(
            {"text": r.get("canonical_surface", ""), "entity_type": r.get("entity_type", "UNKNOWN")}
        )
    return [
        Graph(domain=f"{domain}:{key}", entities=ents, relationships=[])
        for key, ents in sorted(by_partition.items())
    ]


def __getattr__(name: str):
    """Loud module-level miss — names what this module actually exports.

    The pre-rename, domain-flavored graph builder was deleted.
    A bare "module has no attribute" would leave the caller to go find the new
    name; this points at it.
    """
    exported = sorted(
        n for n, v in globals().items()
        if not n.startswith("_") and callable(v) and getattr(v, "__module__", "") == __name__
    )
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}; it exports: "
        f"{', '.join(exported)} — the pre-rename spellings were removed"
    )
