"""The two ISOLATED retrieval proofs (never two variables at once).

  (a) ENGINE PARITY  — legacy in-memory rank-bm25 vs SurrealDB BM25-ONLY on a
      fixed query set. Reports Recall@10 / Recall@50 for each engine (delta
      expected ~0) AND the raw top-k set overlap, so a storage/tokenization bug
      is caught here and NOT mistaken for semantic lift. The known tokenization
      difference (SurrealDB snowball-stems; the legacy regex tokenizer does not)
      is cataloged in the result.

  (b) ALGORITHMIC LIFT — SurrealDB BM25-only vs SurrealDB hybrid (BM25+vector),
      isolating the vector contribution: the recall delta is attributable to the
      vector leg alone (the storage + tokenizer are held constant).

Gold labels are resolved from the corpus world at run time (a node is relevant
to a query if its label contains a gold substring) — honest and reproducible.

**The query set is caller-supplied.** Loom used to ship a hard-coded biomedical query/gold gazetteer here, which
made the benchmark module carry real-world domain instances. It now ships an
EMPTY default: pass ``domain_spec=BenchmarkSpec(...)`` (or a JSON file via
:meth:`BenchmarkSpec.from_json`). With no spec the proofs run over zero queries
and log a WARNING — a loud, honest empty rather than a silent domain default.
See ``docs/domain-injection-config.md`` §14.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from kgspin_loom.build.world_graph import World
from kgspin_loom.stitch.naive_join import normalize_surface

logger = logging.getLogger(__name__)

#: The exact operator-visible signal that the benchmark is running with loom's
#: empty default because the caller injected no query set.
EMPTY_DEFAULT_WARNING = "No domain_spec provided; running with empty default"


@dataclass(frozen=True)
class BenchmarkQuery:
    """One benchmark probe: the query string, its gold substrings, its kind.

    ``kind`` is the caller's own label for the probe class — for example
    ``"lexical"`` (query shares a token with the gold label, so both BM25
    engines should agree → the parity proof) and ``"semantic"`` (query does NOT
    share the gold token, so the vector leg can lift recall). Loom does not
    interpret it; it is carried through to the per-query rows verbatim.
    """

    query: str
    gold: tuple[str, ...] = ()
    kind: str = ""

    @classmethod
    def from_mapping(cls, data: Mapping) -> "BenchmarkQuery":
        return cls(
            query=str(data["query"]),
            gold=tuple(str(g) for g in (data.get("gold") or ())),
            kind=str(data.get("kind") or ""),
        )


@dataclass(frozen=True)
class BenchmarkSpec:
    """The caller-injected benchmark query set — loom's default is EMPTY.

    Loom ships no queries, no gold substrings and no domain vocabulary of its
    own. A deployment
    supplies its own probe set; ``queries=()`` is a valid, honest empty that
    yields ``None`` summaries rather than a fabricated number.
    """

    queries: tuple[BenchmarkQuery, ...] = field(default_factory=tuple)

    def __bool__(self) -> bool:
        return bool(self.queries)

    def __len__(self) -> int:
        return len(self.queries)

    @classmethod
    def from_records(cls, records: Iterable[Mapping]) -> "BenchmarkSpec":
        """Build a spec from ``[{"query": ..., "gold": [...], "kind": ...}, ...]``."""
        return cls(queries=tuple(BenchmarkQuery.from_mapping(r) for r in records))

    @classmethod
    def from_json(cls, path: str | Path) -> "BenchmarkSpec":
        """Load a spec from a JSON file — a bare list, or ``{"queries": [...]}``."""
        data = json.loads(Path(path).read_text())
        records = data["queries"] if isinstance(data, Mapping) else data
        return cls.from_records(records)


#: Loom's default: no queries. Never a domain gazetteer.
EMPTY_BENCHMARK_SPEC = BenchmarkSpec()


def resolve_spec(domain_spec: "BenchmarkSpec | Iterable[Mapping] | None") -> BenchmarkSpec:
    """Coerce the caller's ``domain_spec`` to a :class:`BenchmarkSpec`.

    ``None`` → the empty default, announced at WARNING level with the exact
    line :data:`EMPTY_DEFAULT_WARNING` so an operator reading logs can tell a
    zero-query run from a genuinely zero-recall one. A raw sequence of mappings
    is accepted as a convenience for callers holding parsed JSON.
    """
    if domain_spec is None:
        logger.warning(EMPTY_DEFAULT_WARNING)
        return EMPTY_BENCHMARK_SPEC
    if isinstance(domain_spec, BenchmarkSpec):
        return domain_spec
    return BenchmarkSpec.from_records(domain_spec)


def resolve_gold(world: World, substrings: Iterable[str]) -> set[str]:
    """Node ids whose normalized label contains any gold substring."""
    subs = [normalize_surface(s) for s in substrings]
    return {
        nid for nid, n in world.nodes.items()
        if any(s in normalize_surface(n["label"]) for s in subs)
    }


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float | None:
    """Fraction of gold nodes present in the top-k. None when there is no gold."""
    if not gold:
        return None
    return len(set(retrieved[:k]) & gold) / len(gold)


def _overlap(a: list[str], b: list[str], k: int) -> float:
    sa, sb = set(a[:k]), set(b[:k])
    union = sa | sb
    return (len(sa & sb) / len(union)) if union else 1.0


def engine_parity(world: World, legacy, surreal, *, ks=(10, 50), domain_spec=None) -> dict:
    """Proof (a): legacy rank-bm25 vs SurrealDB BM25-only on the injected query set.

    ``domain_spec`` is the caller's :class:`BenchmarkSpec` (or an iterable of
    query records). ``None`` → loom's empty default, logged at WARNING.
    """
    bench = resolve_spec(domain_spec)
    per_query = []
    agg = {f"legacy_recall@{k}": [] for k in ks}
    agg.update({f"surreal_recall@{k}": [] for k in ks})
    agg.update({f"overlap@{k}": [] for k in ks})
    for spec in bench.queries:
        gold = resolve_gold(world, spec.gold)
        legacy_ids = [nid for nid, _ in legacy.query(spec.query, max(ks))]
        surreal_ids = surreal.bm25_search(spec.query, max(ks))
        row = {"query": spec.query, "kind": spec.kind, "gold_count": len(gold)}
        for k in ks:
            lr = recall_at_k(legacy_ids, gold, k)
            sr = recall_at_k(surreal_ids, gold, k)
            ov = _overlap(legacy_ids, surreal_ids, k)
            row[f"legacy_recall@{k}"] = lr
            row[f"surreal_recall@{k}"] = sr
            row[f"overlap@{k}"] = round(ov, 3)
            if lr is not None:
                agg[f"legacy_recall@{k}"].append(lr)
                agg[f"surreal_recall@{k}"].append(sr)
            agg[f"overlap@{k}"].append(ov)
        per_query.append(row)

    def _mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    summary = {key: _mean(vals) for key, vals in agg.items()}
    summary["recall_delta@10"] = (
        round((summary["surreal_recall@10"] or 0) - (summary["legacy_recall@10"] or 0), 4)
    )
    summary["recall_delta@50"] = (
        round((summary["surreal_recall@50"] or 0) - (summary["legacy_recall@50"] or 0), 4)
    )
    return {
        "proof": "engine_parity (legacy rank-bm25 vs SurrealDB BM25-only)",
        "query_count": len(bench),
        "tokenization_note": (
            "SurrealDB BM25 lowercases + snowball-stems (span_text_analyzer); the "
            "legacy regex tokenizer lowercases + stopword-filters but does NOT stem. "
            "Stemming is the expected source of any non-zero recall/overlap delta."
        ),
        "per_query": per_query,
        "summary": summary,
    }


def algorithmic_lift(world: World, surreal, *, ks=(10, 50), domain_spec=None) -> dict:
    """Proof (b): SurrealDB BM25-only vs SurrealDB hybrid (BM25+vector).

    ``domain_spec`` is the caller's :class:`BenchmarkSpec` (or an iterable of
    query records). ``None`` → loom's empty default, logged at WARNING.
    """
    bench = resolve_spec(domain_spec)
    per_query = []
    agg = {f"bm25_recall@{k}": [] for k in ks}
    agg.update({f"hybrid_recall@{k}": [] for k in ks})
    for spec in bench.queries:
        gold = resolve_gold(world, spec.gold)
        bm25_ids = surreal.bm25_search(spec.query, max(ks))
        hybrid_ids = surreal.hybrid_search(spec.query, max(ks))
        row = {"query": spec.query, "kind": spec.kind, "gold_count": len(gold)}
        for k in ks:
            br = recall_at_k(bm25_ids, gold, k)
            hr = recall_at_k(hybrid_ids, gold, k)
            row[f"bm25_recall@{k}"] = br
            row[f"hybrid_recall@{k}"] = hr
            if br is not None:
                agg[f"bm25_recall@{k}"].append(br)
                agg[f"hybrid_recall@{k}"].append(hr)
        per_query.append(row)

    def _mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    summary = {key: _mean(vals) for key, vals in agg.items()}
    for k in ks:
        summary[f"vector_lift@{k}"] = round(
            (summary[f"hybrid_recall@{k}"] or 0) - (summary[f"bm25_recall@{k}"] or 0), 4
        )
    return {
        "proof": "algorithmic_lift (SurrealDB BM25-only vs SurrealDB hybrid BM25+vector)",
        "query_count": len(bench),
        "per_query": per_query,
        "summary": summary,
    }
