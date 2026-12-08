"""Stage-1 candidate generation — the O(1) ``search_terms`` IndexScan over masters.

Stage 1: for a surface, generate master candidates via the
flattened index (``search_terms CONTAINS <surface>``), filtered to records that
ARE masters (``master_type IS NOT NULL``). This module provides:

  * :class:`InMemoryCandidateProvider` — over a synthetic fixture (disjoint test
    data), mimicking the index with exact set-membership in ``search_terms``.
  * :class:`SurrealCandidateProvider` — over an injected store client, querying the
    caller-INJECTED master tables (via :meth:`LoomClient.match_master` +
    :class:`MasterRowSpec` — loom names no master
    table or key column) and the ``unicorn_master`` entity rows, all through
    the same indexed lookup. It accepts a READ-ONLY client (the write gate;
    :class:`kgspin_loom.snapping.io.shadow_writer.ReadOnlyGuardClient`).

A candidate carries its EXACT IDENTITY KEYS (registry ids / canonical name /
strong alias — whatever key types the deployment's specs declare) tagged by
type, its SOFT terms (LLM-derived aliases, titles — fuzzy only), the full
``search_terms`` bag (for "seen" accounting), and the authoritative VARIANT
inherited on a snap.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

from kgspin_loom.snapping.matchers.base import type_compatible
from kgspin_loom.snapping.models.resolution import MasterCandidate
from kgspin_loom.snapping.normalize import normalize_for_match


class CandidateProvider(Protocol):
    def candidates(self, surface: str, *, surface_type: str = "") -> list[MasterCandidate]: ...


def search_variants(surface: str) -> list[str]:
    """The small, bounded set of index lookups candidate-gen issues for a surface.

    The flattened ``search_terms`` index stores source-cased atoms, so a surface
    with case / punctuation noise won't ``CONTAINS``-match on the raw string alone.
    Candidate-gen therefore probes a fixed handful of variants (raw / lower / upper)
    — each an O(1) IndexScan, never an O(N) table scan — and the MATCH stage does
    the precise normalized identity-key comparison. Deduped, order-stable.
    """
    raw = (surface or "").strip()
    out: list[str] = []
    for v in (raw, raw.lower(), raw.upper()):
        if v and v not in out:
            out.append(v)
    return out


# ── candidate builders (master row → MasterCandidate) ─────────────────────────
@dataclass(frozen=True)
class MasterRowSpec:
    """How one injected master table's rows become candidates — pure DATA.

    Which table holds masters, which column is the
    definitive id, which columns are Tier-0 EXACT identity keys (and under
    which key TYPE), which are fuzzy-only soft terms, and which project into
    the inherited VARIANT are all deployment vocabulary — injected here, never
    a loom literal. ``key_fields`` is ``((row_field, key_type), ...)``; a
    list-valued row field contributes every element under that key type.
    Fields shared across masters (a sponsor, a status) must NOT be key fields
    (they would false-bridge) — list them in ``soft_term_fields`` /
    ``variant_fields`` instead.
    """

    table: str
    id_field: str
    surface_field: str
    key_fields: tuple[tuple[str, str], ...] = ()
    soft_term_fields: tuple[str, ...] = ()
    variant_fields: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping) -> "MasterRowSpec":
        return cls(
            table=str(data["table"]),
            id_field=str(data["id_field"]),
            surface_field=str(data["surface_field"]),
            key_fields=tuple((str(f), str(t)) for f, t in (data.get("key_fields") or ())),
            soft_term_fields=tuple(data.get("soft_term_fields") or ()),
            variant_fields=tuple(data.get("variant_fields") or ()),
        )


def master_candidate_from_row(row: dict, spec: MasterRowSpec) -> MasterCandidate:
    """An injected master table's row → candidate, driven by its :class:`MasterRowSpec`."""
    rid = str(row.get(spec.id_field, "") or "")
    surface = row.get(spec.surface_field, "") or ""
    keys: list[tuple[str, str]] = []
    for field_name, key_type in spec.key_fields:
        value = row.get(field_name)
        values = value if isinstance(value, (list, tuple)) else [value]
        for v in values:
            if v:
                keys.append((str(v), key_type))
    soft_terms = [row.get(f) for f in spec.soft_term_fields if row.get(f)]
    variant = {f: row.get(f) for f in spec.variant_fields}
    return MasterCandidate(
        canonical_id=f"{spec.table}:{rid}", master_type=spec.table,
        canonical_surface=surface, exact_keys=keys, soft_terms=soft_terms,
        search_terms=list(row.get("search_terms") or []), variant=variant,
        extraction_method=row.get("extraction_method"),
        corroboration_status=row.get("corroboration_status"),
    )


def unicorn_candidate(row: dict) -> MasterCandidate:
    """A ``unicorn_master`` entity row → candidate.

    The canonical NAME is an exact key. The LLM-derived ALIASES are NOT strong
    aliases (LLM guesses) → they are SOFT terms (fuzzy-only), never
    Tier-0 exact keys. The inherited variant is the authoritative generated payload.
    """
    name = row.get("canonical_surface", "")
    meta = row.get("metadata") or {}
    aliases = [a for a in (meta.get("aliases") or []) if a]
    keys: list[tuple[str, str]] = []
    if name:
        keys.append((name, "name"))
    key = row.get("canonical_key") or name
    # the master's corroboration tier, tolerating a legacy key.
    cs = row.get("corroboration_status", row.get("verification_status"))
    return MasterCandidate(
        canonical_id=f"unicorn_master:{key}", master_type="unicorn_master",
        canonical_surface=name, exact_keys=keys, soft_terms=aliases,
        search_terms=list(row.get("search_terms") or []),
        extraction_method=row.get("extraction_method"),
        corroboration_status=cs,
        variant={
            "name": name, "identifier": row.get("canonical_id"),
            "legal_entity_name": meta.get("legalEntityName", ""),
            "industry": (meta.get("meta_data") or meta).get("industry", "")
            if isinstance(meta, dict) else "",
            "aliases": aliases, "corroboration_status": cs,
        },
    )


# ── in-memory provider (synthetic fixtures) ───────────────────────────────────
class InMemoryCandidateProvider:
    """Candidate-gen over an in-memory master list (synthetic / disjoint test data).

    Blocking model: a master is a candidate for ``surface`` when (a) the surface is
    an exact element of its ``search_terms`` (the raw ``CONTAINS`` contract), OR (b)
    the surface's normalized form equals a normalized term, OR (c) they share ≥1
    normalized TOKEN. (a)/(b) cover the EXACT tier; (c) is the broader token-blocking
    recall the FUZZY tier needs (a typo never exact-matches the index). Either way
    the precise snap/no-snap decision is the matcher's, not candidate-gen's.
    Type-incompatible masters are filtered out (Stage-1 ``master_type``-aware gate).

    The surface resolution is served by an INVERTED index built once per
    provider, not a per-surface linear scan over ALL masters. A whole-master build
    (``snap_world`` snaps every extracted surface) was ~O(surfaces × masters) set
    intersections — ~10^8 on a 10k-master store. The inverted index (normalized token
    → master ids, plus source-cased raw term → master ids) makes a surface touch only
    the masters that share a blocking token, preserving the (a)/(b)/(c) blocking
    SEMANTICS EXACTLY: (b) implies (c) (a full normalized term's tokens are all indexed),
    so the token postings cover (b)+(c) and the raw-term postings cover (a). Output order
    is the original master order (candidate ids are re-sorted into it), so the matcher
    sees a byte-identical candidate list.
    """

    def __init__(self, masters: Iterable[MasterCandidate], *, policy=None) -> None:
        self._masters = list(masters)
        self._policy = policy  # injected TypeCompatibilityPolicy (None → default)
        # Inverted index built ONCE. ``_token_index`` maps a normalized token
        # to the master indices whose ``search_terms`` contain that token — covering the
        # normalized-exact (b) and shared-token (c) rungs. ``_raw_index`` maps a
        # source-cased search term to the masters holding it — covering the raw (a) rung
        # for the rare surface whose normalized form is empty (all-punctuation), which the
        # token index cannot represent. Together they reproduce the old ``seen`` predicate
        # exactly, master-for-master.
        self._token_index: dict[str, set[int]] = {}
        self._raw_index: dict[str, set[int]] = {}
        for i, m in enumerate(self._masters):
            for t in m.search_terms:
                self._raw_index.setdefault(t, set()).add(i)
                for tok in normalize_for_match(t).split():
                    self._token_index.setdefault(tok, set()).add(i)

    def candidates(self, surface: str, *, surface_type: str = "") -> list[MasterCandidate]:
        raw = (surface or "").strip()
        norm = normalize_for_match(raw)
        # blocking candidate set = masters sharing ≥1 normalized token (rungs b+c) ∪
        # masters holding the raw source-cased surface as a search term (rung a). Only
        # these masters are examined — never the whole store.
        hit: set[int] = set(self._raw_index.get(raw, ()))
        for tok in norm.split():
            hit |= self._token_index.get(tok, set())
        out = []
        for i in sorted(hit):  # re-sorted into original master order (stable output)
            m = self._masters[i]
            if type_compatible(surface_type, m.master_type, policy=self._policy):
                out.append(m)
        return out

    @property
    def masters(self) -> list[MasterCandidate]:
        return list(self._masters)


# ── Surreal provider (live substrate, read-only) ──────────────────────────────
class SurrealCandidateProvider:
    """Candidate-gen over injected master tables + ``unicorn_master`` entity rows
    (read-only).

    ``table_specs`` (:class:`MasterRowSpec`, one per master table) is the
    caller-injected table/key vocabulary — loom ships an EMPTY default, so an
    un-injected provider serves only the generic ``unicorn_master`` entity rows.
    ``client`` may be a
    :class:`ReadOnlyGuardClient` — candidate-gen issues only SELECTs, so the
    write gate never trips.
    """

    def __init__(self, client, *, policy=None,
                 table_specs: Sequence[MasterRowSpec] = ()) -> None:
        self.client = client
        self._policy = policy  # injected TypeCompatibilityPolicy (None → default)
        self.table_specs = tuple(table_specs)

    def candidates(self, surface: str, *, surface_type: str = "") -> list[MasterCandidate]:
        out: dict[str, MasterCandidate] = {}
        for variant in search_variants(surface):
            for spec in self.table_specs:
                for row in self.client.match_master(variant, table=spec.table):
                    c = master_candidate_from_row(row, spec)
                    if type_compatible(surface_type, c.master_type, policy=self._policy):
                        out.setdefault(c.canonical_id, c)
            for row in self._unicorn_rows(variant):
                c = unicorn_candidate(row)
                if type_compatible(surface_type, c.master_type, policy=self._policy):
                    out.setdefault(c.canonical_id, c)
        return list(out.values())

    def _unicorn_rows(self, value: str) -> list[dict]:
        return self.client.query(
            "SELECT * FROM entity WHERE master_type = 'unicorn_master' "
            "AND search_terms CONTAINS $v ORDER BY entity_id LIMIT 50;",
            {"v": value},
        )


# ── fixture loading + the top-frequent-surface analysis ───────
def load_fixture_masters(path: str | Path) -> list[MasterCandidate]:
    """Load synthetic master candidates from the disjoint fixture JSON."""
    data = json.loads(Path(path).read_text())
    out = []
    for m in data.get("masters", []):
        out.append(MasterCandidate(
            canonical_id=m["canonical_id"], master_type=m["master_type"],
            canonical_surface=m.get("canonical_surface", ""),
            exact_keys=[tuple(k) for k in m.get("exact_keys", [])],
            soft_terms=list(m.get("soft_terms", [])),
            search_terms=list(m.get("search_terms", [])),
            variant=m.get("variant", {}),
        ))
    return out


def most_frequent_surfaces(
    masters: Iterable[MasterCandidate], *, n: int = 100
) -> list[tuple[str, int]]:
    """Top-``n`` most frequent ``search_terms`` across the master set.

    The false-bridge test set must not be a hand-picked few; the
    highest-collision-risk surfaces are the MOST FREQUENT indexed terms (shared
    attribute values like a SIC description or a trial status), and every one of
    them must zero-snap. This computes that representative set from the index.
    """
    freq: dict[str, int] = {}
    for m in masters:
        for term in set(m.search_terms):  # per-master presence, not per-occurrence
            freq[term] = freq.get(term, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:n]


def master_search_terms_from_client(client, *, tables: Sequence[str]) -> list[list[str]]:
    """Pull every master row's ``search_terms`` (for the live top-frequent analysis).

    ``tables`` is REQUIRED, caller-injected — loom names no master table."""
    out: list[list[str]] = []
    for table in tables:
        for row in client.fetch_all(table, fields="search_terms"):
            out.append(list(row.get("search_terms") or []))
    for row in client.query(
        "SELECT search_terms FROM entity WHERE master_type = 'unicorn_master';"
    ):
        out.append(list(row.get("search_terms") or []))
    return out
