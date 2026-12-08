"""Port-backed candidate generation — masters indexed IN-MEMORY off the bulk read.

Stage-1 candidate generation, re-homed onto the DB-agnostic
``GraphStore`` port. The older path read masters with raw SurQL
(:class:`~kgspin_loom.snapping.candidates.SurrealCandidateProvider`); this module
retires that for the snap path and instead:

  1. Issues the **one sanctioned whole-graph bulk read** — ``store.query(GraphQuery())``
     — exactly like :meth:`AssemblyIndex.from_store`. No per-surface port call
     (``GraphQuery.surface`` is for the single-surface *search*, not snapping);
     no N+1.
  2. Indexes the ``master_only`` nodes from that one :class:`GraphView` into
     :class:`MasterCandidate`s ONCE, then resolves every surface in-memory by
     delegating to :class:`~kgspin_loom.snapping.candidates.InMemoryCandidateProvider`.

The load-bearing piece is :func:`entity_to_master_candidate` — the
``Entity → MasterCandidate`` mapping (it retires the dict-row path):

  * ``entity_id`` IS the mastered ``canonical_id`` a surface snaps to (ER is
    upstream of the port; loom does read-time canonicalization
    over that id, never a re-master).
  * **Exact identity keys** come from the kinded ``alias_entries``: ``ticker`` /
    ``cik`` / ``nct_id`` map to numeric/authoritative exact keys; ``legal_name`` is
    a strong alias; the canonical ``name`` is an ``exact:name`` key. These are the
    LIVE EXACT tier (incl. the name/alias path private-company masters ride).
  * **Soft terms** (fuzzy-only) are the informal aliases (``aka`` and any other
    kind) — LLM-guessed surfaces never become Tier-0 exact keys.
  * The inherited **VARIANT** is the master's ``metadata`` bag; the **birth-label**
    ``extraction_method`` rides along so the bridged view can render AXIS-B trust.
"""

from __future__ import annotations

from typing import Iterable

from kgspin_loom.snapping.candidates import InMemoryCandidateProvider
from kgspin_loom.snapping.models.resolution import MasterCandidate

# Kinded-alias → exact-identity-key TYPE. A kind on this map is an EXACT identity
# key (the live EXACT tier); every OTHER kind (``aka`` and friends) is a soft term
# (fuzzy-only). Loom ships ONLY its generic kinds (``legal_name`` → ``strong_alias``
# so a registered legal name is a live ``exact:strong_alias`` snap); the
# deployment's registry-grade kinds (exchange symbols, registry ids, …) are
# DOMAIN vocabulary and arrive via the caller's ``alias_map`` injection
# (:class:`~kgspin_loom.engine.merge_policy.MergePolicy.alias_map`).
ALIAS_KIND_TO_KEY_TYPE: dict[str, str] = {
    "legal_name": "strong_alias",
    "strong_alias": "strong_alias",
}


def _alias_pairs(
    entity, alias_map: dict[str, str] | None = None
) -> tuple[list[tuple[str, str]], list[str]]:
    """Split an Entity's kinded aliases into (exact identity keys, soft terms).

    Prefers the richer ``alias_entries`` (kinded VOs — the port's source of truth);
    falls back to the bare ``aliases`` tuple (every bare alias is a soft term, since
    it carries no kind to license an exact key). Order-stable, de-duplicated.

    ``alias_map`` is the kind→key-type table (policy-supplied, not hardcoded).
    ``None`` → the default ``ALIAS_KIND_TO_KEY_TYPE`` fixture, so existing callers are
    unchanged; a caller (via :class:`~kgspin_loom.engine.merge_policy.MergePolicy`) may
    inject its own kinds.
    """
    amap = ALIAS_KIND_TO_KEY_TYPE if alias_map is None else alias_map
    exact: list[tuple[str, str]] = []
    soft: list[str] = []
    seen_exact: set[tuple[str, str]] = set()
    seen_soft: set[str] = set()
    entries = tuple(getattr(entity, "alias_entries", ()) or ())
    if entries:
        for a in entries:
            surface = (getattr(a, "surface", "") or "").strip()
            if not surface:
                continue
            kind = (getattr(a, "kind", "") or "").strip().lower()
            key_type = amap.get(kind)
            if key_type is not None:
                pair = (surface, key_type)
                if pair not in seen_exact:
                    seen_exact.add(pair)
                    exact.append(pair)
            elif surface not in seen_soft:
                seen_soft.add(surface)
                soft.append(surface)
    else:
        for surface in (getattr(entity, "aliases", ()) or ()):
            s = (surface or "").strip()
            if s and s not in seen_soft:
                seen_soft.add(s)
                soft.append(s)
    return exact, soft


def entity_to_master_candidate(
    entity, *, alias_map: dict[str, str] | None = None
) -> MasterCandidate | None:
    """Map a port ``Entity`` master node to a :class:`MasterCandidate`.

    Returns ``None`` for a NON-master node (``master_type is None``) — only mastered
    nodes are snap targets. The canonical ``name`` is always an ``exact:name`` key;
    kinded aliases contribute their exact keys / soft terms
    (:func:`_alias_pairs`, gated by the policy-supplied ``alias_map``).
    ``search_terms`` (the "seen" bag) is the union of the canonical surface + every
    alias surface, so a generic attribute value that is only a soft term is still
    *retrieved* and then ACTIVELY rejected by the matcher (never silently missed).
    """
    master_type = getattr(entity, "master_type", None)
    if not master_type:
        return None
    eid = (getattr(entity, "entity_id", "") or "").strip()
    name = (getattr(entity, "name", "") or "").strip()
    exact, soft = _alias_pairs(entity, alias_map)
    keys: list[tuple[str, str]] = []
    if name:
        keys.append((name, "name"))
    keys.extend(exact)
    search_terms: list[str] = []
    for t in [name, *[s for s, _ in exact], *soft]:
        if t and t not in search_terms:
            search_terms.append(t)
    metadata = getattr(entity, "metadata", None) or {}
    variant = dict(metadata)
    return MasterCandidate(
        canonical_id=eid,
        master_type=master_type,
        canonical_surface=name or eid,
        exact_keys=keys,
        soft_terms=soft,
        search_terms=search_terms,
        variant=variant,
        extraction_method=getattr(entity, "extraction_method", None),
        # the master's MUTABLE corroboration tier — the authoritative
        # AXIS-B trust signal the bridged view renders inherited fields off.
        corroboration_status=getattr(entity, "corroboration_status", None),
    )


def index_masters(
    view, *, alias_map: dict[str, str] | None = None
) -> list[MasterCandidate]:
    """Index every ``master_only`` node in a :class:`GraphView` → candidates (once).

    Skips non-master nodes. This is the ``master_only`` index, built ONCE from the bulk read, not per-surface. Blocking completeness on the
    identity key falls out: every identity-key holder in the graph is present, so
    the matcher's ambiguous-collision guard sees the full set.
    ``alias_map`` is the policy-supplied kind→key-type table threaded into
    each candidate; ``None`` → the default fixture.
    """
    out: list[MasterCandidate] = []
    for e in getattr(view, "entities", ()):  # GraphView.entities
        cand = entity_to_master_candidate(e, alias_map=alias_map)
        if cand is not None:
            out.append(cand)
    return out


class PortCandidateProvider:
    """Candidate-gen over the injected ``GraphStore`` — in-memory off ONE bulk read.

    Conforms to the ``CandidateProvider`` Protocol (``candidates(surface,
    surface_type=...)``). It holds NO query string and issues NO per-surface port
    call: at construction it does a single ``store.query(GraphQuery())``, indexes the
    masters once, and delegates all surface resolution to the in-memory provider.
    Reuses :class:`InMemoryCandidateProvider` verbatim (the same blocking + match
    contract the older path calibrated) — only the candidate SOURCE changed (port, not SurQL).
    """

    def __init__(self, store, *, policy=None, alias_map=None) -> None:
        from kgspin_interface.graph_store import GraphQuery

        # the single sanctioned unbounded whole-graph read (no N+1; same call
        # AssemblyIndex.from_store relies on). master_only filtering is done in the
        # in-memory index so candidate-gen works against any conforming adapter,
        # even one that ignores the master_only query hint.
        view = store.query(GraphQuery())
        self._masters = index_masters(view, alias_map=alias_map)
        self._inner = InMemoryCandidateProvider(self._masters, policy=policy)

    @classmethod
    def from_view(cls, view, *, policy=None, alias_map=None) -> "PortCandidateProvider":
        """Build directly from an already-read :class:`GraphView` (no store call).

        ``alias_map`` lets the caller inject its kind→key-type table.
        """
        self = cls.__new__(cls)
        self._masters = index_masters(view, alias_map=alias_map)
        self._inner = InMemoryCandidateProvider(self._masters, policy=policy)
        return self

    def candidates(self, surface: str, *, surface_type: str = "") -> list[MasterCandidate]:
        return self._inner.candidates(surface, surface_type=surface_type)

    @property
    def masters(self) -> list[MasterCandidate]:
        return list(self._masters)


def candidates_from_iterable(entities: Iterable) -> list[MasterCandidate]:
    """Build candidates from a raw iterable of port ``Entity`` objects (test seam)."""
    out: list[MasterCandidate] = []
    for e in entities:
        c = entity_to_master_candidate(e)
        if c is not None:
            out.append(c)
    return out
