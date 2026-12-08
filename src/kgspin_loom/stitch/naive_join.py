"""Naive cross-domain node join for the nascent world graph.

Ported (behavior-preserving) from an internal prototype. The algorithm is
stdlib-only and storage-agnostic — it operates over :class:`Graph` objects whose
entities/relationships may now be materialized from an injected store (see
``kgspin_loom.stitch.repository``) instead of JSON. Keeping the algorithm
byte-for-byte identical is what makes the stitcher-parity baseline a
guaranteed delta = 0: the SAME code runs over store-backed vs JSON-backed I/O.

A *graph* here is a domain extraction result with the shape produced by a
financial extraction and by a clinical extraction:

    {
      "entities": [{"text": "...", "entity_type": "..."}, ...],
      "relationships": [{"subject": "...", "predicate": "...", "object": "..."}, ...]
    }

A *node* is the pair ``(entity_type, normalized_surface)``. Two domain graphs
join on a node when both carry the same ``(shared type, normalized surface)`` —
e.g. ``(COMMERCIAL_OFFERING, "paxlovid")`` appears in the financial graph
(``pfizer inc. offers paxlovid``) and in the clinical graph
(``paxlovid treats covid-19``). That shared node is the seam of the two-hop
stitch.

Design constraints:
  * Join logic is isolated here and unit-tested independently of any demo.
  * One graph is pre-indexed by join key — lookups are O(1), the stitch is
    O(N) over the other graph's edges. No O(N*M) nested scans.
  * Predicate equivalence is explicit, caller-injected data (the
    ``predicate_mapping`` on :class:`StitchSpec` / ``canonical_predicate``),
    not magic inside the loop — and not shipped by loom.
  * Cross-graph merging is governed by an explicit, opt-in entity-resolution
    POLICY (``JoinPolicy`` + ``JoinGuard``: earned casing evidence, provenance
    allowlist, cross-partition frequency guard) — see the join-guards section.

Normalization: this module's node key folds a
deterministic English plural onto its normalized surface (``"GPUs"`` and
``"GPU"`` now share a key), via ``_key_normalize`` — a thin wrapper over the
public ``normalize_surface(..., fold_plural=True)``. Every normalize call
inside THIS module (the key builder, ``NodeIndex``, ``JoinGuard`` evidence/
frequency pooling, ``stitch_two_hop``'s join surfaces, ``near_misses``) uses
the SAME folded space, so key construction and guard lookups stay internally
consistent. The public ``normalize_surface`` itself defaults ``fold_plural``
OFF, so master-alias matching (``kgspin_loom.snapping.normalize``, which
builds on this function) is unaffected — see :func:`normalize_surface`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from kgspin_loom.relation_direction import carry_direction, is_undirected
from kgspin_loom.removed_names import REMOVED_BY, no_such_field, unexpected_kwargs
from kgspin_loom.stitch.plural import default_plural_exceptions, strip_trailing_plural

# ── predicate-equivalence mapping (caller-injected join-layer data) ───────────
#
# Two lenses may name the same edge differently (one corpus's canonical verb vs
# another's collapse verbs). That reconciliation table is DOMAIN VOCABULARY, so
# loom ships none of it: the caller
# injects a ``{raw_predicate: canonical_predicate}`` mapping (see
# :class:`StitchSpec.predicate_mapping`); with no mapping, predicates are only
# case/whitespace-normalized (the identity default — loom names no predicate).


def canonical_predicate(predicate: str, mapping: Mapping[str, str] | None = None) -> str:
    """Map a predicate to its canonical name via the caller-injected equivalence
    table; identity (strip+lower only) when no mapping is supplied."""
    p = predicate.strip().lower()
    return (mapping or {}).get(p, p)


def normalize_surface(
    text: str,
    *,
    fold_plural: bool = False,
    plural_exceptions: frozenset[str] | None = None,
) -> str:
    """Normalize an entity surface for join comparison.

    Mirrors the financial bundle's ``surface_normalization`` (lowercase,
    ampersand->and, strip trailing suffix punctuation, collapse whitespace) so
    a node minted in either domain compares equal when it should.

    ``fold_plural`` (default OFF) additionally strips a deterministic
    trailing English plural off the surface's FINAL token — see
    :func:`kgspin_loom.stitch.plural.strip_trailing_plural`. Defaulting to
    ``False`` keeps every EXISTING call site (including
    :mod:`kgspin_loom.snapping.normalize`'s master-alias matchers, which build
    on this function) byte-identical; the non-master dedup key and this
    module's own join/guard logic opt in explicitly.
    """
    surface = text.strip().lower()
    surface = surface.replace("&", " and ")
    surface = re.sub(r"\s+", " ", surface).strip()
    surface = surface.strip(" .,;:")
    if fold_plural and surface:
        tokens = surface.split(" ")
        exc = plural_exceptions if plural_exceptions is not None else default_plural_exceptions()
        tokens[-1] = strip_trailing_plural(tokens[-1], exc)
        surface = " ".join(tokens)
    return surface


def key_normalize(text: str) -> str:
    """The non-master join-KEY normalizer: base surface normalize + the
    deterministic plural fold. Distinct from the public,
    default-off :func:`normalize_surface` so master-alias matching
    (:mod:`kgspin_loom.snapping.normalize`) is UNCHANGED.

    PUBLIC: every consumer of this module's
    FOLDED artifacts — ``StitchedPath`` surfaces, ``JoinGuard.allowlist``,
    ``near_misses`` output — must compare in the SAME folded space, so the
    downstream seams (``build/world_graph._stitched_seed_ids``,
    ``build/scorer``) import this normalizer rather than re-deriving keys with
    the unfolded :func:`normalize_surface`.
    """
    return normalize_surface(text, fold_plural=True)


# Backward-compatible internal alias (pre-R2 name).
_key_normalize = key_normalize


# A node join key.
NodeKey = tuple[str, str]  # (entity_type, normalized_surface)


def _node_key(entity_type: str, surface: str) -> NodeKey:
    return (entity_type.strip().upper(), _key_normalize(surface))


def _orientations(rel: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """The ``(head, tail)`` readings of one relationship for a hop.

    A directed edge has one reading (subject → object), exactly as before. An
    UNDIRECTED edge is one fact traversable from either
    endpoint, so the join reads it both ways — it is never materialised twice.
    """
    if is_undirected(rel):
        return ((rel["subject"], rel["object"]), (rel["object"], rel["subject"]))
    return ((rel["subject"], rel["object"]),)


@dataclass
class Graph:
    """A domain extraction graph (entities + relationships)."""

    domain: str
    entities: list[dict[str, str]] = field(default_factory=list)
    relationships: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any], domain: str) -> "Graph":
        return cls(
            domain=domain,
            entities=[
                {"text": e.get("text", ""), "entity_type": e.get("entity_type", "UNKNOWN")}
                for e in data.get("entities", [])
            ],
            relationships=[
                carry_direction({
                    "subject": r.get("subject", ""),
                    "predicate": r.get("predicate", ""),
                    "object": r.get("object", ""),
                }, r)
                for r in data.get("relationships", [])
            ],
        )

    def node_keys(self) -> set[NodeKey]:
        """All distinct typed entity nodes, keyed by (type, normalized surface)."""
        return {_node_key(ent["entity_type"], ent["text"]) for ent in self.entities}


@dataclass
class NodeIndex:
    """Pre-built index of one graph's nodes, for O(1) join-key lookup."""

    by_key: dict[NodeKey, dict[str, str]] = field(default_factory=dict)
    surface_to_types: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def build(cls, graph: Graph) -> "NodeIndex":
        idx = cls()
        for ent in graph.entities:
            key = _node_key(ent["entity_type"], ent["text"])
            idx.by_key[key] = ent
            idx.surface_to_types.setdefault(key[1], set()).add(key[0])
        return idx

    def has(self, entity_type: str, surface: str) -> bool:
        return _node_key(entity_type, surface) in self.by_key

    def types_for_surface(self, surface: str) -> set[str]:
        return self.surface_to_types.get(_key_normalize(surface), set())


# ── join guards (the first entity-resolution POLICY of the world graph) ───────
#
# The defect guarded against: naive_join merges on
# (type, normalized surface) with no specificity test, so generic
# COMMERCIAL_OFFERING vocabulary ("biologics", "equity securities", "rsus")
# bridges unrelated source owners through shared category nouns.
# Two guards, both explicit data/rules, both opt-in via a `guard=` parameter so
# existing callers are untouched until they adopt the policy:
#
#   T1 earned evidence — a surface may act as a cross-lens/cross-partition JOIN
#      KEY only if some raw occurrence carries intrinsic casing evidence, OR the
#      surface appears in a caller-supplied provenance allowlist (gazetteer).
#      Evidence-less surfaces still render as nodes; they just don't MERGE.
#   T2 cross-partition frequency — a guarded-type surface appearing in > K distinct
#      source graphs (default K=2) is category vocabulary, not a product —
#      excluded as a join key regardless of casing ("Biologics" appears in every
#      pharma 10-K). Exclusions are emitted with counts (`generic_exclusions`)
#      so callers can SHOW the policy working (near-miss transparency pattern).

# Local copy of core's camelCase detector (slug_fan_out.CAMELCASE_TRANSITION_RE,
# core 788b49e). Implemented here because this module is stdlib-only and must
# stay importable without kgspin-core.
CAMELCASE_TRANSITION_RE = re.compile(r"[a-z][A-Z]")


def has_intrinsic_casing_evidence(text: str) -> bool:
    """Does the raw surface carry casing evidence of being a named entity?

    Mirrors the rule shape of core's earned-exemption check
    (``entity_filters.has_intrinsic_casing_evidence``, core 788b49e):

    - camelCase / PascalCase transition on ANY token (iPhone, eBay);
    - ALLCAPS token of >= 3 chars on ANY token (EPYC, REMICADE);
    - single-token surface: a capitalized token (Paxlovid, Comirnaty);
    - multi-token surface: a capitalized NON-INITIAL token (Prolene Hernia
      System). A capitalized FIRST token alone could be sentence-positional
      ("Equity securities", "Cash and cash equivalents").

    Divergence from core, documented: core resolves the cap-initial-only
    multi-token shape with the in-document truecasing ratio oracle and fails
    OPEN when the document is missing. The join layer has no document, and the
    cap-initial generic residue is exactly the defect being guarded — so that
    shape fails CLOSED here.
    """
    tokens = text.strip().split()
    if not tokens:
        return False

    for tok in tokens:
        if CAMELCASE_TRANSITION_RE.search(tok):
            return True
        if len(tok) >= 3 and tok.isupper() and any(c.isalpha() for c in tok):
            return True

    if len(tokens) == 1:
        return tokens[0][:1].isupper()

    return any(t[:1].isupper() for t in tokens[1:])


@dataclass(frozen=True)
class JoinPolicy:
    """Caller-tunable join policy (explicit data, not heuristics in the loop).

    ``provenance_allowlist`` — surfaces with gazetteer provenance (the
    deployment passes them); matched on normalized surface; beats BOTH guards:
    curated provenance outranks casing evidence and the frequency heuristic (a
    real brand named in many source owners' documents — e.g. a supplier naming
    a product it resells — is still one real product).

    ``frequency_k`` — a guarded-type surface in > K distinct source graphs is
    category vocabulary (default K=2).

    ``frequency_guard_types`` — entity types the frequency guard applies to.

    Tuning K: the
    default K=2 suits cross-LENS joins, where a brand legitimately appears in a
    couple of graphs per lens. For cross-PARTITION joins WITHIN one lens, the
    guarded surfaces are partition-specific by nature — something two unrelated
    partitions both claim is category vocabulary — so tune K=1 there and let
    genuinely shared brands enter via the provenance allowlist (which beats the
    frequency guard)::

        guard = JoinGuard.build(
            partition_graphs,
            policy=JoinPolicy(
                frequency_k=1,  # cross-partition: any 2+ partition surface is generic
                provenance_allowlist=frozenset(gazetteer_surfaces),
            ),
            frequency_sources=partition_graphs,
        )
    """

    provenance_allowlist: frozenset[str] = frozenset()
    frequency_k: int = 2
    # Entity types the frequency guard applies to — DOMAIN vocabulary, so loom
    # ships an EMPTY default (guard applies to nothing until the caller injects
    # its guarded types).
    frequency_guard_types: frozenset[str] = frozenset()


def surface_graph_frequency(
    graphs: Sequence[Graph],
    *,
    guard_types: Iterable[str],
) -> dict[str, int]:
    """Per normalized surface: in how many distinct source graphs does it appear
    typed as a guarded type? Single O(total entities) pre-pass —
    each graph contributes its surface SET once; no per-surface rescans.
    """
    wanted = {t.strip().upper() for t in guard_types}
    counts: dict[str, int] = {}
    for graph in graphs:
        surfaces = {
            _key_normalize(e["text"])
            for e in graph.entities
            if e["entity_type"].strip().upper() in wanted
        }
        for s in surfaces:
            counts[s] = counts.get(s, 0) + 1
    return counts


@dataclass
class JoinGuard:
    """Built once per join call from the source graphs; O(1) `allows` lookups.

    ``evidence`` — normalized surface -> True iff ANY raw occurrence across the
    evidence sources earns intrinsic casing evidence. Pooling across sources is
    deliberate: the financial reference graphs store surfaces lowercased
    (casing destroyed at extraction), so a brand's casing evidence typically
    arrives from the clinical side ("Paxlovid" earns the merge for the
    financial "paxlovid" node).

    ``generic_exclusions`` — normalized surface -> distinct-source-graph count,
    for guarded-type surfaces over the policy's K (the emitted policy output).
    """

    policy: JoinPolicy = field(default_factory=JoinPolicy)
    allowlist: frozenset[str] = frozenset()  # normalized provenance surfaces
    evidence: dict[str, bool] = field(default_factory=dict)
    generic_exclusions: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        evidence_sources: Sequence[Graph],
        *,
        policy: JoinPolicy | None = None,
        frequency_sources: Sequence[Graph] | None = None,
    ) -> "JoinGuard":
        """Build the guard in one linear pass over the sources.

        ``evidence_sources`` — every graph whose raw surfaces may earn casing
        evidence (typically all graphs being joined).
        ``frequency_sources`` — the per-partition source graphs the frequency
        guard counts over (one graph per source owner). ``None``
        disables the frequency guard (e.g. single-source callers).
        """
        policy = policy or JoinPolicy()
        allowlist = frozenset(
            _key_normalize(s) for s in policy.provenance_allowlist
        )

        evidence: dict[str, bool] = {}

        def _earn(raw: str) -> None:
            s = _key_normalize(raw)
            if not evidence.get(s):
                evidence[s] = has_intrinsic_casing_evidence(raw)

        for graph in evidence_sources:
            for ent in graph.entities:
                _earn(ent["text"])
            for rel in graph.relationships:
                _earn(rel["subject"])
                _earn(rel["object"])

        generic_exclusions: dict[str, int] = {}
        if frequency_sources is not None:
            counts = surface_graph_frequency(
                frequency_sources, guard_types=policy.frequency_guard_types
            )
            generic_exclusions = {
                s: n for s, n in counts.items() if n > policy.frequency_k
            }

        return cls(
            policy=policy,
            allowlist=allowlist,
            evidence=evidence,
            generic_exclusions=generic_exclusions,
        )

    def allows(self, entity_type: str, surface: str) -> bool:
        """May this surface act as a join key? (policy order documented above)"""
        return self.block_reason(entity_type, surface) is None

    def block_reason(self, entity_type: str, surface: str) -> str | None:
        """``None`` if the surface may join; otherwise the policy reason —
        the transparency hook for blocked-merge reporting and demos."""
        s = _key_normalize(surface)
        if s in self.allowlist:
            return None  # gazetteer provenance beats both guards
        if (
            entity_type.strip().upper() in self.policy.frequency_guard_types
            and s in self.generic_exclusions
        ):
            return (
                f"frequency-guard: in {self.generic_exclusions[s]} source "
                f"graphs (> K={self.policy.frequency_k}) — category vocabulary"
            )
        if not self.evidence.get(s, False):
            return "earned-evidence: no casing evidence in any raw occurrence"
        return None


@dataclass
class JoinStatistics:
    """Cross-domain merge counts, keyed by shared entity type."""

    merges_by_type: dict[str, int] = field(default_factory=dict)
    merged_surfaces: dict[str, list[str]] = field(default_factory=dict)
    # Shared nodes a JoinGuard refused to merge: type -> [(surface, reason)].
    # Empty when no guard is passed (legacy behavior). Near-miss transparency:
    # blocked merges are reported, not silently dropped.
    blocked_merges: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    @property
    def total_merges(self) -> int:
        return sum(self.merges_by_type.values())


def join_statistics(
    graph_a: Graph,
    graph_b: Graph,
    *,
    guard: JoinGuard | None = None,
) -> JoinStatistics:
    """Count nodes shared by both graphs, grouped by (shared) entity type.

    ``graph_a`` is pre-indexed; the scan is O(|graph_b nodes|). With a
    ``guard``, a shared node merges only if the guard allows the surface as a
    join key; refused merges land in ``blocked_merges`` with the policy reason.
    """
    index = NodeIndex.build(graph_a)
    stats = JoinStatistics()
    seen: set[NodeKey] = set()
    for key in graph_b.node_keys():
        if key in seen:
            continue
        if key in index.by_key:
            seen.add(key)
            etype, surface = key
            reason = guard.block_reason(etype, surface) if guard else None
            if reason is not None:
                stats.blocked_merges.setdefault(etype, []).append((surface, reason))
                continue
            stats.merges_by_type[etype] = stats.merges_by_type.get(etype, 0) + 1
            stats.merged_surfaces.setdefault(etype, []).append(surface)
    for surfaces in stats.merged_surfaces.values():
        surfaces.sort()
    for blocked in stats.blocked_merges.values():
        blocked.sort()
    return stats


@dataclass(frozen=True)
class StitchSpec:
    """The caller-injected two-hop stitch vocabulary.

    Loom ships NO domain default for any field: which entity type bridges,
    which predicates form the two hops, which types seed the serialized view
    and which types the frequency guard watches are all DOMAIN VOCABULARY the
    deployment injects. ``from_dict`` lets the values travel
    as corpus-manifest / join-spec DATA (``manifest["stitch_spec"]``).
    """

    bridge_type: str        # entity type of the shared middle node
    seed_type: str          # entity type of the left-hop subject
    target_type: str        # entity type of the right-hop object
    left_predicate: str     # canonical predicate of the left (subject) hop
    right_predicate: str    # canonical predicate of the right (object) hop
    predicate_mapping: Mapping[str, str] = field(default_factory=dict)
    frequency_guard_types: frozenset[str] = frozenset()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StitchSpec":
        return cls(
            bridge_type=str(data["bridge_type"]).strip().upper(),
            seed_type=str(data["seed_type"]).strip().upper(),
            target_type=str(data["target_type"]).strip().upper(),
            left_predicate=str(data["left_predicate"]).strip().lower(),
            right_predicate=str(data["right_predicate"]).strip().lower(),
            predicate_mapping={
                str(k).strip().lower(): str(v).strip().lower()
                for k, v in (data.get("predicate_mapping") or {}).items()
            },
            frequency_guard_types=frozenset(
                str(t).strip().upper() for t in (data.get("frequency_guard_types") or ())
            ),
        )


#: The canonical stitched-path wire fields. A payload carrying none of them is
#: rejected loudly by :meth:`StitchedPath.from_wire` rather than silently
#: deserializing to empty surfaces — which is what a payload still written in
#: the pre-rename names (removed) would otherwise do.
STITCHED_PATH_WIRE_FIELDS = (
    "seed",
    "left_predicate",
    "bridge",
    "bridge_key",
    "bridge_display",
    "right_predicate",
    "target",
)


@dataclass
class StitchedPath:
    """A two-hop cross-domain path through a shared bridge-typed node.

    Field names are STRUCTURAL, never domain-flavored:
    ``seed --left_predicate-->
    bridge --right_predicate--> target``. The pre-rename, domain-flavored
    attribute names were deleted outright; reading one now
    raises an :class:`AttributeError` that names the canonical fields.

    ``bridge`` is the FOLDED join key (the surface both graphs agreed on in key
    space — every downstream consumer must compare it via
    :func:`key_normalize`, never the unfolded ``normalize_surface``).
    ``bridge_display`` is the representative REAL (unfolded, normalized)
    surface from the left graph's edge, for rendering/serialization — the
    pre-fold payload behavior ("chips" displays as "chips", not "chip").
    """

    seed: str            # left-hop subject (seed-typed)
    left_predicate: str  # left-hop canonical predicate
    bridge: str          # shared bridge node surface — FOLDED join key
    right_predicate: str  # right-hop canonical predicate
    target: str          # right-hop object (target-typed)
    bridge_display: str = ""  # representative unfolded surface ("" → bridge)

    def __getattr__(self, name: str):  # pragma: no cover - error path only
        raise no_such_field(self, name)

    @classmethod
    def from_wire(cls, payload: Mapping) -> "StitchedPath":
        """Build from a wire payload written in the canonical names.

        The serialized shape (:meth:`as_wire`) carries the fold key as
        ``bridge_key`` and the display surface as ``bridge``, so when both are
        present they are read back into ``bridge`` / ``bridge_display``
        respectively. With only ``bridge``, that single surface is the key.

        A non-empty payload carrying NONE of
        :data:`STITCHED_PATH_WIRE_FIELDS` is rejected with a ``ValueError``
        listing them: that is the shape a consumer still emitting the removed
        pre-rename names produces, and reading it as an all-empty path would be
        a silent data loss.

        The compact wire shape carries no hop predicates (they are stitch
        vocabulary the consumer already holds on its ``StitchSpec``), so a
        payload without them yields empty predicates — ``as_wire()`` round-trips
        the four path surfaces, not ``rendered``.
        """
        data = dict(payload)
        if data and not (set(data) & set(STITCHED_PATH_WIRE_FIELDS)):
            raise ValueError(
                f"stitched-path wire payload carries none of the canonical "
                f"fields {list(STITCHED_PATH_WIRE_FIELDS)}; got "
                f"{sorted(data)} — {REMOVED_BY}"
            )
        bridge = str(data.get("bridge", ""))
        bridge_key = str(data.get("bridge_key") or "")
        display = str(data.get("bridge_display") or "")
        if bridge_key and not display:
            display = bridge
        return cls(
            seed=str(data.get("seed", "")),
            left_predicate=str(data.get("left_predicate", "")),
            bridge=bridge_key or bridge,
            right_predicate=str(data.get("right_predicate", "")),
            target=str(data.get("target", "")),
            bridge_display=display,
        )

    def as_wire(self) -> dict:
        """The canonical serialized shape (what ``resolve_view`` emits).

        ``bridge`` carries the REAL (unfolded) display surface — the pre-fold
        display contract — and the folded join key rides
        along as ``bridge_key`` for consumers that join on it.
        """
        return {
            "seed": self.seed,
            "bridge": self.bridge_display or self.bridge,
            "bridge_key": self.bridge,
            "target": self.target,
            "rendered": self.render(),
        }

    def render(self) -> str:
        return (
            f"{self.seed} —{self.left_predicate}→ "
            f"{self.bridge_display or self.bridge} "
            f"—{self.right_predicate}→ {self.target}"
        )


def stitch_two_hop(
    left: Graph,
    right: Graph,
    *,
    bridge_type: str,
    left_predicate: str | None = None,
    right_predicate: str | None = None,
    guard: JoinGuard | None = None,
    predicate_mapping: Mapping[str, str] | None = None,
    **removed: Any,
) -> list[StitchedPath]:
    """Stitch ``seed --left_predicate--> bridge --right_predicate--> target`` paths.

    Hop 1 comes from the ``left`` graph (edges whose predicate canonicalizes to
    ``left_predicate`` through the caller's ``predicate_mapping``). Hop 2 comes
    from the ``right`` graph (``right_predicate`` edges). The two join on the
    shared, key-normalized (plural-folded) bridge surface.

    ``bridge_type`` / ``left_predicate`` / ``right_predicate`` are REQUIRED —
    loom ships no domain default; supply them from a
    :class:`StitchSpec`. The pre-rename, domain-flavored spellings of the two
    hop kwargs were removed; passing one raises a
    ``TypeError`` naming the canonical parameters.

    The right-graph edges are pre-indexed by key-normalized subject surface,
    so the scan over left-graph edges is O(N) with O(1) lookups.

    With a ``guard``, the shared bridge surface is a cross-domain join key
    and must pass the guard (earned evidence / provenance / frequency) for the
    path to stitch.
    """
    if removed:
        raise unexpected_kwargs(
            "stitch_two_hop", removed, ("left_predicate", "right_predicate")
        )
    if left_predicate is None or right_predicate is None:
        raise TypeError(
            "left_predicate and right_predicate are required — loom ships no "
            "domain default; supply them from a StitchSpec"
        )
    # Pre-index right-hop edges by normalized bridge (subject) surface —
    # the JOIN key, so it uses the plural-folded normalizer.
    right_by_bridge: dict[str, list[str]] = {}
    for rel in right.relationships:
        if canonical_predicate(rel["predicate"], predicate_mapping) != right_predicate:
            continue
        for head, tail in _orientations(rel):
            bridge = key_normalize(head)
            right_by_bridge.setdefault(bridge, []).append(normalize_surface(tail))

    # Which left-graph bridge surfaces are actually typed as the bridge type?
    bridge_surfaces = {
        key_normalize(e["text"])
        for e in left.entities
        if e["entity_type"].strip().upper() == bridge_type
    }

    paths: list[StitchedPath] = []
    for rel in left.relationships:
        if canonical_predicate(rel["predicate"], predicate_mapping) != left_predicate:
            continue
        # (seed, bridge) readings — one for a directed edge, both for an undirected one.
        for seed_raw, bridge_raw in _orientations(rel):
            bridge = key_normalize(bridge_raw)
            # Require the left object to be a bridge-typed node (precision: do
            # not stitch through edges whose object is a stray non-bridge node).
            # Strict: if the object is not in the typed bridge set, skip.
            if bridge not in bridge_surfaces:
                continue
            # The bridge surface is the cross-domain join key — the guard's policy
            # (earned evidence / provenance allowlist / frequency) applies here.
            if guard is not None and not guard.allows(bridge_type, bridge):
                continue
            targets = right_by_bridge.get(bridge)
            if not targets:
                continue
            seed = normalize_surface(seed_raw)
            for target in targets:
                paths.append(StitchedPath(
                    seed=seed,
                    left_predicate=left_predicate,
                    bridge=bridge,
                    right_predicate=right_predicate,
                    target=target,
                    # the real (unfolded) surface of the edge that stitched — the
                    # display form the serialized payload carries.
                    bridge_display=normalize_surface(bridge_raw),
                ))

    # Deterministic, de-duplicated output (keyed in FOLDED space so a plural
    # and singular raw edge to the same target stay one path).
    unique = {(p.seed, p.bridge, p.target): p for p in paths}
    return [unique[k] for k in sorted(unique)]


@dataclass
class NearMiss:
    """A surface that should plausibly join but does not under exact match.

    ``right_surface`` is the right-graph bridge surface that failed to join;
    ``candidate_left_surface`` is the left-graph bridge surface it resembles.
    The pre-rename, domain-flavored attribute names were removed outright;
    reading one raises an :class:`AttributeError` naming these
    canonical fields.
    """

    right_surface: str
    candidate_left_surface: str
    reason: str

    def __getattr__(self, name: str):  # pragma: no cover - error path only
        raise no_such_field(self, name)


def near_misses(
    left: Graph,
    right: Graph,
    *,
    bridge_type: str,
    right_predicate: str | None = None,
    predicate_mapping: Mapping[str, str] | None = None,
    **removed: Any,
) -> list[NearMiss]:
    """Right-graph bridge-node surfaces that did NOT exactly join a left-graph
    bridge surface but fuzzily resemble one — the world-graph entity-resolution
    backlog (token-subset or suffix/substring overlap), not a failure.

    ``bridge_type`` / ``right_predicate`` are REQUIRED (no domain
    default); the pre-rename, domain-flavored
    spelling of ``right_predicate`` was removed and passing it
    raises a ``TypeError`` naming the canonical parameter. Output surfaces are
    in the FOLDED key space; compare via :func:`key_normalize` downstream.
    """
    if removed:
        raise unexpected_kwargs("near_misses", removed, ("right_predicate",))
    if right_predicate is None:
        raise TypeError(
            "right_predicate is required — loom ships no domain default; "
            "supply it from a StitchSpec"
        )

    left_bridges = sorted({
        key_normalize(e["text"])
        for e in left.entities
        if e["entity_type"].strip().upper() == bridge_type
    })
    left_set = set(left_bridges)

    right_bridges = sorted({
        key_normalize(head)
        for rel in right.relationships
        if canonical_predicate(rel["predicate"], predicate_mapping) == right_predicate
        for head, _ in _orientations(rel)
    })

    # Hoist candidate tokenization out of the inner loop:
    # cand_tokens is invariant across probes, so tokenize each left-graph bridge
    # ONCE here instead of |probes| times inside the nested scan. Pure perf hoist —
    # the produced near-misses are byte-identical to the un-hoisted version.
    cand_token_sets = [(cand, set(cand.split())) for cand in left_bridges]

    misses: list[NearMiss] = []
    for probe in right_bridges:
        if probe in left_set:
            continue  # exact join — not a near miss
        if len(probe) < 4:
            continue  # too short to fuzzy-match without spurious substring hits
        probe_tokens = set(probe.split())
        for cand, cand_tokens in cand_token_sets:
            if not probe_tokens or not cand_tokens:
                continue
            if probe in cand or cand in probe:
                misses.append(NearMiss(probe, cand, "substring overlap"))
                break
            shared = probe_tokens & cand_tokens
            if shared and (probe_tokens <= cand_tokens or cand_tokens <= probe_tokens):
                misses.append(NearMiss(probe, cand, f"token-subset on {sorted(shared)}"))
                break
    return misses
