"""BRIDGE-GAP primitives — components, gap report, admission simulation, gain tag.

loom stays DOMAIN-BLIND: every primitive here is a mechanism over the
existing :class:`~kgspin_loom.engine.assembly.AssemblyIndex` (union-find over
``by_canonical_key``, document-frequency thresholds) — zero domain content, and loom
never fetches (a gap is reported, never resolved by loom itself).

Four primitives, in dependency order:

* :func:`components` — union-find over the inverted bridge index, labeling every
  MATERIALIZED source-graph with its connected-component id.
* :func:`bridge_gap_report` — for N≥2 components, ranked boundary-entity pairs
  per component-pair (non-hub, top-K by specificity + the obviousness scorer's
  technical-bridge signal); for the N=1 REQUIRED degeneration, frontier-expansion
  targets + within-component near-miss pairs — the same candidate-set primitive, not
  a special case.
* :func:`simulate_admission` — a candidate's cheaply-detected (snippet/title
  grain) entity keys, checked against the ALREADY-COMPUTED component labeling: which
  components would this candidate touch, and how many would it merge. A PRECISION
  gate (admit high scorers) — callers must never treat a low score as a recall
  rejection (snippet detection is lossy).
* :func:`tag_admission_on_resume` — at the needs_fetch/resume
  seam (:func:`kgspin_loom.engine.service.grow_live` registers the gap;
  :meth:`~kgspin_loom.engine.assembly.AssemblyIndex.from_store` re-assembles once the
  caller fetches it), tag the freshly-materialized source-graph by the ACTUAL
  connectivity delta it produced against the PRE-materialization component labeling.
  Reuses :func:`simulate_admission` — no new seam invented.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from kgspin_loom.engine.assembly import AssemblyIndex
from kgspin_loom.engine.config import BridgeGapConfig

# -- admission-tag vocabulary -----------------------------------------------------
BRIDGE_POSITIVE = "bridge_positive"        # merged >=2 previously-disjoint components
IN_COMPONENT_ONLY = "in_component_only"    # extended exactly one existing component
BRIDGE_NEUTRAL = "bridge_neutral"          # touched no existing component (isolated)


# ---------------------------------------------------------------------------
# union-find (no existing implementation in the codebase — genuinely new primitive)
# ---------------------------------------------------------------------------


class _UnionFind:
    """Disjoint-set over hashable ids, path-compressed + union-by-rank."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._rank: dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self._parent:
            self._parent[x] = x
            self._rank[x] = 0

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1


@dataclass(frozen=True)
class ComponentLabeling:
    """The result of :func:`components`: every materialized source-graph's label.

    ``label_of`` / ``members`` cover ONLY materialized source-graphs
    (:attr:`AssemblyIndex.source_graphs`) — a pending (un-fetched) atom is a gap to
    expand INTO, never a component member (mirrors
    :meth:`AssemblyIndex.seed_source_graphs`'s materialized-only contract). Labels are
    small non-negative ints assigned in a DETERMINISTIC order (sorted by each
    component's lexicographically-smallest member id) so the labeling is reproducible
    across runs on the same index, never DB/dict-iteration-order dependent.
    """

    label_of: dict[str, int] = field(default_factory=dict)
    members: dict[int, frozenset[str]] = field(default_factory=dict)
    n_components: int = 0

    def component_of(self, source_graph_id: str) -> int | None:
        return self.label_of.get(source_graph_id)


def components(index: AssemblyIndex) -> ComponentLabeling:
    """Union-find over ``by_canonical_key``: label every source-graph's component.

    Two materialized source-graphs are unioned iff they both hold the same bridge key
    (a pending/un-fetched holder never unions — it has no content to share). O(sum of
    postings) — one pass over ``by_canonical_key``, never an O(N²) pairwise scan of
    source-graphs (the same discipline as :meth:`AssemblyIndex.bridges_for`).
    """
    uf = _UnionFind()
    sgids = sorted(index.source_graphs)
    for sgid in sgids:
        uf.add(sgid)
    for holders in index.by_canonical_key.values():
        materialized = sorted(h for h in holders if h in index.source_graphs)
        for other in materialized[1:]:
            uf.union(materialized[0], other)

    roots = sorted({uf.find(s) for s in sgids})
    root_to_label = {root: label for label, root in enumerate(roots)}
    label_of = {s: root_to_label[uf.find(s)] for s in sgids}
    raw_members: dict[int, list[str]] = {}
    for sgid, label in label_of.items():
        raw_members.setdefault(label, []).append(sgid)
    members = {label: frozenset(v) for label, v in raw_members.items()}
    return ComponentLabeling(label_of=label_of, members=members, n_components=len(roots))


# ---------------------------------------------------------------------------
# BRIDGE-GAP report (boundary-entity ranking + N=1 degeneration)
# ---------------------------------------------------------------------------


def _specificity(document_frequency: int) -> float:
    """Rarity of a bridge key, mirroring
    :func:`kgspin_loom.engine.scoring.obviousness._specificity` (kept inline so this
    module carries no dependency on the scoring package for one formula)."""
    return 1.0 / max(2, int(document_frequency))


def _technical_bridge(meta: dict) -> bool:
    """Non-master technical entity, mirroring the ``technical_bridge`` obviousness
    signal (:func:`kgspin_loom.engine.scoring.obviousness.score_bridge`)."""
    return not meta.get("master_type")


def _boundary_score(index: AssemblyIndex, key: str, config: BridgeGapConfig) -> float:
    """Ranking score for one candidate boundary/frontier/near-miss key.

    specificity (rarer = higher) + a flat bonus for a technical (non-master) bridge +
    a flat bonus for sitting in the mid-df "sweet spot" band (neither a singleton nor
    edging toward hub-noise) — the "obviousness signals (technical_bridge, mid-df)"
    reused here.
    """
    df = index.document_frequency(key)
    score = _specificity(df)
    meta = index.key_meta.get(key, {})
    if _technical_bridge(meta):
        score += 0.5
    if config.df_band_min <= df <= config.df_band_max:
        score += 0.25
    return score


def _non_hub_keys(index: AssemblyIndex, keys: set[str], config: BridgeGapConfig) -> list[str]:
    return [k for k in keys if index.document_frequency(k) <= config.hub_cap]


def _ranked_keys(
    index: AssemblyIndex, keys: set[str], config: BridgeGapConfig
) -> list[tuple[str, float]]:
    """Non-hub keys ranked by :func:`_boundary_score` desc, deterministic tiebreak."""
    scored = [(k, _boundary_score(index, k, config)) for k in _non_hub_keys(index, keys, config)]
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored


@dataclass(frozen=True)
class BoundaryPair:
    """One ranked candidate entity pair the gap report emits."""

    ent_a: str
    type_a: str
    ent_b: str
    type_b: str
    expected_gain: int


@dataclass(frozen=True)
class ComponentPairGap:
    component_a: int
    component_b: int
    pairs: tuple[BoundaryPair, ...] = ()


@dataclass(frozen=True)
class FrontierTarget:
    """N=1 degeneration: a candidate worth frontier-expanding into (grow's candidate set)."""

    entity_key: str
    entity_type: str
    score: float


@dataclass(frozen=True)
class BridgeGapReport:
    """The BRIDGE-GAP report. Exactly one of the two shapes is populated:

    * ``n_components >= 2`` → :attr:`component_pairs` (ranked boundary pairs per
      pair of components; :attr:`frontier_expansion_targets` /
      :attr:`near_miss_pairs` are empty).
    * ``n_components <= 1`` (the REQUIRED N=1 degeneration) →
      :attr:`frontier_expansion_targets` + :attr:`near_miss_pairs`
      (:attr:`component_pairs` is empty) — grow's candidate set, the SAME primitive.
    """

    n_components: int
    component_pairs: tuple[ComponentPairGap, ...] = ()
    frontier_expansion_targets: tuple[FrontierTarget, ...] = ()
    near_miss_pairs: tuple[BoundaryPair, ...] = ()

    @property
    def degenerate(self) -> bool:
        return self.n_components <= 1


def _entity_type(index: AssemblyIndex, key: str) -> str:
    return index.key_meta.get(key, {}).get("entity_type", "") or ""


def _component_keys(index: AssemblyIndex, labeling: ComponentLabeling, label: int) -> set[str]:
    keys: set[str] = set()
    for sgid in labeling.members.get(label, ()):
        sg = index.source_graphs.get(sgid)
        if sg:
            keys |= set(sg.canonical_keys)
    return keys


def bridge_gap_report(
    index: AssemblyIndex,
    *,
    labeling: ComponentLabeling | None = None,
    config: BridgeGapConfig | None = None,
) -> BridgeGapReport:
    """The BRIDGE-GAP report over an already-assembled index.

    ``labeling`` may be pre-computed (callers already running :func:`components` for
    other purposes, e.g. :func:`tag_admission_on_resume`, pass it in to avoid a
    redundant union-find pass); ``config`` defaults to
    :meth:`BridgeGapConfig.from_env`.
    """
    labeling = labeling if labeling is not None else components(index)
    config = config or BridgeGapConfig.from_env()

    if labeling.n_components >= 2:
        labels = sorted(labeling.members)
        pair_reports: list[ComponentPairGap] = []
        for i, comp_a in enumerate(labels):
            keys_a = _ranked_keys(index, _component_keys(index, labeling, comp_a), config)[
                : config.top_k
            ]
            for comp_b in labels[i + 1 :]:
                keys_b = _ranked_keys(
                    index, _component_keys(index, labeling, comp_b), config
                )[: config.top_k]
                candidates = [
                    (score_a + score_b, key_a, key_b)
                    for key_a, score_a in keys_a
                    for key_b, score_b in keys_b
                ]
                candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
                pairs = tuple(
                    BoundaryPair(
                        ent_a=key_a,
                        type_a=_entity_type(index, key_a),
                        ent_b=key_b,
                        type_b=_entity_type(index, key_b),
                        # any single pair spanning exactly these two (still-disjoint)
                        # components merges them into one — a real bridge doc linking
                        # entA/entB would always fold comp_a and comp_b together.
                        expected_gain=1,
                    )
                    for _, key_a, key_b in candidates[: config.top_k]
                )
                if pairs:
                    pair_reports.append(
                        ComponentPairGap(component_a=comp_a, component_b=comp_b, pairs=pairs)
                    )
        return BridgeGapReport(n_components=labeling.n_components, component_pairs=tuple(pair_reports))

    # N<=1 REQUIRED degeneration: frontier-expansion targets +
    # within-component near-miss (latent) pairs — grow's candidate set, same primitive.
    all_keys = set(index.by_canonical_key)
    ranked = _ranked_keys(index, all_keys, config)
    targets = tuple(
        FrontierTarget(entity_key=k, entity_type=_entity_type(index, k), score=score)
        for k, score in ranked[: config.top_k]
    )
    # near-miss: pairs of DISTINCT non-hub keys sharing the SAME entity_type (the same
    # type-scoping discipline as the merge-policy non-master rung) — the most
    # plausible latent-duplicate/near-miss candidates worth chasing further.
    by_type: dict[str, list[tuple[str, float]]] = {}
    for k, score in ranked:
        by_type.setdefault(_entity_type(index, k), []).append((k, score))
    near_miss_candidates: list[tuple[float, str, str]] = []
    for etype, group in by_type.items():
        for i, (key_a, score_a) in enumerate(group):
            for key_b, score_b in group[i + 1 :]:
                near_miss_candidates.append((score_a + score_b, key_a, key_b))
    near_miss_candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    near_miss = tuple(
        BoundaryPair(
            ent_a=key_a,
            type_a=_entity_type(index, key_a),
            ent_b=key_b,
            type_b=_entity_type(index, key_b),
            expected_gain=0,  # within ONE component already — no component to merge
        )
        for _, key_a, key_b in near_miss_candidates[: config.top_k]
    )
    return BridgeGapReport(
        n_components=labeling.n_components,
        frontier_expansion_targets=targets,
        near_miss_pairs=near_miss,
    )


# ---------------------------------------------------------------------------
# simulate_admission (the precision gate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdmissionResult:
    touched_components: frozenset[int]
    component_merges: int
    connectivity_gain: float


def simulate_admission(
    index: AssemblyIndex,
    candidate_entity_keys,
    *,
    labeling: ComponentLabeling | None = None,
) -> AdmissionResult:
    """Virtual-source-graph incremental union-find delta (milliseconds).

    ``candidate_entity_keys`` are the bridge/canonical keys a candidate document's
    CHEAPLY-detected surfaces (snippet/title grain) resolved to — loom does no text
    detection itself. Rather than rebuilding the whole union-find, this looks up
    which ALREADY-LABELED components those keys' existing holders sit in: touching
    zero or one component scores 0 (never a discovery); touching N>=2 means admitting
    this candidate would merge those N components into one, so
    ``component_merges = N-1``. A PRECISION gate — a caller may use a high score to
    ADMIT a candidate for full extraction, but a low/zero score must never be read as
    a recall rejection (snippet detection is lossy; a real bridge may still be inside
    a candidate whose cheap surfaces missed it).
    """
    labeling = labeling if labeling is not None else components(index)
    touched: set[int] = set()
    for key in candidate_entity_keys:
        for sgid in index.by_canonical_key.get(key, ()):
            label = labeling.label_of.get(sgid)
            if label is not None:
                touched.add(label)
    merges = max(0, len(touched) - 1)
    return AdmissionResult(
        touched_components=frozenset(touched),
        component_merges=merges,
        connectivity_gain=float(merges),
    )


# ---------------------------------------------------------------------------
# Connectivity-gain admission tag (post-extraction, at the resume seam)
# ---------------------------------------------------------------------------


def tag_admission_on_resume(
    before_index: AssemblyIndex,
    after_index: AssemblyIndex,
    source_graph_id: str,
    *,
    before_labeling: ComponentLabeling | None = None,
) -> str:
    """Tag a freshly-materialized source-graph by its ACTUAL connectivity delta.

    Lands at the needs_fetch/resume seam
    (:func:`kgspin_loom.engine.service.grow_live` registers the pending gap; the
    caller fetches the document and re-assembles — :meth:`AssemblyIndex.from_store` —
    before resuming expansion). ``before_index`` is the index as it stood BEFORE this
    source-graph materialized (so its holders never include ``source_graph_id``
    itself); ``after_index`` is the re-assembled index that now contains it. No new
    seam is invented: this reuses :func:`simulate_admission` against the real
    (post-extraction) canonical keys instead of a candidate's cheap snippet surfaces.

    Returns one of :data:`BRIDGE_POSITIVE` (merged >=2 previously-disjoint
    components), :data:`IN_COMPONENT_ONLY` (extended exactly one existing component,
    no merge), or :data:`BRIDGE_NEUTRAL` (touched no existing component — an isolated
    addition). Neutral/in-component-only source-graphs stay in the lake (a later
    document may make them bridge); only the neutral tag is a caller's signal to
    exclude a source-graph from the connect view.
    """
    sg = after_index.source_graphs.get(source_graph_id)
    if sg is None:
        raise ValueError(f"{source_graph_id!r} is not materialized in after_index")
    labeling = before_labeling if before_labeling is not None else components(before_index)
    result = simulate_admission(before_index, sg.canonical_keys, labeling=labeling)
    if result.component_merges >= 1:
        return BRIDGE_POSITIVE
    if result.touched_components:
        return IN_COMPONENT_ONLY
    return BRIDGE_NEUTRAL


def summarize_admission_tags(tags: dict[str, str]) -> dict:
    """Roll up a batch of :func:`tag_admission_on_resume` results into a verdict.

    The honest-empty case: every tag in the batch is
    :data:`BRIDGE_NEUTRAL` ⇒ the verdict is explicitly "no bridge material" (never
    silently absent/omitted data).
    """
    counts = Counter(tags.values())
    verdict = None
    if tags and counts.get(BRIDGE_NEUTRAL, 0) == len(tags):
        verdict = "no bridge material"
    elif counts.get(BRIDGE_POSITIVE, 0) > 0:
        verdict = "bridge material found"
    elif tags:
        verdict = "extends existing components only"
    return {
        "total": len(tags),
        "bridge_positive": counts.get(BRIDGE_POSITIVE, 0),
        "in_component_only": counts.get(IN_COMPONENT_ONLY, 0),
        "bridge_neutral": counts.get(BRIDGE_NEUTRAL, 0),
        "verdict": verdict,
    }
