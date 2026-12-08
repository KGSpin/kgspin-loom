"""N-1 origin-graph master-snap — subtype + connectivity inheritance.

The world-model-native fix for the subtype-refinement wall. The deterministic
extractor surfaces **base** types (ORGANIZATION/PRODUCT); relations need **subtypes**
(COMPANY/COMMERCIAL_OFFERING); subtype promotion fails on truncated snippets → 0
connective-recall + edgeless bridge entities. The mechanism: when looming, snap
the new extract's entities to the **N-1 origin graph** (the accumulated world model)
as master-data candidates, and INHERIT the master's subtype + canonical identity +
**connectivity** — dissolve the wall by inheritance (not promotion), de-orphan the
bridge by inheriting the master's edges.

This module builds DIRECTLY on the existing snapping pipeline (by design —
it does not reinvent it):

  * candidate-gen / matching is the unchanged :class:`SnappingEngine` over an
    :class:`InMemoryCandidateProvider`, only the candidate SOURCE is the N-1 origin
    :class:`~kgspin_interface.graph_store.GraphView`;
  * the read-time :class:`BridgedEntityView` + the AXIS-B trust allowlist
    (:mod:`kgspin_loom.snapping.trust`) render the inherited VARIANT unchanged;

and adds an error-propagation guardrail on top:

  * **subtype + connectivity inheritance** — the snapped base-typed entity
    inherits the master's subtype (its refined ``entity_type``) and the master's
    edges (the bridged view), so the bridge entity is no longer edgeless;
  * **multi-hop provenance chain** (:mod:`kgspin_loom.snapping.snap_chain`) —
    every snap is a recorded snap-edge; when the master is itself a prior snap the
    FULL chain back to origin evidence is preserved;
  * **confidence decay per hop** — inherited subtype/edge confidence is the
    compounded chain confidence, strictly less certain than direct;
  * **cap / flag below a floor** — a multi-hop snap whose compounded
    confidence falls below the floor is flagged ``UNCORROBORATED`` / capped, NOT
    inherited as fact — auditable + reversible via the recorded chain.

Read-time, reversible, $0 (pure in-memory; no store write, no model backend).
DB-agnostic — drives the typed ``GraphStore`` port / a ``GraphView``, never a DB.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgspin_loom.relation_direction import UNDIRECTED, canonical_endpoints, is_undirected
from kgspin_loom.snapping.bridged_view import BridgedEntityView, bridge_resolution
from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.engine import SnappingEngine
from kgspin_loom.snapping.models.resolution import MasterCandidate, Resolution
from kgspin_loom.snapping.port_candidates import entity_to_master_candidate
from kgspin_loom.snapping.candidates import InMemoryCandidateProvider
from kgspin_loom.snapping.snap_chain import (
    COMPOUND_PRODUCT,
    DEFAULT_CONFIDENCE_FLOOR,
    DEFAULT_PER_HOP_DECAY,
    SnapChain,
    SnapEdge,
    SnapEvidence,
    capped_below_floor,
)
from kgspin_loom.snapping.trust import FACT, UNVERIFIED, TrustPolicy, TrustedField, authority_of


@dataclass(frozen=True)
class OriginSnapConfig:
    """The origin-snap risk dial — decay + floor + compounding mode.

    Pure data so a Dry-Run sweep can vary the guardrail without touching code (mirrors
    :class:`~kgspin_loom.snapping.config.SnapConfig`). Defaults are the conservative
    snap-boundary attenuation (``0.9``/hop), the ``product`` compounding rule, and the
    ``0.5`` cap floor.
    """

    per_hop_decay: float = DEFAULT_PER_HOP_DECAY
    confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR
    compound_mode: str = COMPOUND_PRODUCT


# ── connectivity inherited on a snap ─────────────────────────────────
@dataclass(frozen=True)
class InheritedEdgeSpec:
    """One edge of an origin master's connectivity (read off the N-1 origin graph).

    ``direction`` is relative to the MASTER: ``out`` ⇒ master is the subject
    (``master -pred-> neighbor``), ``in`` ⇒ master is the object, ``undirected`` ⇒
    the edge has no orientation (inherited once). This is the raw
    connectivity the snapped surface borrows; the decayed-confidence + trust-tagged
    render is :class:`InheritedEdge`.
    """

    predicate: str
    neighbor_id: str
    neighbor_surface: str
    direction: str
    source_doc_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "predicate": self.predicate,
            "neighbor_id": self.neighbor_id,
            "neighbor_surface": self.neighbor_surface,
            "direction": self.direction,
            "source_doc_id": self.source_doc_id,
        }


@dataclass(frozen=True)
class InheritedEdge:
    """A master edge inherited by the snapped entity, with decayed confidence + trust.

    The snapped (formerly edgeless) entity now participates in this edge — it is no
    longer an orphan. ``confidence`` is the COMPOUNDED chain confidence (decays per
    hop); ``authority`` is ``fact``/``unverified``, cap-aware (a sub-floor multi-hop
    inheritance is ``unverified`` even off a corroborated master).
    """

    predicate: str
    neighbor_id: str
    neighbor_surface: str
    direction: str
    confidence: float
    authority: str
    source_doc_id: str | None = None

    @property
    def is_fact(self) -> bool:
        return self.authority == FACT

    def to_dict(self) -> dict:
        return {
            "predicate": self.predicate,
            "neighbor_id": self.neighbor_id,
            "neighbor_surface": self.neighbor_surface,
            "direction": self.direction,
            "confidence": self.confidence,
            "authority": self.authority,
            "source_doc_id": self.source_doc_id,
        }


# ── the N-1 origin master (candidate + subtype + connectivity + prior chain) ──
@dataclass(frozen=True)
class OriginMaster:
    """A master from the N-1 origin graph — what a new surface snaps onto.

    Wraps the existing :class:`MasterCandidate` (the identity the matcher snaps on,
    built by the unchanged :func:`entity_to_master_candidate`) and carries the extra
    inheritance payload origin snapping needs: the master's ``subtype`` (its refined
    ``entity_type`` — COMPANY/COMMERCIAL_OFFERING), its ``edges`` (connectivity), the
    ``source_doc_id`` of the node's origin extraction, and — when the master is ITSELF
    the product of a prior snap — that ``prior_chain`` (so the new snap preserves the
    full multi-hop provenance back to origin).
    """

    candidate: MasterCandidate
    subtype: str | None
    source_doc_id: str | None = None
    generation: int = 0
    edges: tuple[InheritedEdgeSpec, ...] = ()
    prior_chain: SnapChain = field(default_factory=SnapChain)

    @property
    def canonical_id(self) -> str:
        return self.candidate.canonical_id


def _entity_attr(entity, name, default=None):
    return getattr(entity, name, default)


class OriginGraphIndex:
    """The N-1 origin graph indexed for master-snap (subtype + connectivity).

    Built ONCE from the accumulated world-model :class:`GraphView` (the
    master-candidate pool is the origin graph's masters, not only the current
    extract). Reuses :func:`entity_to_master_candidate` for the identity payload and
    reads the view's relationships for each master's connectivity. ``prior_chains``
    maps an origin master's ``entity_id`` → the :class:`SnapChain` it already carries
    (a master that was itself snapped in a PRIOR generation) — so a new snap onto it
    is multi-hop and the chain back to origin is preserved.
    """

    def __init__(self, masters: list[OriginMaster]) -> None:
        self._masters = list(masters)
        self._by_id: dict[str, OriginMaster] = {m.canonical_id: m for m in self._masters}

    @classmethod
    def from_view(
        cls,
        view,
        *,
        generation: int = 0,
        prior_chains: dict[str, SnapChain] | None = None,
    ) -> "OriginGraphIndex":
        prior_chains = prior_chains or {}
        entities = tuple(_entity_attr(view, "entities", ()) or ())
        relationships = tuple(_entity_attr(view, "relationships", ()) or ())

        # id → display surface (for re-pointing inherited edges onto named neighbours)
        id_to_surface: dict[str, str] = {}
        for e in entities:
            eid = (_entity_attr(e, "entity_id", "") or "").strip()
            if eid:
                id_to_surface[eid] = _entity_attr(e, "name", "") or eid

        # master eid → its outgoing/incoming edges, read once off the origin graph
        edges_by_master: dict[str, list[InheritedEdgeSpec]] = {}
        # An UNDIRECTED relationship is ONE fact on its canonical
        # pair — both orders arriving in the origin graph inherit as one spec per
        # endpoint (direction ``undirected``), never an ``out`` AND an ``in`` copy.
        seen_undirected: set[tuple[str, str, str]] = set()
        for r in relationships:
            subj = (_entity_attr(r, "subject_id", "") or "").strip()
            obj = (_entity_attr(r, "object_id", "") or "").strip()
            pred = _entity_attr(r, "predicate", "") or ""
            sdoc = _entity_attr(r, "source_doc_id", None)
            if is_undirected(r):
                lo, hi, _ = canonical_endpoints(r, subj, obj)
                if (pred, lo, hi) in seen_undirected:
                    continue
                seen_undirected.add((pred, lo, hi))
                for master, nbr in ((lo, hi), (hi, lo)):
                    if master:
                        edges_by_master.setdefault(master, []).append(
                            InheritedEdgeSpec(pred, nbr, id_to_surface.get(nbr, nbr),
                                              UNDIRECTED, sdoc)
                        )
                continue
            if subj:
                edges_by_master.setdefault(subj, []).append(
                    InheritedEdgeSpec(pred, obj, id_to_surface.get(obj, obj), "out", sdoc)
                )
            if obj:
                edges_by_master.setdefault(obj, []).append(
                    InheritedEdgeSpec(pred, subj, id_to_surface.get(subj, subj), "in", sdoc)
                )

        masters: list[OriginMaster] = []
        for e in entities:
            cand = entity_to_master_candidate(e)
            if cand is None:
                continue  # non-master node — not a snap target
            eid = cand.canonical_id
            masters.append(
                OriginMaster(
                    candidate=cand,
                    subtype=_entity_attr(e, "entity_type", None),
                    source_doc_id=_first_source_doc(edges_by_master.get(eid, ())),
                    generation=generation,
                    edges=tuple(edges_by_master.get(eid, ())),
                    prior_chain=prior_chains.get(eid, SnapChain()),
                )
            )
        return cls(masters)

    @property
    def masters(self) -> list[OriginMaster]:
        return list(self._masters)

    def candidates(self) -> list[MasterCandidate]:
        return [m.candidate for m in self._masters]

    def master_for(self, canonical_id: str) -> OriginMaster | None:
        return self._by_id.get(canonical_id)


def _first_source_doc(edges: tuple[InheritedEdgeSpec, ...]) -> str | None:
    for spec in edges:
        if spec.source_doc_id:
            return spec.source_doc_id
    return None


# ── the read-time origin-snap view (base bridge + origin inheritance) ─────────
@dataclass(frozen=True)
class OriginBridgedView:
    """A surface snapped to the N-1 origin graph — subtype + connectivity inherited.

    Composes the unchanged :class:`BridgedEntityView` (identity + AXIS-B inherited
    VARIANT) and layers the origin inheritance on top: the inherited
    ``subtype``, the inherited ``edges`` (the de-orphaning
    connectivity), the full ``snap_chain``, the compounded
    ``effective_confidence``, and the cap ``flag``. Reversible — the
    recorded chain makes a bad snap auditable + rejectable without unwinding the world
    model.
    """

    base: BridgedEntityView
    snap_chain: SnapChain
    effective_confidence: float
    capped: bool
    flag: str
    inherited_subtype: TrustedField | None
    inherited_edges: tuple[InheritedEdge, ...]

    # -- passthrough identity (the base bridged view's contract) -----------
    @property
    def surface(self) -> str:
        return self.base.surface

    @property
    def surface_type(self) -> str:
        return self.base.surface_type

    @property
    def snapped(self) -> bool:
        return self.base.snapped

    @property
    def canonical_id(self) -> str | None:
        return self.base.canonical_id

    @property
    def bridge_key(self) -> str:
        return self.base.bridge_key

    @property
    def corroboration_status(self) -> str:
        return self.base.corroboration_status

    # -- derived -------------------------------------------
    @property
    def subtype(self) -> str | None:
        """The inherited subtype VALUE (None on a no-snap / METHOD fallback)."""
        return self.inherited_subtype.value if self.inherited_subtype else None

    @property
    def hops(self) -> int:
        return self.snap_chain.hops

    @property
    def is_orphan(self) -> bool:
        """A snapped entity with NO inherited connectivity is still an orphan."""
        return not self.inherited_edges

    @property
    def inherits_as_fact(self) -> bool:
        """True iff the subtype/edges are inherited AS FACT (not capped, master corroborated)."""
        return bool(self.inherited_subtype) and self.inherited_subtype.authority == FACT

    def restore(self) -> BridgedEntityView:
        """The exact pre-snap state — reversible canonicalization (delegates to base)."""
        return self.base.restore()

    def to_dict(self) -> dict:
        d = dict(self.base.to_dict())
        d.update(
            {
                "subtype": self.subtype,
                "inherited_subtype": (
                    self.inherited_subtype.to_dict() if self.inherited_subtype else None
                ),
                "inherited_edges": [e.to_dict() for e in self.inherited_edges],
                "snap_chain": self.snap_chain.to_dict(),
                "effective_confidence": self.effective_confidence,
                "capped": self.capped,
                "flag": self.flag,
                "hops": self.hops,
                "is_orphan": self.is_orphan,
            }
        )
        return d


def _no_snap_origin_view(base: BridgedEntityView) -> OriginBridgedView:
    """Wrap a no-snap base view — no inheritance, no chain (METHOD fallback)."""
    return OriginBridgedView(
        base=base,
        snap_chain=SnapChain(),
        effective_confidence=0.0,
        capped=False,
        flag="",
        inherited_subtype=None,
        inherited_edges=(),
    )


class OriginSnapper:
    """Snap a new extract's surfaces onto the N-1 origin graph.

    Construction indexes the accumulated world-model graph ONCE; ``snap`` /
    ``snap_many`` are pure in-memory thereafter (read-time, $0). The pool of master
    candidates IS the origin graph's masters. Each snap inherits the master's
    subtype + connectivity, records a multi-hop provenance chain,
    compounds/decays confidence per hop, and caps/flags a sub-floor multi-hop
    snap rather than inheriting it as fact.
    """

    def __init__(
        self,
        origin: OriginGraphIndex,
        *,
        config: SnapConfig | None = None,
        origin_config: OriginSnapConfig | None = None,
        type_policy=None,
        trust_policy: TrustPolicy | None = None,
        generation: int = 1,
    ) -> None:
        self.origin = origin
        self.origin_config = origin_config or OriginSnapConfig()
        self.trust_policy = trust_policy
        self.generation = generation
        provider = InMemoryCandidateProvider(origin.candidates(), policy=type_policy)
        self.engine = SnappingEngine(provider, config=config or SnapConfig())

    @classmethod
    def from_view(
        cls,
        view,
        *,
        config: SnapConfig | None = None,
        origin_config: OriginSnapConfig | None = None,
        type_policy=None,
        trust_policy: TrustPolicy | None = None,
        generation: int = 1,
        origin_generation: int = 0,
        prior_chains: dict[str, SnapChain] | None = None,
    ) -> "OriginSnapper":
        """Build directly from the N-1 origin :class:`GraphView` (the accumulated WM)."""
        index = OriginGraphIndex.from_view(
            view, generation=origin_generation, prior_chains=prior_chains
        )
        return cls(
            index,
            config=config,
            origin_config=origin_config,
            type_policy=type_policy,
            trust_policy=trust_policy,
            generation=generation,
        )

    # -- snap (the read-time origin-bridged view) --------------------------
    def snap(
        self,
        surface: str,
        *,
        surface_type: str = "",
        corroboration_status: str = "uncorroborated",
    ) -> OriginBridgedView:
        resolution = self.engine.propose(
            surface,
            surface_type=surface_type,
            original_corroboration_status=corroboration_status,
        )
        return self._origin_view(resolution)

    def snap_many(self, surfaces: list[dict]) -> list[OriginBridgedView]:
        return [
            self._origin_view(r) for r in self.engine.propose_many(surfaces)
        ]

    # -- assembly: resolution → origin-bridged view ------------------------
    def _origin_view(self, resolution: Resolution) -> OriginBridgedView:
        base = bridge_resolution(resolution, trust_policy=self.trust_policy)
        if not resolution.snapped:
            return _no_snap_origin_view(base)

        master = self.origin.master_for(resolution.canonical_id or "")
        if master is None:
            # snapped to an id not in the origin index (defensive): no inheritance.
            return _no_snap_origin_view(base)

        # record THIS hop and preserve the master's prior chain.
        evidence = SnapEvidence(
            snap_method=resolution.snap_method,
            matched_surface=resolution.surface,
            master_id=master.canonical_id,
            similarity=resolution.similarity,
            source_doc_id=master.source_doc_id,
            extraction_method=resolution.canonical_extraction_method,
        )
        hop = SnapEdge(
            source_entity=resolution.surface,
            master_entity=master.canonical_id,
            generation=self.generation,
            match_evidence=evidence,
            snap_confidence=resolution.snap_confidence,
        )
        chain = master.prior_chain.extend(hop)

        # compounded + per-hop-decayed effective confidence.
        effective = chain.compounded_confidence(
            mode=self.origin_config.compound_mode,
            per_hop_decay=self.origin_config.per_hop_decay,
        )
        # below the floor → cap/flag, NOT inherited as fact.
        capped = capped_below_floor(effective, floor=self.origin_config.confidence_floor)
        flag = "UNCORROBORATED" if capped else ""

        # Base AXIS-B authority off the MASTER's corroboration tier (unchanged), then
        # the cap overrides DOWN to unverified (a sub-floor multi-hop snap is never
        # fact, even off a corroborated master). Never overrides UP.
        master_authority = authority_of(
            master.candidate.corroboration_status,
            master.candidate.extraction_method,
            policy=self.trust_policy,
        )
        inherited_authority = UNVERIFIED if capped else master_authority

        inherited_subtype = (
            TrustedField(value=master.subtype, authority=inherited_authority)
            if master.subtype
            else None
        )
        inherited_edges = tuple(
            InheritedEdge(
                predicate=spec.predicate,
                neighbor_id=spec.neighbor_id,
                neighbor_surface=spec.neighbor_surface,
                direction=spec.direction,
                confidence=effective,
                authority=inherited_authority,
                source_doc_id=spec.source_doc_id,
            )
            for spec in master.edges
        )

        return OriginBridgedView(
            base=base,
            snap_chain=chain,
            effective_confidence=effective,
            capped=capped,
            flag=flag,
            inherited_subtype=inherited_subtype,
            inherited_edges=inherited_edges,
        )
