"""``LoomService`` adapter — the Tier-2 wiring seam core calls.

loom's Tier-1 service surface
(``persist`` / ``resolve_view`` / ``raw_members``) shares zero method
names/signatures with the ``LoomService`` Protocol ``kgspin-core`` froze and calls.
The **consumer-driven Protocol is canonical** and loom builds the adapter —
core does not change. This module is that adapter.

Two structural rules it keeps:

  * **No dependency inversion.** This adapter does NOT import
    ``kgspin_core``. It would re-invert the dependency the whole program is built to
    avoid. Core's Protocol is ``@runtime_checkable``, so conformance is by METHOD
    NAME — :class:`LoomServiceAdapter` exposes exactly the three methods and the
    ``isinstance(adapter, core.LoomService)`` check passes. The DTOs it returns
    (:class:`MasterCandidate`, :class:`GraphEdge`) are loom-local STRUCTURAL mirrors
    of core's frozen shapes; when the shared DTOs migrate to ``kgspin-interface``
    (their ultimate home) these become a re-export.

  * **One MasterCandidate shape on the wire.** loom's internal
    :class:`kgspin_loom.snapping.models.resolution.MasterCandidate` (canonical_id /
    master_type / exact_keys / soft_terms / variant) is mapped to core's shape
    (master_id / canonical_name / entity_type / aliases / score / provenance /
    metadata) at this boundary — the "two parallel MasterCandidate types" the review
    flagged are reconciled here, in the adapter, not leaked across the seam.

The three methods:

  1. :meth:`read_candidates` — reuses :class:`SurrealCandidateProvider` (the O(1)
     ``search_terms`` IndexScan over masters) and maps each hit to core's shape.
  2. :meth:`read_corroborating_edges` — a SINGLE batch query over ``relationship``
     for the whole :class:`EdgeQuery` (no N+1), keyed by the same
     ``composite_key`` core uses.
  3. :meth:`persist_resolution` — maps a ``ResolutionResponse`` to a loom write
     payload and wraps the existing :func:`kgspin_loom.api.ingestion.persist`. Only
     terminal WRITE decisions persist; the gated/mocked tiers return ``False``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kgspin_interface.hashing import sha256_hex

from kgspin_loom.api.ingestion import persist
from kgspin_loom.registries.anti_alias import AntiAliasRegistry
from kgspin_loom.schemas.lineage import MergeReceipt
from kgspin_loom.snapping.candidates import SurrealCandidateProvider
from kgspin_loom.snapping.normalize import normalize_for_match


# ── loom-local structural mirrors of core's frozen DTOs ──────────────────────
# Field names + order match kgspin_core.resolver.types exactly so the eventual
# kgspin-interface migration is a re-export, not a reshape. NOT imported from core
# (no dependency inversion); core's Protocol is @runtime_checkable so the wire only
# needs structural agreement.
@dataclass(frozen=True)
class MasterCandidate:
    """A master-store record offered as a resolution target (core's shape)."""

    master_id: str
    canonical_name: str
    entity_type: str
    aliases: tuple[str, ...] = ()
    score: float = 0.0
    provenance: str = "retrieved"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphEdge:
    """A corroborating edge in the local extraction graph (core's shape)."""

    subject_id: str
    predicate: str
    object_id: str


# Terminal decisions that DO persist a write. Compared by value (core's
# ResolutionDecision is a str-enum, so ``decision == "resolved"`` holds either way).
_WRITE_DECISIONS = frozenset({"resolved", "new_master"})


#: The fallback composite-key formula: ``anchor::member``. Overridable per
#: adapter (``LoomServiceAdapter(composite_key_fn=...)``) — the
#: formula is caller policy, not a loom constant.
def default_composite_key(member_surface: str, anchor_canonical_id: str) -> str:
    return f"{anchor_canonical_id}::{member_surface}"


def _composite_key(edges_query, member_surface: str, anchor_canonical_id: str,
                   fallback=None) -> str:
    """The result-map key for a (member, anchor) pair.

    Prefers the query's OWN ``composite_key`` staticmethod (so we key exactly as
    core froze it), falling back to the caller's formula — default
    :func:`default_composite_key` (``anchor::member``, core's documented shape).
    """
    fn = getattr(type(edges_query), "composite_key", None)
    if callable(fn):
        try:
            return fn(member_surface, anchor_canonical_id)
        except Exception:
            pass
    return (fallback or default_composite_key)(member_surface, anchor_canonical_id)


class LoomServiceAdapter:
    """Conforms to core's ``LoomService`` Protocol over a live :class:`LoomClient`.

    ``isinstance(LoomServiceAdapter(client), kgspin_core.resolver.types.LoomService)``
    is True (runtime-checkable Protocol; three method names present). Construct with a
    connected loom client; an optional :class:`AntiAliasRegistry` is threaded into
    the write path so a forbidden merge is refused at the seam.
    """

    def __init__(self, client, *, anti_alias: AntiAliasRegistry | None = None,
                 composite_key_fn=None) -> None:
        self.client = client
        self._anti_alias = anti_alias
        # The (member, anchor) result-map key formula — caller-overridable;
        # default is core's documented ``anchor::member``.
        self._composite_key_fn = composite_key_fn or default_composite_key
        self._candidates = SurrealCandidateProvider(client)
        # observable batch-call counter (a test asserts ONE call for a multi-pair
        # Duck-Test query — proves the batch, not N+1; mirrors InMemoryLoom).
        self.read_corroborating_calls = 0

    # 1 ── candidate read ─────────────────────────────────────────────────
    def read_candidates(
        self, surface: str, *, entity_type: str,
        anchor_canonical_id: str | None = None,
        company_canonical_id: str | None = None,
    ):
        """Master candidates for ``surface`` (core's ``LoomService.read_candidates``).

        Reuses the O(1) ``search_terms`` IndexScan candidate provider and maps each
        internal candidate to core's :class:`MasterCandidate` shape. ``score`` is 1.0
        for an exact normalized identity-key hit (``provenance='exact_alias'``), else
        a retrieval score (``provenance='retrieved'``).

        ``anchor_canonical_id`` is the generic spelling of the anchor argument;
        ``company_canonical_id`` is core's frozen Protocol
        keyword and stays accepted so the cross-repo contract is unbroken.
        """
        anchor_canonical_id = anchor_canonical_id or company_canonical_id
        norm_surface = normalize_for_match(surface)
        out: list[MasterCandidate] = []
        for c in self._candidates.candidates(surface, surface_type=entity_type):
            exact = any(
                normalize_for_match(term) == norm_surface for term, _ in c.exact_keys
            )
            aliases = tuple(
                t for t in ([k for k, _ in c.exact_keys] + list(c.soft_terms))
                if t and t != c.canonical_surface
            )
            out.append(MasterCandidate(
                master_id=c.canonical_id,
                canonical_name=c.canonical_surface,
                entity_type=c.master_type,
                aliases=aliases,
                score=1.0 if exact else 0.5,
                provenance="exact_alias" if exact else "retrieved",
                metadata=dict(c.variant),
            ))
        # most-confident first (exact hits lead), then stable by id
        out.sort(key=lambda m: (-m.score, m.master_id))
        return out

    # 2 ── batch corroborating-edge read (single call, no N+1) ────────────
    def read_corroborating_edges(self, edges_query):
        """Batch-fetch corroborating edges for every pair in ``edges_query``.

        ONE query over ``relationship`` filtered to the corroboration predicates;
        pairs are matched in-memory. An edge corroborates a (member, anchor) pair
        when BOTH sides appear among the edge's endpoints (by id OR surface, since
        loom edges may be keyed either way). Result is keyed for EVERY queried pair
        (empty list when uncorroborated), mirroring core's reference impl.
        """
        self.read_corroborating_calls += 1
        pairs = list(getattr(edges_query, "pairs", ()) or ())
        predicates = list(getattr(edges_query, "predicates", ()) or ())
        result: dict[str, list[GraphEdge]] = {
            _composite_key(edges_query, member, anchor, self._composite_key_fn): []
            for member, anchor in pairs
        }
        if not pairs:
            return result

        rows = self.client.query(
            "SELECT subject_id, object_id, predicate, subject_surface, object_surface "
            "FROM relationship WHERE predicate IN $preds;",
            {"preds": predicates},
        )
        for r in rows:
            endpoints = {
                (r.get("subject_id") or "").strip(), (r.get("object_id") or "").strip(),
                (r.get("subject_surface") or "").strip(), (r.get("object_surface") or "").strip(),
            }
            endpoints.discard("")
            pred = r.get("predicate", "")
            for member, anchor in pairs:
                if member in endpoints and anchor in endpoints:
                    result[_composite_key(edges_query, member, anchor,
                                          self._composite_key_fn)].append(
                        GraphEdge(
                            subject_id=r.get("subject_id", ""),
                            predicate=pred,
                            object_id=r.get("object_id", ""),
                        )
                    )
        return result

    # 3 ── gated write ────────────────────────────────────────────────────
    def persist_resolution(self, response) -> bool:
        """Persist a resolution + lineage stamp (core's ``persist_resolution``).

        Maps the ``ResolutionResponse`` to a loom write payload and wraps
        :func:`persist`. Only terminal WRITE decisions (``resolved`` / ``new_master``)
        persist; ``rejected`` / ``corpus_local`` / ``deferred`` return ``False``
        without a write (the gate the mock/learned tier relies on). Returns ``True``
        iff a row landed.
        """
        # read the enum VALUE, not str(enum) — str(StrEnum.X) is "Cls.X", not "x".
        raw_decision = getattr(response, "decision", "")
        decision = str(getattr(raw_decision, "value", raw_decision) or "")
        if decision not in _WRITE_DECISIONS:
            return False

        surface = getattr(response, "surface", "") or ""
        master_id = getattr(response, "master_id", None)
        entity_type = self._resolved_entity_type(response, master_id) or "ENTITY"
        canonical_key = f"{entity_type.strip().upper()}|{normalize_for_match(surface)}"
        # deterministic, colon-free entity id (a "::" in a record id breaks
        # type::record); hash the identity so re-persisting the same resolution is
        # idempotent (UPSERT replace).
        eid = "resolver_" + sha256_hex(f"{canonical_key}|{master_id or ''}")[:24]

        payload = {
            "entity_id": eid,
            "canonical_key": canonical_key,
            "entity_type": entity_type,
            "canonical_surface": surface,
            "source_id": self._source_id(response),
            "canonical_id": master_id,  # None for a NEW_MASTER seed → its own node
            "merge_lineage": [canonical_key] if master_id else [],
            "merge_receipt": self._receipt(response).to_dict(),
            "extraction_method": "resolver",
            "extraction_class": f"resolver:{getattr(response, 'stage_id', '') or ''}",
        }
        res = persist(self.client, [payload], anti_alias=self._anti_alias)
        return res.persisted == 1

    # -- mapping helpers ---------------------------------------------------
    @staticmethod
    def _resolved_entity_type(response, master_id) -> str:
        """The resolved surface's type, taken from the chosen candidate if present."""
        for c in getattr(response, "candidates", ()) or ():
            if getattr(c, "master_id", None) == master_id:
                return getattr(c, "entity_type", "") or ""
        return ""

    @staticmethod
    def _source_id(response) -> str:
        """Provenance source for the write (document id when core supplies one)."""
        meta = getattr(response, "metadata", None) or {}
        doc = meta.get("document_id") if isinstance(meta, dict) else None
        return doc or f"resolver:{getattr(response, 'stage_id', '') or 'unknown'}"

    @staticmethod
    def _receipt(response) -> MergeReceipt:
        """Build the forensic receipt from a ResolutionResponse (confidence-context honest).

        A deterministic stage (no ``model_id``) → a deterministic receipt with no
        calibrated confidence (no context needed). A model stage binds the calibrated
        confidence to its full context ONLY when ``cascade_version`` +
        ``calibration_map_id`` are present (core carries them in
        ``response.metadata``); absent that, we record the model identity but DO NOT
        fabricate calibration provenance — the confidence is kept in the rationale so
        the confidence-context binding is never violated.
        """
        model_id = getattr(response, "model_id", None)
        stage = getattr(response, "stage_id", "") or ""
        conf = getattr(response, "calibrated_confidence", 0.0)
        if not model_id:
            return MergeReceipt.deterministic_exact(rationale=f"stage={stage}")
        meta = getattr(response, "metadata", None) or {}
        cascade_version = meta.get("cascade_version", "") if isinstance(meta, dict) else ""
        calibration_map_id = meta.get("calibration_map_id", "") if isinstance(meta, dict) else ""
        if cascade_version and calibration_map_id:
            return MergeReceipt(
                calibrated_confidence=conf, model_id=model_id,
                model_hash=getattr(response, "model_hash", "") or "",
                cascade_version=cascade_version, calibration_map_id=calibration_map_id,
                rationale=f"stage={stage}",
            )
        return MergeReceipt(
            model_id=model_id, model_hash=getattr(response, "model_hash", "") or "",
            rationale=(
                f"stage={stage}; calibrated_confidence={conf} (context incomplete — "
                "cascade_version/calibration_map_id absent from ResolutionResponse)"
            ),
        )
