"""Conservative cross-type org snapper.

The existing snapping engine (``kgspin_loom.snapping``) resolves a
surface to a master by an EXACT identity-key match on exactly one master, gated by
surface-type ↔ master-type compatibility. This module extends that to the
cross-type case the GoG bridge needs: snapping a surface of one org-class type
(``RESEARCH_LAB|nvidia``) onto the SAME master a peer of a different org-class type
(``COMPANY|nvidia`` → ``NVDA``) already carries — so the two collapse to one
master ``canonical_id`` and the bridge stitches the corpora that disagree on TYPE.

What stays conservative (the whole risk surface of cross-type ER):

  * Eligibility is the DATA-DRIVEN :class:`TypeCompatibilityPolicy`. Only
    members of the same equivalence class (ORG: COMPANY/RESEARCH_LAB/ISSUER…) are
    eligible; a denylisted type (FOOD/PERSON…) is rejected BEFORE the identity test
    — ``FOOD|apple`` never reaches the ``apple`` org master (poison-hub guard).
  * The match is still EXACT identity (exact normalized legal name or shared
    ticker), single unambiguous master — reusing :class:`ExactMatcher` unchanged.
    No fuzzy, no LLM, no ticker/domain branches (acceptance: deterministic).
  * A "master" here is any already-resolved peer surface (an entity row that
    carries a ``canonical_id``) OR a real master-table row. Resolved peers are
    keyed by their normalized canonical surface, so ``RESEARCH_LAB|nvidia`` snaps
    onto the COMPANY peer's ``NVDA`` master id.

Output is a list of :class:`CrossTypeSnap` proposals (propose/measure — never a
live write; the write is the gated step in ``bridge.apply_snaps``). Each carries
a reversible :class:`MergeLineage`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.matchers.exact import ExactMatcher
from kgspin_loom.snapping.models.resolution import MasterCandidate
from kgspin_loom.snapping.normalize import normalize_for_match_strict
from kgspin_loom.snapping.type_policy import TypeCompatibilityPolicy, default_policy
from kgspin_loom.stitch.er.lineage import MergeLineage


@dataclass(frozen=True)
class PeerSurface:
    """An extracted surface considered for a cross-type snap (a lake entity row).

    ``canonical_id`` is its CURRENT resolution (``None`` if unresolved). A surface
    that already carries a ``canonical_id`` acts as a MASTER for its peers; an
    unresolved surface is a snap CANDIDATE seeking a master.
    """

    surface: str
    surface_type: str
    canonical_id: str | None = None
    entity_id: str = ""
    source_graph_id: str = ""

    @classmethod
    def from_row(cls, row: dict) -> "PeerSurface":
        return cls(
            surface=(row.get("canonical_surface") or "").strip()
            or (row.get("canonical_key") or "").split("|", 1)[-1],
            surface_type=row.get("entity_type", ""),
            canonical_id=(row.get("canonical_id") or None),
            entity_id=row.get("entity_id", ""),
            source_graph_id=row.get("source_id", ""),
        )


@dataclass(frozen=True)
class CrossTypeSnap:
    """A proposed cross-type snap of one surface onto a master canonical_id."""

    surface: str
    surface_type: str
    canonical_id: str
    master_type: str
    master_surface: str
    master_type_native: str
    snap_method: str
    snap_confidence: float
    shared_class: str
    reason: str
    lineage: MergeLineage

    def as_dict(self) -> dict:
        return {
            "surface": self.surface,
            "surface_type": self.surface_type,
            "canonical_id": self.canonical_id,
            "master_type": self.master_type,
            "master_surface": self.master_surface,
            "master_type_native": self.master_type_native,
            "snap_method": self.snap_method,
            "snap_confidence": self.snap_confidence,
            "shared_class": self.shared_class,
            "reason": self.reason,
            "lineage": self.lineage.to_dict(),
        }


@dataclass(frozen=True)
class CrossTypeRejection:
    """A surface the snapper considered but conservatively did NOT snap."""

    surface: str
    surface_type: str
    reason: str

    def as_dict(self) -> dict:
        return {"surface": self.surface, "surface_type": self.surface_type, "reason": self.reason}


class CrossTypeSnapper:
    """Propose conservative cross-type org snaps over a set of peer surfaces.

    Build the master set from (a) resolved peer surfaces (rows carrying a
    ``canonical_id``) and (b) optional explicit :class:`MasterCandidate`s, then run
    EXACT identity matching gated by the injected type policy.
    """

    def __init__(
        self,
        *,
        policy: TypeCompatibilityPolicy | None = None,
        config: SnapConfig | None = None,
    ) -> None:
        self.policy = policy or default_policy()
        self.config = config or SnapConfig()
        self.exact = ExactMatcher(self.config)

    # -- master construction ----------------------------------------------
    def _peer_master(self, peer: PeerSurface) -> MasterCandidate:
        """A resolved peer surface as a master keyed by its exact normalized name.

        The master table + native type are derived from the peer's OWN surface_type
        via the policy (NOT a default-COMPANY guess): a resolved
        ``COMPANY`` peer is a ``company_master`` of native type ``COMPANY``; a
        ``CLINICAL_TRIAL`` peer routes to ``clinical_master``. Callers only build a
        peer-master for IN-CLASS peers (denylisted/out-of-class peers are skipped),
        so a ``FOOD`` entity can never become an org master.
        """
        cid = peer.canonical_id or ""
        master_types = self.policy.master_types_for(peer.surface_type)
        # prefer a master table that matches the canonical_id prefix; else the first
        # (deterministic, sorted) master table the peer's class permits.
        prefix = cid.split(":", 1)[0] if ":" in cid else ""
        master_type = prefix if prefix in master_types else (master_types[0] if master_types else "")
        return MasterCandidate(
            canonical_id=cid,
            master_type=master_type,
            canonical_surface=peer.surface,
            # exact identity key: the peer's own surface as a NAME (the strong
            # shared-identity signal cross-type ER snaps on).
            exact_keys=[(peer.surface, "name")],
            soft_terms=[],
            search_terms=[peer.surface],
            # native type is the peer's ACTUAL surface type (used for cross-type
            # detection) — derived from data, never a hardcoded table→type map.
            variant={"native_entity_type": peer.surface_type,
                     "source_surface_type": peer.surface_type},
        )

    def _masters_from_peers(
        self, peers: Iterable[PeerSurface]
    ) -> dict[str, MasterCandidate]:
        """Build masters from resolved peers, deduped by canonical_id.

        Only IN-CLASS resolved peers become masters: a peer whose surface_type is
        denylisted or out of every equivalence class is SKIPPED (the
        denylist must guard the MASTER side too, else a resolved ``FOOD|apple``
        would become a master an ORG surface could snap onto). Distinct surfaces
        sharing a canonical_id contribute their name keys to the same master.
        """
        masters: dict[str, MasterCandidate] = {}
        for p in peers:
            if not p.canonical_id:
                continue
            if not self.policy.in_a_class(p.surface_type):
                continue  # denylisted / out-of-class peer is NOT a legitimate master
            existing = masters.get(p.canonical_id)
            if existing is None:
                masters[p.canonical_id] = self._peer_master(p)
            else:
                keys = list(existing.exact_keys)
                if (p.surface, "name") not in keys:
                    keys.append((p.surface, "name"))
                terms = list(existing.search_terms)
                if p.surface not in terms:
                    terms.append(p.surface)
                masters[p.canonical_id] = MasterCandidate(
                    canonical_id=existing.canonical_id,
                    master_type=existing.master_type,
                    canonical_surface=existing.canonical_surface,
                    exact_keys=keys,
                    soft_terms=existing.soft_terms,
                    search_terms=terms,
                    variant=existing.variant,
                )
        return masters

    # -- the propose pass --------------------------------------------------
    def propose(
        self,
        peers: Iterable[PeerSurface],
        *,
        extra_masters: Iterable[MasterCandidate] = (),
    ) -> tuple[list[CrossTypeSnap], list[CrossTypeRejection]]:
        """Propose cross-type snaps for the UNRESOLVED peers against the masters.

        Returns ``(snaps, rejections)``. A snap is proposed only when the surface
        exact-matches exactly one TYPE-COMPATIBLE master of a DIFFERENT native type
        (genuinely cross-type) within the same equivalence class.
        """
        peers = list(peers)
        masters = self._masters_from_peers(peers)
        for m in extra_masters:
            masters.setdefault(m.canonical_id, m)
        master_list = list(masters.values())

        snaps: list[CrossTypeSnap] = []
        rejections: list[CrossTypeRejection] = []
        for p in peers:
            if p.canonical_id:
                continue  # already resolved — it is a master, not a candidate
            outcome = self._propose_one(p, master_list)
            if isinstance(outcome, CrossTypeSnap):
                snaps.append(outcome)
            else:
                rejections.append(outcome)
        return snaps, rejections

    def _propose_one(
        self, peer: PeerSurface, master_list: list[MasterCandidate]
    ) -> CrossTypeSnap | CrossTypeRejection:
        # 1) type-compatibility gate (data-driven): which masters is this surface
        #    even ELIGIBLE to snap onto? A denylisted type (FOOD) keeps none.
        eligible = [
            m
            for m in master_list
            if self.policy.compatible(peer.surface_type, m.master_type)
        ]
        if not eligible:
            if not self.policy.in_a_class(peer.surface_type):
                reason = ("type_incompatible: surface type is denylisted/out-of-class "
                          "(poison-hub guard — never snaps onto a master of another class)")
            else:
                reason = ("no_eligible_master: no type-compatible master surface exists "
                          "for this in-class surface")
            return CrossTypeRejection(peer.surface, peer.surface_type, reason=reason)
        # 2) EXACT identity match on exactly one eligible master (reused, unchanged).
        outcome = self.exact.match(peer.surface, eligible)
        if not outcome.matched or outcome.candidate is None:
            return CrossTypeRejection(
                peer.surface, peer.surface_type,
                reason=outcome.reason,
            )
        cand = outcome.candidate
        native = cand.variant.get("native_entity_type", "")
        # 3) require it to be genuinely CROSS-TYPE but same CLASS (else it's a plain
        #    same-type snap the base engine already handles — not this module's job).
        if _norm(peer.surface_type) == _norm(native):
            return CrossTypeRejection(
                peer.surface, peer.surface_type,
                reason="same_type_snap: not a cross-type case (handled by base snapper)",
            )
        # 4) ambiguous-suffix guard: a cross-type merge must NOT
        #    hinge on peeling an identity-bearing suffix (group/holdings/company/co).
        #    Require the surface to equal a master key under the STRICT normalizer
        #    (or raw) — "Liberty Group" vs "Liberty" survives only the lenient
        #    normalizer, so it is refused here.
        if not _strong_identity(peer.surface, cand):
            return CrossTypeRejection(
                peer.surface, peer.surface_type,
                reason="ambiguous_suffix_difference: cross-type equality relied on "
                       "peeling an identity-bearing suffix (group/holdings/company/co) "
                       "— refused",
            )
        shared = self.policy.shared_class_name(peer.surface_type, native) or (
            self.policy.class_names_for(peer.surface_type) or ("",)
        )[0]
        lineage = MergeLineage(
            surface=peer.surface,
            surface_type=peer.surface_type,
            merged_canonical_id=cand.canonical_id,
            master_type=cand.master_type,
            snap_method=outcome.snap_method,
            snap_confidence=outcome.confidence,
            original_canonical_id=peer.canonical_id,  # None → restores its own key
            shared_class=shared,
            cross_type=True,
            reason="cross_type_exact_identity_match",
        )
        return CrossTypeSnap(
            surface=peer.surface,
            surface_type=peer.surface_type,
            canonical_id=cand.canonical_id,
            master_type=cand.master_type,
            master_surface=cand.canonical_surface,
            master_type_native=native,
            snap_method=outcome.snap_method,
            snap_confidence=outcome.confidence,
            shared_class=shared,
            reason="cross_type_exact_identity_match",
            lineage=lineage,
        )


def _norm(t: str) -> str:
    return (t or "").strip().upper()


def _strong_identity(surface: str, cand: MasterCandidate) -> bool:
    """Does ``surface`` match a master key WITHOUT relying on an ambiguous suffix?

    True iff some master exact-key term is raw-equal to the surface OR equal under
    the STRICT normalizer (which keeps group/holdings/company/co). A match that only
    holds under the lenient normalizer (an ambiguous suffix was peeled) returns
    False → the cross-type snap is refused.
    """
    raw = (surface or "").strip()
    s_strict = normalize_for_match_strict(raw)
    for term, _kt in cand.exact_keys:
        t = (term or "").strip()
        if raw == t:
            return True
        if s_strict and normalize_for_match_strict(t) == s_strict:
            return True
    return False
