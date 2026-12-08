"""Injectable merge/cluster policy + the policy-driven clustering pass.

loom is a DOMAIN-AGNOSTIC OSS engine: it ships
the **mechanics** of tiered-merge clustering and the **policy SHAPE** the caller fills,
but ZERO domain content — no entity classes, no master-type bindings, no merge tiers
populated with domain signal kinds. The calling application injects all of that.

Two pieces:

  * :class:`MergePolicy` — the frozen, injectable risk dial, mirroring the
    :class:`~kgspin_loom.stitch.naive_join.JoinPolicy` /
    :class:`~kgspin_loom.snapping.trust.TrustPolicy` injection pattern. It carries the
    SHAPES for the ordinal merge tiers (which signal kinds each admits), the
    cannot-link rule, the alias-kind→key-type map, and optional RIS/CCA overrides. The
    loom default is EMPTY (admits nothing) → identity clustering.

  * :func:`cluster_view_by_policy` — the clustering pass, invoked from
    :func:`kgspin_loom.engine.assembly.resolve_view`. It clusters the resolved
    bridge-key nodes by **master-anchored equivalence** at the dialed tier, with the
    **cannot-link veto** and a linkage guard that is explicitly **NOT single-linkage**
    (the cluster is a STAR around a master anchor, never a transitive surface chain —
    so an ``A~B~C~D`` fixture with no shared master can never megablob).

DB-agnostic, deterministic, no calibration (that is Phase B). Pure functions over the
already-assembled in-memory index state.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum

from kgspin_loom.engine.corroboration_propagation import (
    CCA_MIN_CORPORA,
    RIS_MIN_INDEPENDENT_SOURCES,
    SIGNAL_CCA,
    SIGNAL_MASTER_SNAP,
    SIGNAL_RIS,
    corpus_of,
    independent_source_of,
)
from kgspin_loom.snapping.port_candidates import ALIAS_KIND_TO_KEY_TYPE
from kgspin_loom.stitch.naive_join import normalize_surface

# The NON-MASTER normalized-exact merge signal kind (domain-agnostic). A
# master-LESS node fires this kind for the type-scoped normalized-exact rung; the caller
# admits it at PERMISSIVE tiers (BALANCED/AGGRESSIVE) and EXCLUDES it at STRICT, exactly
# like every other signal kind — so the rung inherits the tier dial with no new gate. It
# is NOT baked into any tier here (loom ships empty tier_signals); the caller wires it in.
SIGNAL_NONMASTER_EXACT = "nonmaster:normalized_exact"

# The default cluster-size TRIPWIRE: a telemetry threshold, NOT a refuse gate.
# When a single type-scoped normalized-exact equivalence class folds ≥ this many members
# the tripwire fires into telemetry (it feeds the measurement gate). It NEVER declines a
# merge by default — many exact matches ≈ a real shared concept (the no-megablob bound is
# exact-equality equivalence classes, not this number). A ``MergePolicy`` may dial an
# explicit ``nonmaster_decline_over`` to refuse oversized classes at a conservative tier.
NONMASTER_CLUSTER_TRIPWIRE = 25

# The non-master rung's normalizer CONTRACT version. Bumped whenever
# ``_nonmaster_exact_key``'s surface normalization changes in a way that shifts which
# surfaces share a key — the deterministic plural fold ("GPUs" now shares a key with
# "GPU") is the v1->v2 bump; the mis-fold guards (short-token/vowel/-sis guards, the irregular-fold map — "caches" now folds to "cache", "axes"/"news"/
# "windows" no longer fold) are the v2->v3 bump. A cached snapshot materialized under an
# OLDER version must cross-miss so it is never served stale non-master clustering
# (mirrors the tripwire keying's only-relevant-when-it-matters shape:
# :meth:`MergePolicy.fingerprint` folds this in ONLY for policies that actually admit the
# non-master rung, so a MASTER_SNAP-only caller's cache is untouched by a normalizer bump
# it never exercises). Unlike the tripwire/decline dial, there is no "default/off" VALUE
# to compare against here — the normalizer is a code contract shared by every
# rung-admitting policy, so the version itself is what changed.
NONMASTER_NORMALIZER_VERSION = 3


class MergeTier(IntEnum):
    """The ordinal merge-aggressiveness dial.

    Ordinal by intent (``STRICT < BALANCED < AGGRESSIVE``): a higher tier is meant to
    admit a SUPERSET of the signal kinds a lower one does. loom does not enforce the
    nesting — the caller owns which kinds each tier admits — but the ordinality is the
    contract the dial is read against. NO domain meaning is attached to the tiers here;
    they are empty slots the caller fills.
    """

    STRICT = 0
    BALANCED = 1
    AGGRESSIVE = 2


def _empty_tier_signals() -> dict[MergeTier, frozenset[str]]:
    return {t: frozenset() for t in MergeTier}


@dataclass(frozen=True)
class MergePolicy:
    """Caller-injected clustering policy — the merge risk dial (domain-agnostic).

    A frozen data object the caller FILLS with its domain specifics; loom ships only
    the shape + an EMPTY default that clusters nothing (identity). Reuse before adding
    a knob: RIS/CCA thresholds reuse the corroboration-propagation module globals; the
    alias map reuses the existing ``ALIAS_KIND_TO_KEY_TYPE`` fixture.
    """

    # the active dial.
    tier: MergeTier = MergeTier.BALANCED

    # tier → the set of signal KINDS admitted as merge evidence at that tier. A node
    # joins its master-anchor's cluster iff one of its fired signal kinds is admitted at
    # the dialed tier. loom ships EMPTY maps for every tier → nothing admitted →
    # identity clustering (the no-op default). The caller supplies the kinds (loom's own
    # snap-method / corroboration vocabulary — ``master_snap`` / ``RIS`` / ``CCA`` /
    # ``exact:*`` / ``fuzzy:*`` — or the caller's own labels). NO kind is baked in here.
    tier_signals: Mapping[MergeTier, frozenset[str]] = field(
        default_factory=_empty_tier_signals
    )

    # cannot-link: a node that itself resolves to an authoritative master must NEVER be
    # absorbed into a DIFFERENT master — a hard non-merge regardless of signal (the
    # safety floor). Enabled by default.
    cannot_link_distinct_masters: bool = True

    # alias-kind → exact-identity key-type. The hardcoded ``ALIAS_KIND_TO_KEY_TYPE`` is
    # the DEFAULT (a fixture so existing candidate-gen is unchanged); the caller may
    # supply its own kinds. Consumed by the candidate-gen path (``port_candidates``).
    alias_kind_to_key_type: Mapping[str, str] = field(
        default_factory=lambda: dict(ALIAS_KIND_TO_KEY_TYPE)
    )

    # RIS/CCA thresholds stay loom system-global defaults (``None`` → the module
    # constants in ``corroboration_propagation``); the caller may override per policy.
    ris_min_independent_sources: int | None = None
    cca_min_corpora: int | None = None

    # The NON-MASTER normalized-exact rung's telemetry tripwire + optional
    # decline dial. ``nonmaster_cluster_tripwire`` is a TELEMETRY threshold only (the
    # measurement gate): a class this big fires the tripwire in telemetry but is STILL
    # merged (many exact matches ≈ a real shared concept — never a default refuse).
    # ``nonmaster_decline_over`` is the OPT-IN decline dial: when set (a conservative
    # tier's choice), an equivalence class strictly LARGER than it is left UN-merged.
    # ``None`` (the default) ⇒ never refuse — the no-megablob bound is exact-equality
    # equivalence classes + deterministic representative, NOT the tripwire.
    nonmaster_cluster_tripwire: int = NONMASTER_CLUSTER_TRIPWIRE
    nonmaster_decline_over: int | None = None

    # -- the contract ------------------------------------------------------
    def admitted_signals(self) -> frozenset[str]:
        """The signal kinds that admit a merge at the currently-dialed tier."""
        return frozenset(self.tier_signals.get(self.tier, frozenset()))

    def admits(self, signal_kinds) -> bool:
        """Does any fired signal kind admit a merge at the dialed tier?"""
        admitted = self.admitted_signals()
        return bool(admitted and (set(signal_kinds) & admitted))

    def is_identity(self) -> bool:
        """True when the dialed tier admits NOTHING → clustering is the identity map.

        The no-op fast path :func:`cluster_view_by_policy` / ``resolve_view`` use to
        stay byte-identical to the pre-policy behaviour.
        """
        return not self.admitted_signals()

    def ris_threshold(self) -> int:
        return (
            self.ris_min_independent_sources
            if self.ris_min_independent_sources is not None
            else RIS_MIN_INDEPENDENT_SOURCES
        )

    def cca_threshold(self) -> int:
        return (
            self.cca_min_corpora
            if self.cca_min_corpora is not None
            else CCA_MIN_CORPORA
        )

    def fingerprint(self) -> str:
        """Stable cache-key fingerprint of the MERGE-AFFECTING dial state.

        The tier is a per-REQUEST dial, so a graph materialized under one
        tier then opened under another must NOT return the first tier's snapshot. This
        fingerprint is folded into the snapshot cache key so each tier caches
        independently (no stale cross-tier hit).

        An identity policy (admits nothing → clustering is the identity map) returns
        the EMPTY string, so a no-op / ``None`` / :data:`IDENTITY_MERGE_POLICY` keys the
        cache identically to the pre-policy behaviour — un-injected callers byte-for-byte
        unchanged. A non-identity policy returns a short stable hash over exactly what
        changes the clustered view: the dialed tier, the signal kinds admitted at that
        tier, the RIS/CCA thresholds, and the cannot-link flag.
        """
        if self.is_identity():
            return ""
        parts = [
            str(int(self.tier)),
            ",".join(sorted(self.admitted_signals())),
            str(self.ris_threshold()),
            str(self.cca_threshold()),
            "1" if self.cannot_link_distinct_masters else "0",
        ]
        # The decline dial CHANGES the clustered view (it can leave an oversized class
        # un-merged), so it folds into the cache key — but ONLY when set, so a policy that
        # never declines keys the cache byte-identically to before this field existed.
        if self.nonmaster_decline_over is not None:
            parts.append(f"d{self.nonmaster_decline_over}")
        # The tripwire never changes the clustered VIEW, but its threshold and fired-count
        # ARE embedded in the cached snapshot stats (``cluster_telemetry``), which the
        # caller's measurement gate consumes — so a re-dialed tripwire on the SAME view must
        # not serve the prior tripwire's stale telemetry from cache.
        # Fold it in ONLY when it differs from the default, mirroring the decline dial, so a
        # policy that leaves the tripwire at its default keys the cache byte-identically to
        # before this field existed (no global cold-miss).
        if self.nonmaster_cluster_tripwire != NONMASTER_CLUSTER_TRIPWIRE:
            parts.append(f"t{self.nonmaster_cluster_tripwire}")
        # The non-master rung's normalizer contract changed (plural
        # fold). Fold the version in ONLY for policies that actually admit the rung — a
        # policy that never runs pass-2 never exercises `_nonmaster_exact_key`, so its
        # cache is untouched by a normalizer bump it can't observe (mirrors the tripwire's
        # only-when-relevant shape). A policy that DOES admit the rung gets a version token
        # unconditionally (no "default" version exists to compare against), so any snapshot
        # cached under the pre-fold normalizer cross-misses on this deploy.
        if self.admits({SIGNAL_NONMASTER_EXACT}):
            parts.append(f"n{NONMASTER_NORMALIZER_VERSION}")
        return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


# The process-wide no-op default: admits nothing → resolve_view is byte-unchanged.
IDENTITY_MERGE_POLICY = MergePolicy(tier_signals=_empty_tier_signals())


def policy_fingerprint(policy: MergePolicy | None) -> str:
    """None-safe snapshot-cache fingerprint.

    ``None`` and any identity policy both fingerprint to the EMPTY string, so the
    un-injected / no-op path keys the cache exactly as it did pre-policy.
    """
    return policy.fingerprint() if policy is not None else ""


def signal_kinds_for(bridge_key: str, refs, snap, index, policy: MergePolicy) -> frozenset[str]:
    """The merge-signal kinds a resolved node fires (domain-agnostic vocabulary).

    Reuses the corroboration signals (master-snap / RIS / CCA) WITHOUT overloading the
    per-node :func:`~kgspin_loom.engine.corroboration_propagation.corroborate_node`
    pass — the clustering is a distinct pass. Adds the snap-method label so a
    caller can dial tiers on snap precision (admit ``exact:*`` at STRICT, ``fuzzy:*``
    only at AGGRESSIVE). RIS/CCA honour the policy overrides else the module globals.
    """
    kinds: set[str] = set()
    if snap:
        kinds.add(SIGNAL_MASTER_SNAP)
        method = (snap.get("snap_method") or "").strip()
        if method:
            kinds.add(method)
    independent = {independent_source_of(s, index.source_meta) for s in refs}
    corpora = {corpus_of(s, index.source_meta) for s in refs}
    if len(independent) >= policy.ris_threshold():
        kinds.add(SIGNAL_RIS)
    if len(corpora) >= policy.cca_threshold():
        kinds.add(SIGNAL_CCA)
    return frozenset(kinds)


def _find(rep: dict[str, str], b: str) -> str:
    """Resolve a node to its cluster representative (cycle-safe path-compression)."""
    seen: set[str] = set()
    while rep.get(b, b) != b and b not in seen:
        seen.add(b)
        b = rep[b]
    return b


def _nonmaster_exact_key(bridge_key: str, index) -> tuple[str, str] | None:
    """The TYPE-SCOPED normalized-exact key of a node, or ``None``.

    ``(entity_type, normalized_surface)`` — reusing the join layer's domain-blind
    :func:`~kgspin_loom.stitch.naive_join.normalize_surface` (``lower`` + ``&``→``and`` +
    whitespace-collapse + trailing-punct strip + a deterministic English plural fold on
    the final token — NO stemming, NO domain content). The TYPE scope is what
    keeps ``apple``-COMPANY and ``apple``-OFFERING in DISTINCT classes: they never share
    a key. ``None`` when the surface normalizes to empty (nothing to key on).
    """
    meta = getattr(index, "key_meta", {}).get(bridge_key, {})
    etype = (meta.get("entity_type") or "").strip().upper()
    norm = normalize_surface(meta.get("canonical_surface") or "", fold_plural=True)
    if not norm:
        return None
    return (etype, norm)


def _surface_plural_folded(bridge_key: str, index) -> bool:
    """Did the plural fold actually change this node's normalized surface?

    The telemetry primitive: a member is
    "plural-folded" when its base (unfolded) normalize differs from the folded key —
    i.e. it is a surface like "GPUs" whose merge into a class is directly attributable to
    the plural fold, as opposed to a surface like "GPU" that was already exact-equal.
    """
    meta = getattr(index, "key_meta", {}).get(bridge_key, {})
    raw = meta.get("canonical_surface") or ""
    return normalize_surface(raw) != normalize_surface(raw, fold_plural=True)


def _is_master_node(bridge_key: str, index, master_ids: set[str]) -> bool:
    """True when a node is master-DATA (mastered / an authoritative anchor).

    Master nodes are pass-1's domain and are EXCLUDED from the non-master
    normalized-exact rung: a node is master-ish when a snap points AT it (it is an
    anchor in ``master_ids``) or its render meta carries a ``master_type`` /
    ``canonical_id``. Keeping masters out of pass-2 is the cannot-link floor for the
    non-master rung — a master is never absorbed by a bare surface-exact match.
    """
    if bridge_key in master_ids:
        return True
    meta = getattr(index, "key_meta", {}).get(bridge_key, {})
    return bool(meta.get("master_type") or (meta.get("canonical_id") or "").strip())


def cluster_view_by_policy(
    node_sources: dict[str, list[str]],
    index,
    *,
    policy: MergePolicy | None,
    telemetry: dict | None = None,
) -> dict[str, str]:
    """Cluster the resolved bridge-key nodes by the injected merge policy.

    **Master-ANCHORED equivalence.** A node merges ONLY into the master it resolved to
    (its snap ``canonical_id``), never node-to-node — so each cluster is a STAR around
    one master anchor, NOT a transitive single-linkage chain. That is the no-megablob
    guarantee: an ``A~B~C~D`` fixture whose members do not share ONE master anchor can
    never collapse into a single blob.

    A node joins its anchor's cluster iff **all** hold:
      * the anchor master is itself rendered in this view (no island merge);
      * the node's fired signal kinds are admitted at the dialed tier
        (:meth:`MergePolicy.admits` — the linkage guard);
      * the **cannot-link veto** does not fire — the node does not itself resolve to a
        DIFFERENT authoritative master (endpoints resolving to different masters ⇒ a
        hard non-merge).

    Returns ``{bridge_key -> representative}``: the anchor master id for a merged node,
    else the node's own id. An identity / ``None`` policy maps every node to itself —
    the fast path ``resolve_view`` relies on to stay byte-identical to today.

    **Pass 2 — the NON-MASTER, type-scoped normalized-exact rung.** Nodes that
    did NOT master-anchor in pass 1 and are not master-data cluster by their
    :func:`_nonmaster_exact_key` — an EQUIVALENCE-CLASS union on the IDENTICAL key (no
    transitive chaining, no fuzzy predicate: exact-equality classes are the no-megablob
    bound). Admitted ONLY when the policy admits :data:`SIGNAL_NONMASTER_EXACT` at the
    dialed tier — so a caller wires it into BALANCED/AGGRESSIVE and STRICT excludes it.
    The representative is the deterministic ``min`` bridge key of the class; a cluster-size
    tripwire feeds ``telemetry`` (never a default refuse — an opt-in
    ``policy.nonmaster_decline_over`` may leave oversized classes un-merged).

    ``telemetry`` (optional out-param) is filled with the non-master-rung measurements
    (class count, folded members, max class size, tripwire) when the rung runs; left
    untouched under identity so the no-op path is unobservable.
    """
    rep: dict[str, str] = {b: b for b in node_sources}
    if policy is None or policy.is_identity():
        return rep

    snapped = index.snapped_bridge_keys
    # the authoritative master ids any snap points at — the "is this node itself a
    # master?" test for the cannot-link veto.
    master_ids = {
        (s.get("canonical_id") or "").strip()
        for s in snapped.values()
        if (s.get("canonical_id") or "").strip()
    }

    for bkey, refs in node_sources.items():
        snap = snapped.get(bkey)
        if not snap:
            continue
        anchor = (snap.get("canonical_id") or "").strip()
        if not anchor or anchor == bkey:
            continue  # unsnapped, or the node already IS its own master
        if anchor not in node_sources:
            continue  # the master is not rendered here → no island to merge into
        # cannot-link veto: a node that is itself an authoritative master is
        # never absorbed into a different master.
        if policy.cannot_link_distinct_masters and bkey in master_ids:
            continue
        kinds = signal_kinds_for(bkey, refs, snap, index, policy)
        if not policy.admits(kinds):
            continue
        rep[bkey] = anchor

    # ── Pass 2 — the NON-MASTER type-scoped normalized-exact rung ────────────────────
    # Fires ONLY when the caller admits the non-master signal kind at the dialed tier
    # (STRICT excludes it by not listing it). Groups the still-unmerged, non-master nodes
    # into exact-equality classes keyed by (type, normalized-surface) and folds each class
    # onto its deterministic ``min`` representative. Equivalence-class union on the
    # IDENTICAL key only — never node-to-node transitive linkage, never a fuzzy predicate.
    if policy.admits({SIGNAL_NONMASTER_EXACT}):
        buckets: dict[tuple[str, str], list[str]] = {}
        for bkey in node_sources:
            if rep.get(bkey, bkey) != bkey:
                continue  # already folded onto a master in pass 1
            if bkey in snapped or _is_master_node(bkey, index, master_ids):
                continue  # master-data is pass-1's domain — excluded (cannot-link floor)
            key = _nonmaster_exact_key(bkey, index)
            if key is None:
                continue
            buckets.setdefault(key, []).append(bkey)

        decline_over = policy.nonmaster_decline_over
        tripwire = policy.nonmaster_cluster_tripwire
        classes = 0
        merged_members = 0
        max_class_size = 0
        tripwire_fired = 0
        declined = 0
        plural_fold_merged_count = 0
        for _key, members in buckets.items():
            if len(members) < 2:
                continue
            size = len(members)
            classes += 1
            max_class_size = max(max_class_size, size)
            if size >= tripwire:
                tripwire_fired += 1
            # the decline dial is OPT-IN (default None → never refuse). An oversized class
            # is left un-merged (members keep their own ids) but STILL counted in telemetry.
            if decline_over is not None and size > decline_over:
                declined += 1
                continue
            anchor = min(members)
            # Telemetry: is this class attributable to the plural
            # fold? Checked over ALL members (not just the non-anchor ones) — the
            # deterministic `min` representative is a bridge-KEY string comparison, so the
            # plural-shaped surface can end up as the anchor itself (e.g. "GPUs" sorts
            # before "GPU" on their bridge keys) and would be silently missed if only the
            # non-anchor members were checked.
            class_is_plural_attributable = any(_surface_plural_folded(mm, index) for mm in members)
            for m in members:
                if m != anchor:
                    rep[m] = anchor
                    merged_members += 1
                    if class_is_plural_attributable:
                        plural_fold_merged_count += 1

        if telemetry is not None:
            telemetry.update({
                "nonmaster_classes": classes,
                "nonmaster_merged_members": merged_members,
                "nonmaster_max_class_size": max_class_size,
                "nonmaster_tripwire_threshold": tripwire,
                "nonmaster_tripwire_fired": tripwire_fired,
                "nonmaster_declined_classes": declined,
                "normalize.plural_fold.merged_count": plural_fold_merged_count,
            })

    return {b: _find(rep, b) for b in rep}
