"""Negative-master / anti-alias registry.

A deterministic "NEVER merge" store: a hard, human-asserted constraint that two
canonical entities must stay distinct. It exists because some surface pairs are
*confusers* — they look mergeable to a similarity model but are genuinely different
real-world entities (``NVIDIA CORP`` ⊥ ``NVIDIA DRIVE``; the Apple-fruit ⊥
Apple-tech cross-domain collision). When a human unmerges a bad merge, the pair is
written here so the system NEVER makes that mistake again — self-healing.

Two properties:

  * **O(1) pre-check.** Membership is keyed by an order-independent
    :func:`anti_alias_pair_key` (``min(a,b)::max(a,b)`` of the normalized members),
    so "is this candidate snap forbidden?" is a single hash/index lookup — never a
    scan. The live store backs it with the ``anti_alias_pair_uniq`` UNIQUE index.

  * **Tagged ``manual_correction``.** Every row records
    ``origin='manual_correction'`` so a downstream tuning tool does NOT treat these hard,
    human-unmerged pairs as random/unlabeled negatives (which would over-fit the
    hard cases). The tag is the schema default and is asserted on write.

The registry works offline (in-memory) for unit tests and against a live
an injected store client for integration — same API, the only
difference is where the row lands.
"""

from __future__ import annotations

from typing import Any

from kgspin_loom.stitch.naive_join import normalize_surface

# The one and only origin tag for an unmerge-written row.
MANUAL_CORRECTION = "manual_correction"


def normalize_member(member: str) -> str:
    """Normalize one member of a pair for order-independent keying.

    A member may be a canonical id (``NVDA``, opaque — kept as-is, lowercased) or a
    raw surface. We lowercase + collapse whitespace via the shared normalizer so
    ``"NVIDIA CORP"`` and ``"nvidia corp"`` key identically; we do NOT strip legal
    suffixes here — the registry stores the EXACT confuser the human flagged.
    """
    m = (member or "").strip()
    if not m:
        raise ValueError("anti-alias member may not be empty")
    return normalize_surface(m)


def anti_alias_pair_key(a: str, b: str) -> str:
    """Order-independent key for the pair ``{a, b}`` — the O(1) lookup key.

    ``min::max`` of the two normalized members, so ``key(a,b) == key(b,a)``. A pair
    of a member with itself is meaningless (an entity is never its own confuser) and
    raises — that would otherwise be a silent no-op constraint.
    """
    na, nb = normalize_member(a), normalize_member(b)
    if na == nb:
        raise ValueError(f"anti-alias pair must be two DISTINCT members (got {a!r} twice)")
    lo, hi = sorted((na, nb))
    return f"{lo}::{hi}"


class AntiAliasRegistry:
    """The negative-master store. O(1) ``is_blocked`` pre-checks; ``block`` to add.

    Construct with a ``LoomClient`` for the live store, or with no client for an
    in-memory store (unit tests / a pure pre-check cache). The in-memory set mirrors
    the live ``pair_key`` UNIQUE index exactly, so behaviour is identical offline.
    """

    def __init__(self, client=None, *, on_block=None) -> None:
        self._client = client
        # in-memory mirror: pair_key -> row (also the sole store when client is None)
        self._pairs: dict[str, dict[str, Any]] = {}
        # Demotion enqueue seam: an optional
        # callback fired with the written negative-master row whenever an unmerge /
        # re-resolve records a hard negative. The application wires this to
        # kgspin_loom.gate.projection.rederive_incident_edges so the unmerged
        # entity's incident edges are re-derived THROUGH THE GATE — no silent drift.
        self._on_block = on_block
        if client is not None:
            self._load_from_client()

    def _load_from_client(self) -> None:
        rows = self._client.query("SELECT * FROM anti_alias;") or []
        for r in rows:
            self._pairs[r["pair_key"]] = r

    # -- the O(1) pre-check ---------------------------------------------
    def is_blocked(self, a: str, b: str) -> bool:
        """True iff merging ``a`` and ``b`` is forbidden — O(1), never a scan.

        Resolves the in-memory mirror first (built once at construction); a live
        registry keeps the mirror authoritative because every :meth:`block` updates
        both. The optional live fallback is the ``pair_key`` UNIQUE index — still
        O(1), never a table scan.
        """
        try:
            key = anti_alias_pair_key(a, b)
        except ValueError:
            return False
        if key in self._pairs:
            return True
        if self._client is not None:
            rows = self._client.query(
                "SELECT pair_key FROM anti_alias WHERE pair_key = $k LIMIT 1;", {"k": key}
            )
            if rows:
                self._pairs[key] = {"pair_key": key}
                return True
        return False

    # -- write a hard negative (the unmerge endpoint calls this) -----------
    def block(
        self,
        a: str,
        b: str,
        *,
        reason: str = "",
        source_entity_id: str | None = None,
        origin: str = MANUAL_CORRECTION,
    ) -> dict[str, Any]:
        """Record that ``a`` and ``b`` must NEVER merge. Idempotent (keyed by pair).

        ``origin`` defaults to (and is asserted to be) ``manual_correction``:
        these are hard human negatives, not sampled ones. Returns the registry row;
        persists to the live store when a client is attached.
        """
        if origin != MANUAL_CORRECTION:
            # An unmerge-written negative is a manual correction.
            raise ValueError(
                f"anti-alias rows must be tagged {MANUAL_CORRECTION!r}, not {origin!r}"
            )
        key = anti_alias_pair_key(a, b)
        lo, hi = key.split("::", 1)
        row = {
            "pair_key": key,
            "left_key": lo,
            "right_key": hi,
            "reason": reason,
            "origin": origin,
            "source_entity_id": source_entity_id,
        }
        self._pairs[key] = row
        if self._client is not None:
            self._client.upsert_anti_alias([row])
        # §1b demotion obligation: enqueue the unmerged entity's incident edges for
        # re-derivation through the gate (no silent drift). Best-effort — the negative
        # is already durably recorded; a re-derive failure must not unwind it.
        if self._on_block is not None:
            self._on_block(row)
        return row

    def __contains__(self, pair) -> bool:
        a, b = pair
        return self.is_blocked(a, b)

    def __len__(self) -> int:
        return len(self._pairs)

    def all_pairs(self) -> list[dict[str, Any]]:
        """Every blocked pair (the registry's current contents, order-stable)."""
        return [self._pairs[k] for k in sorted(self._pairs)]
