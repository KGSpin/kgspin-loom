"""World-graph manifest models.

A world-graph is a **persisted reference manifest** — a *graph-of-graphs*
composed of ``source_graph_ids`` (the atoms), NOT a flattened entity/relationship
dump. The derived ent/rel id-set is resolved at view-time against the lake
(:mod:`kgspin_loom.engine.assembly`). These dataclasses are the typed in-memory
shape; :meth:`WorldGraphManifest.to_row` / :meth:`from_row` round-trip them
through the ``world_graph`` SurrealDB table.

Three nested concerns:

* :class:`Frontier` — the unexpanded-bridge queue. It lives IN the manifest record
  so the SSE expansion stream is **stateless and resumable**: a
  dropped/redeployed build resumes by reading the frontier from the database, not
  from in-memory server state.
* :class:`Provenance` — the comparability tuple (``code_sha`` / ``bundle_version``
  / ``pipeline_version`` / ``join_spec_version`` / ``generated_against_version`` /
  ``lens`` / ``N`` / ``K``) stamped at build time.
* :class:`WorldGraphManifest` — the record itself, with a ``status`` lifecycle
  (``building`` → ``bounded`` | ``complete``; ``scratch`` / ``abandoned`` for the
  retention job) and a ``bounded`` marker the circuit breaker sets.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

# World-graph lifecycle states (the ``status`` column vocabulary).
STATUS_BUILDING = "building"
STATUS_BOUNDED = "bounded"      # a server cap / memory breaker truncated the build
STATUS_COMPLETE = "complete"    # frontier drained within bounds
STATUS_SCRATCH = "scratch"      # an unsaved exploratory build (retention target)
STATUS_ABANDONED = "abandoned"  # a build whose client vanished (retention target)
STATUS_ARCHIVED = "archived"    # soft-deleted by the retention job (reversible)
VALID_STATUSES = frozenset(
    {STATUS_BUILDING, STATUS_BOUNDED, STATUS_COMPLETE, STATUS_SCRATCH,
     STATUS_ABANDONED, STATUS_ARCHIVED}
)

# Absolute hard backstop on N/K read from a persisted row (defense-in-depth). These are NOT the operational ceiling (that is
# ``GoGConfig.max_n``/``max_k``, which the engine re-clamps against on every use);
# they are a sanity bound so a tampered/corrupt DB row (n=10**9) can never drive
# the engine into an unbounded loop even before the engine clamps. Generous —
# well above any sane operational config.
MANIFEST_MAX_N = 16
MANIFEST_MAX_K = 1_000


def new_wg_id(seed: str, lens: str, salt: str = "") -> str:
    """A stable, content-addressed world-graph id (``wg`` + sha1 prefix).

    Derived from (seed, lens, salt) so the same seed+lens is reproducible while a
    caller-supplied ``salt`` (e.g. a request nonce) lets a user spawn distinct
    scratch graphs from the same seed. No wall-clock — ids stay deterministic and
    the build is replay-safe (the engine forbids ``Date.now()``-style nondeterminism).
    """
    raw = "|".join((seed.strip().lower(), lens.strip().lower(), salt))
    return "wg" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class Frontier:
    """The unexpanded-bridge queue persisted in the manifest.

    Each entry is a bridge the engine has discovered but not yet expanded: a
    shared canonical entity key + the depth it sits at + the source-graph that
    surfaced it. The queue IS the resumable cursor — re-running expansion (or
    ``expand-one-more-level``) reads from here, so no worker holds expansion
    state in memory. ``expanded_keys`` is the dedup ledger (a canonical key is
    only expanded once across the whole build).
    """

    # ordered queue of {"canonical_key", "depth", "from_source_graph_id", "score"}
    unexpanded_bridges: list[dict] = field(default_factory=list)
    # canonical keys already expanded — the across-build dedup set (rendered once).
    expanded_keys: list[str] = field(default_factory=list)
    # the deepest level reached so far (for expand-one-more-level / N+1).
    depth_reached: int = 0

    def is_empty(self) -> bool:
        return not self.unexpanded_bridges

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "Frontier":
        data = data or {}
        return cls(
            unexpanded_bridges=list(data.get("unexpanded_bridges", []) or []),
            expanded_keys=list(data.get("expanded_keys", []) or []),
            depth_reached=int(data.get("depth_reached", 0) or 0),
        )


@dataclass
class Provenance:
    """World-graph provenance comparability tuple."""

    lens: str = ""
    n: int = 0
    k: int = 0
    code_sha: str | None = None
    bundle_version: str | None = None
    pipeline_version: str | None = None
    join_spec_version: str | None = None
    # the lake/extraction version this graph was generated against — the pin that
    # makes "as-generated vs live" drift legible.
    generated_against_version: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "Provenance":
        data = data or {}
        known = {f for f in Provenance.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class WorldGraphManifest:
    """A persisted world-graph: references + frontier + provenance (NOT a flat dump)."""

    wg_id: str
    seed: str
    lens: str
    n: int = 0
    k: int = 0
    status: str = STATUS_BUILDING
    source_graph_ids: list[str] = field(default_factory=list)
    frontier: Frontier = field(default_factory=Frontier)
    provenance: Provenance = field(default_factory=Provenance)
    bounded: bool = False
    bounded_reason: str | None = None

    def add_source_graphs(self, sgids) -> int:
        """Append new source-graph ids (dedup, order-stable). Returns # added."""
        seen = set(self.source_graph_ids)
        added = 0
        for sgid in sgids:
            if sgid not in seen:
                self.source_graph_ids.append(sgid)
                seen.add(sgid)
                added += 1
        return added

    def mark_bounded(self, reason: str) -> None:
        """Stamp the graceful bounded marker (server cap / memory breaker tripped)."""
        self.bounded = True
        self.bounded_reason = reason
        self.status = STATUS_BOUNDED

    # -- SurrealDB row round-trip ------------------------------------------
    def to_row(self) -> dict:
        """Project to a ``world_graph`` row (frontier/provenance as nested objects)."""
        return {
            "wg_id": self.wg_id,
            "seed": self.seed,
            "lens": self.lens,
            "n": int(self.n),
            "k": int(self.k),
            "status": self.status,
            "source_graph_ids": list(self.source_graph_ids),
            "frontier": self.frontier.to_dict(),
            "bounded": bool(self.bounded),
            "bounded_reason": self.bounded_reason,
            "provenance": self.provenance.to_dict(),
            "join_spec_version": self.provenance.join_spec_version,
            "generated_against_version": self.provenance.generated_against_version,
        }

    @classmethod
    def from_row(cls, row: dict) -> "WorldGraphManifest":
        # Backstop-clamp N/K read from persistence (defense-in-depth):
        # a tampered row cannot smuggle an insane depth/breadth past the engine's
        # own per-use clamp against GoGConfig.max_n/max_k.
        n = max(0, min(MANIFEST_MAX_N, int(row.get("n", 0) or 0)))
        k = max(0, min(MANIFEST_MAX_K, int(row.get("k", 0) or 0)))
        return cls(
            wg_id=row["wg_id"],
            seed=row.get("seed", ""),
            lens=row.get("lens", ""),
            n=n,
            k=k,
            status=row.get("status", STATUS_BUILDING),
            source_graph_ids=list(row.get("source_graph_ids", []) or []),
            frontier=Frontier.from_dict(row.get("frontier")),
            provenance=Provenance.from_dict(row.get("provenance")),
            bounded=bool(row.get("bounded", False)),
            bounded_reason=row.get("bounded_reason"),
        )
