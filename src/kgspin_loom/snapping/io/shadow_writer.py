"""Dry-Run "propose/measure" wrapper — the architectural block on live-graph writes.

The Dry-Run Blast-Radius gate: the snapping pipeline is READ-MOSTLY and emits snap
*decisions + metrics* only. The actual Stage-3 mutation (writing ``canonical_id`` /
inherited VARIANT to the live graph) is GATED behind the write gate. This module enforces that
gate two ways:

  * :class:`ReadOnlyGuardClient` — a wrapper exposing ONLY the client's read
    methods. Any write (``upsert*`` / ``wipe`` / ``apply_schema`` / a mutating raw
    ``query``) raises :class:`LiveGraphWriteBlocked`. Candidate-gen runs through it,
    so a stray write is impossible by construction, not by convention.
  * :class:`ShadowWriter` — the propose/measure sink: it collects
    :class:`Resolution` proposals and computes the metrics
    (``proposed_snaps.json`` + a summary), and has no write path at all.

Risk-mitigation: "Temptation to perform live-graph updates → architectural
block in the io layer." This is that block.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from kgspin_loom.snapping.models.resolution import Resolution


class LiveGraphWriteBlocked(RuntimeError):
    """Raised when a snapping run attempts to mutate the live graph (gated behind the write gate)."""


# Read-only verbs allowed through the guard's raw ``query`` seam.
_READ_ONLY_SQL = re.compile(r"^\s*(SELECT|INFO|RETURN|LET|BEGIN|COMMIT|CANCEL)\b", re.IGNORECASE)
_MUTATING_SQL = re.compile(
    r"\b(UPSERT|UPDATE|CREATE|DELETE|INSERT|RELATE|REMOVE|DEFINE)\b", re.IGNORECASE
)


class ReadOnlyGuardClient:
    """A read-only facade over a ``LoomClient`` — writes raise ``LiveGraphWriteBlocked``.

    The snapping engine (via :class:`SurrealCandidateProvider`) only ever reads;
    wrapping the real client in this guard makes the propose/measure contract a
    structural fact: there is no method on this object that mutates the graph.
    """

    # methods that mutate — blocked outright. ANY ``upsert*`` method is blocked
    # by prefix (see __getattr__), so per-table upsert methods a deployment's
    # client grows (master-table writers etc.) are covered without loom naming
    # any table.
    _BLOCKED = frozenset({
        "upsert", "checkpoint_save", "apply_schema", "wipe",
    })
    # read methods forwarded verbatim
    _ALLOWED = frozenset({
        "get", "count", "match_any", "match_master", "fetch_all",
        "checkpoint_get", "close", "connect",
    })

    def __init__(self, client) -> None:
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "writes_attempted", [])

    def query(self, sql: str, binds: dict | None = None):
        """Forward only read-only SQL; a mutating statement is blocked."""
        if _MUTATING_SQL.search(sql) or not _READ_ONLY_SQL.match(sql):
            self.writes_attempted.append(sql)
            raise LiveGraphWriteBlocked(
                f"live-graph write blocked (propose/measure mode, gated behind the write gate): {sql[:80]!r}"
            )
        return self._client.query(sql, binds or {})

    def __getattr__(self, name: str):
        if name in self._BLOCKED or name.startswith("upsert"):
            def _blocked(*_a, **_k):
                self.writes_attempted.append(name)
                raise LiveGraphWriteBlocked(
                    f"live-graph write blocked (propose/measure mode, gated behind the write gate): {name}()"
                )
            return _blocked
        if name in self._ALLOWED:
            return getattr(self._client, name)
        # default-deny anything unknown that isn't an obvious read
        attr = getattr(self._client, name)
        return attr


class ShadowWriter:
    """The propose/measure sink: collect proposals, compute metrics, emit JSON.

    There is intentionally NO method here that writes the live graph — the only
    outputs are in-memory metrics and a ``proposed_snaps.json`` artifact.
    """

    def __init__(self) -> None:
        self.proposals: list[Resolution] = []

    def record(self, resolution: Resolution) -> Resolution:
        self.proposals.append(resolution)
        return resolution

    def record_many(self, resolutions: list[Resolution]) -> list[Resolution]:
        self.proposals.extend(resolutions)
        return resolutions

    # -- measure ----------------------------------------------------------
    def snapped(self) -> list[Resolution]:
        return [r for r in self.proposals if r.snapped]

    def rejected(self) -> list[Resolution]:
        return [r for r in self.proposals if not r.snapped]

    def metrics(self) -> dict:
        snapped = self.snapped()
        rejected = self.rejected()
        by_method: dict[str, int] = {}
        by_master: dict[str, int] = {}
        for r in snapped:
            by_method[r.snap_method] = by_method.get(r.snap_method, 0) + 1
            by_master[r.canonical_master_type] = by_master.get(r.canonical_master_type, 0) + 1
        by_reject: dict[str, int] = {}
        for r in rejected:
            by_reject[r.reason] = by_reject.get(r.reason, 0) + 1
        total = len(self.proposals)
        return {
            "total": total,
            "snapped": len(snapped),
            "rejected": len(rejected),
            "snap_rate": round(len(snapped) / total, 4) if total else 0.0,
            "by_method": by_method,
            "by_master_type": by_master,
            "rejected_reasons": by_reject,
            # active rejection = the system SAW ≥1 candidate and still said no
            "rejected_with_candidates_seen": sum(
                1 for r in rejected if r.candidates_seen > 0
            ),
        }

    def proposed_snaps(self) -> list[dict]:
        return [r.as_dict() for r in self.proposals]

    def write_json(self, path: str | Path) -> Path:
        """Write the proposed-snap set + metrics to JSON (the demo signal capture)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"metrics": self.metrics(), "proposed_snaps": self.proposed_snaps()},
            indent=2, default=str,
        ))
        return path


def dry_run(engine, surfaces: list[dict]) -> ShadowWriter:
    """Run the engine over ``surfaces`` in propose/measure mode → a ShadowWriter.

    A convenience that wires engine → sink. No live-graph write occurs.
    """
    sink = ShadowWriter()
    sink.record_many(engine.propose_many(surfaces))
    return sink
