"""``ReadOnlyGraphClient`` — the PRIMARY structural defense for shadow mode.

A runtime guard alone is not enough — make a live write
*physically impossible*, not merely intercepted. The shadow-mode runner reads the
master store and the extraction graph through this facade.

**Default-DENY / allowlist.** A denylist-with-default-ALLOW design would be
unsafe: any client method NOT explicitly named (e.g.
``upsert_anti_alias``) and the raw ``.db`` connection property fell through to the
wrapped client and could mutate the live graph, bypassing both the facade and the
write guard. This facade now forwards ONLY an explicit allowlist of READ methods;
**every other attribute access — including the ``db`` property, any un-enumerated
mutator, and anything unknown — is denied at access time**, routed through
:func:`kgspin_loom.core.write_guard.guard_live_write` (structured CRITICAL near-miss
log + fatal crash in shadow mode) before refusing. There is no attribute on this
object through which a live write can be issued.

It subclasses the snapping tier's :class:`ReadOnlyGuardClient` only to reuse its
``__init__`` (the ``object.__setattr__`` of ``_client`` / ``writes_attempted``) and
the read-only-SQL regexes — the permissive ``__getattr__`` is fully overridden here.
"""

from __future__ import annotations

from kgspin_loom.core.write_guard import LiveWriteBlocked, guard_live_write
from kgspin_loom.snapping.io.shadow_writer import (
    LiveGraphWriteBlocked,
    ReadOnlyGuardClient,
    _MUTATING_SQL,
    _READ_ONLY_SQL,
)


class ReadOnlyGraphClient(ReadOnlyGuardClient):
    """An allowlist read-only facade over a ``LoomClient`` for shadow mode.

    Only the read methods in :attr:`_READ_FORWARD` (plus the SQL-checked
    :meth:`query`) are reachable. Every other attribute access is DENIED — there is
    no ``upsert*`` / ``persist`` / ``apply_schema`` / ``wipe`` method and no ``db``
    connection property to reach, so a live mutation is uncallable, not intercepted.
    """

    # the EXPLICIT allowlist of read-only methods/attrs forwarded to the client.
    # Everything not here is denied (default-deny). ``db`` is deliberately ABSENT —
    # exposing the raw connection would bypass the whole facade.
    _READ_FORWARD = frozenset({
        "query",          # method-overridden below (read-only SQL only)
        "count", "get", "match_any", "match_master", "fetch_all", "scan",
        "get_many", "checkpoint_get", "close", "connect", "config",
    })

    def _trip(self, operation: str, sql: str | None = None):
        """Record + loudly refuse a denied access/write; never mutate the graph."""
        self.writes_attempted.append(operation if sql is None else sql)
        # In shadow mode this is a near-miss for data corruption → structured
        # CRITICAL log + fatal LiveWriteBlocked. guard_live_write is a no-op (returns)
        # when shadow mode is NOT armed, so we still fall through to the structural
        # block below — the facade is read-only regardless of mode.
        guard_live_write(
            operation,
            client="ReadOnlyGraphClient",
            sql=(sql[:120] if sql else None),
        )
        raise LiveGraphWriteBlocked(
            f"live-graph access blocked (shadow read-only client, default-deny): "
            f"{operation if sql is None else sql[:80]!r}"
        )

    def query(self, sql: str, binds: dict | None = None):
        """Forward only read-only SQL; any mutating statement trips the guard."""
        if _MUTATING_SQL.search(sql) or not _READ_ONLY_SQL.match(sql):
            self._trip("query", sql)
        return self._client.query(sql, binds or {})

    def __getattr__(self, name: str):
        # Python protocol / introspection dunders must behave normally (raise
        # AttributeError when absent) so copy/pickle/hasattr don't misfire.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        # allowlisted reads are forwarded verbatim...
        if name in self._READ_FORWARD:
            return getattr(self._client, name)
        # ...EVERYTHING else (db, upsert_anti_alias, apply_schema, unknown) is denied
        # at ACCESS time — tripping the guard before the attribute can be used.
        self._trip(name)


__all__ = ["ReadOnlyGraphClient", "LiveGraphWriteBlocked", "LiveWriteBlocked"]
