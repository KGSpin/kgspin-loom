"""Index-backed dedupe-on-read.

The read path collapses every surface sharing a ``canonical_id`` into a SINGLE node,
non-destructively — the underlying per-assertion rows are never merged away, so the
collapse is a read-time view, not a lossy write (canonicalization is a
read-time GROUP BY, never a destructive write-time merge).

Two rules shape this:

  * **INDEX-BACKED, not a query-time scan.** The collapse
    resolves through a pre-built ``alias → canonical`` mapping
    (:class:`CanonicalIndex`, an O(1) in-memory dict built once from bulk reads),
    NOT a dynamic full ``GROUP BY`` over the table per request. The live single-
    canonical audit lookup (:meth:`CanonicalIndex.live_raw_members`) resolves through
    the ``entity_canonical_id_idx`` index (an O(log N) IndexScan), never a scan.

  * **An UNCOLLAPSED audit mode.** ``resolve_view`` collapses
    by default; :meth:`raw_members` (and ``bypass_dedupe=True``)
    return the exact uncollapsed surfaces that were grouped, so a source-text
    precision auditor can see what the merge folded together (Gold-Data-Sampling).

The canonical id a row buckets on is the master ``canonical_id`` when present, else
its own ``canonical_key`` (``TYPE|surface``) — the same ``bridge_key`` rule the GoG
assembly index uses, so storage-layer dedupe and assembly-layer dedupe agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgspin_loom.engine.assembly import bridge_key

# the bulk-read column list — the ONE read that builds the whole index (no
# per-canonical N+1 to assemble the collapsed view).
_VIEW_COLS = (
    "entity_id, source_id, domain, entity_type, canonical_surface, canonical_key, "
    "canonical_id, composite_key, master_type, corroboration_status, merge_lineage, "
    "merge_receipt"
)


def canonical_of(row: dict) -> str:
    """The canonical id a row collapses onto (master id, else its canonical_key)."""
    return bridge_key(row.get("canonical_id"), (row.get("canonical_key") or "").strip())


@dataclass
class CanonicalIndex:
    """Pre-indexed ``alias → canonical`` map for O(1) dedupe-on-read.

    Built ONCE from a bulk row read. ``alias_to_canonical`` maps each member's
    ``entity_id`` (and its ``canonical_key``) to the canonical id it folds onto;
    ``members`` is the reverse posting list (canonical id → member rows) the
    uncollapsed audit view reads. Both are plain dicts — every lookup is
    O(1)/O(members), never a table GROUP BY scan.
    """

    alias_to_canonical: dict[str, str] = field(default_factory=dict)
    members: dict[str, list[dict]] = field(default_factory=dict)

    # -- construction ------------------------------------------------------
    @classmethod
    def from_rows(cls, rows: list[dict]) -> "CanonicalIndex":
        idx = cls()
        for r in rows:
            cid = canonical_of(r)
            if not cid:
                continue
            eid = (r.get("entity_id") or "").strip()
            ckey = (r.get("canonical_key") or "").strip()
            if eid:
                idx.alias_to_canonical[eid] = cid
            if ckey:
                idx.alias_to_canonical[ckey] = cid
            idx.members.setdefault(cid, []).append(r)
        return idx

    @classmethod
    def from_client(cls, client) -> "CanonicalIndex":
        """Build the index from a live lake in ONE bulk read (no per-row N+1)."""
        rows = client.query(f"SELECT {_VIEW_COLS} FROM entity;")
        return cls.from_rows(rows)

    # -- the alias→canonical primitive (O(1)) -------------------------------
    def canonical_for(self, alias: str) -> str | None:
        """Resolve a surface alias (entity_id or canonical_key) to its canonical id."""
        return self.alias_to_canonical.get((alias or "").strip())

    # -- collapsed view (default) ------------------------------------------
    def resolve_view(
        self, *, bypass_dedupe: bool = False, source_graph_ids: list[str] | None = None
    ) -> dict:
        """The dedupe-on-read view. Collapsed by default; uncollapsed when bypassed.

        Collapsed (the single read path a client consumes): one node per
        ``canonical_id``, carrying the folded member surfaces, the referencing
        ``source_graph_ids``, and a representative label that prefers a master surface
        over an absorbed one. ``bypass_dedupe=True`` returns the uncollapsed
        per-assertion rows instead, for source-text precision audits.

        ``source_graph_ids`` optionally restricts the view to members from those
        source graphs (the manifest's composition) — omitted means the whole lake.
        """
        sel = set(source_graph_ids) if source_graph_ids is not None else None

        def _in_scope(r: dict) -> bool:
            return sel is None or (r.get("source_id") or "").strip() in sel

        if bypass_dedupe:
            return self._uncollapsed_view(_in_scope)

        nodes = []
        collapsed = 0
        for cid in sorted(self.members):
            rows = [r for r in self.members[cid] if _in_scope(r)]
            if not rows:
                continue
            node = self._collapse(cid, rows)
            if node["member_count"] >= 2:
                collapsed += 1
            nodes.append(node)
        return {
            "mode": "collapsed",
            "nodes": nodes,
            "stats": {
                "node_count": len(nodes),
                # canonical nodes that folded ≥2 surfaces (the dedupe signal)
                "collapsed_count": collapsed,
            },
        }

    def _uncollapsed_view(self, in_scope) -> dict:
        """The audit (uncollapsed) view: every grouped surface, by canonical."""
        groups = []
        for cid in sorted(self.members):
            rows = [r for r in self.members[cid] if in_scope(r)]
            if not rows:
                continue
            groups.append({
                "canonical_id": cid,
                "members": [self._member(r) for r in rows],
                "member_count": len(rows),
            })
        return {
            "mode": "uncollapsed",
            "groups": groups,
            "stats": {"group_count": len(groups)},
        }

    @staticmethod
    def _member(r: dict) -> dict:
        """The audit view of one folded surface (what was grouped)."""
        return {
            "entity_id": r.get("entity_id", ""),
            "surface": r.get("canonical_surface", ""),
            "entity_type": r.get("entity_type", ""),
            "canonical_key": r.get("canonical_key", ""),
            "source_id": r.get("source_id", ""),
            "corroboration_status": r.get("corroboration_status"),
            "merge_receipt": r.get("merge_receipt"),
        }

    @staticmethod
    def _collapse(cid: str, rows: list[dict]) -> dict:
        """Collapse the member rows of one canonical id into a single render node.

        The representative label/type prefers a NON-folded (master) surface — a row
        with an empty ``merge_lineage`` is a master/original surface, so a merged
        node renders the master's surface, not an absorbed alias (mirrors the GoG
        assembly's representative-surface rule).
        """
        # representative preference (best → worst): a NON-folded row carrying the
        # master canonical_id (the true master surface), then any non-folded row,
        # then any row carrying the master id, then anything.
        def _rank(r: dict) -> int:
            folded = bool(r.get("merge_lineage"))
            carries_master = (r.get("canonical_id") or "").strip() == cid
            if carries_master and not folded:
                return 0
            if not folded:
                return 1
            if carries_master:
                return 2
            return 3

        rep = min(rows, key=_rank)
        surfaces = sorted({(r.get("canonical_surface") or "").strip() for r in rows if r.get("canonical_surface")})
        sgids = sorted({(r.get("source_id") or "").strip() for r in rows if r.get("source_id")})
        receipt = next((r.get("merge_receipt") for r in rows if r.get("merge_receipt")), None)
        return {
            "canonical_id": cid,
            "label": rep.get("canonical_surface", cid),
            "node_type": rep.get("entity_type", ""),
            "master_type": rep.get("master_type"),
            "surfaces": surfaces,
            "member_count": len(rows),
            "source_graph_ids": sgids,
            "merge_receipt": receipt,  # the why-merged panel source
        }

    # -- live single-canonical audit (index-backed, no scan) ---------------
    @staticmethod
    def live_raw_members(client, canonical_id: str) -> list[dict]:
        """Uncollapsed members of ONE canonical id, read live via the INDEX.

        Resolves through ``entity_canonical_id_idx`` — an O(log N) IndexScan on
        ``canonical_id`` — so the auditor's per-canonical drill-down never triggers a
        table scan. The ``canonical_key`` fallback covers a canonical id that is
        itself an unresolved key (no master row carries it as ``canonical_id``).
        """
        rows = client.query(
            f"SELECT {_VIEW_COLS} FROM entity WHERE canonical_id = $cid;",
            {"cid": canonical_id},
        )
        if not rows:
            rows = client.query(
                f"SELECT {_VIEW_COLS} FROM entity "
                f"WHERE canonical_key = $cid AND (canonical_id IS NONE OR canonical_id = '');",
                {"cid": canonical_id},
            )
        return rows

    def raw_members(self, canonical_id: str) -> list[dict]:
        """Uncollapsed members of one canonical id from the in-memory index."""
        return list(self.members.get(canonical_id, []))
