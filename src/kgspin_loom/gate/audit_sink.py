"""Append-only forensic audit sink — the secure raw-detail trail.

The blast-radius report emitted to STDOUT / app logs is aggregate-only: counts per predicate/type, schema-validation results, no raw entity
payload. The RAW detail needed for audit — the full provenance triple, the
corroborating evidence, the per-edge before/after status — goes HERE instead: an
access-controlled, **append-only** sink the executor may write but never modify or
delete (an immutable forensic record of every gated promotion).

This class exposes ``append`` + read methods only — there is no update/delete API,
and the backing file is opened in append (``"a"``) mode, so a prior entry cannot be
rewritten through this object. Each record is one JSON line (JSONL), so the trail
is greppable and tamper-evident by line count.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class AppendOnlyAuditSink:
    """Append-only JSONL audit trail. Write-once per record; never mutate/delete."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> None:
        """Append one immutable audit record (open in 'a' — cannot overwrite prior)."""
        line = json.dumps(record, default=str, sort_keys=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def append_promotion(
        self,
        *,
        rel_id: str,
        from_status: str,
        to_status: str,
        provenance: dict,
        bundle_content_hash: str,
        evidence: list[str],
        run_id: str,
        timestamp: datetime,
        outcome: str = "applied",
    ) -> None:
        """Record a single gated promotion's FULL provenance (the secure-sink detail)."""
        self.append({
            "kind": "promotion",
            "run_id": run_id,
            "rel_id": rel_id,
            "from_status": from_status,
            "to_status": to_status,
            "provenance": provenance,
            "bundle_content_hash": bundle_content_hash,
            "evidence": list(evidence),
            "outcome": outcome,
            "timestamp": timestamp.isoformat(),
        })

    # -- read (forensic inspection; no mutate/delete API exists) ------------
    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def count(self) -> int:
        return len(self.read_all())
