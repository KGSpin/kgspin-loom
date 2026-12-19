"""Known-bundle registry + provenance validation — the anti-spoof bar.

A ``corroboration_status`` may only advance to ``corroborated`` when accompanied
by a **validated** provenance triple — never a raw, caller-asserted string.
Validation:

  * the provenance ``bundle_version`` is checked against an AUTHORITATIVE
    known-bundle registry (a content-addressed allow-list), and
  * the claimed bundle content-hash must match the registry's recorded hash.

A synthesized / unknown / ``@unhashed`` bundle is rejected — **fail closed**
(:class:`ProvenanceValidationError`). The transition cannot proceed on
unverifiable provenance.

**Read-only:** the registry is accessed READ-ONLY. This class exposes no
mutation method at all — it loads the allow-list once at construction and answers
lookups from the in-memory copy (so a per-edge promotion loop does NOT re-read the
file: registry lookup is cached/batched, no N+1). The on-disk registry is
intended to be admin-owned and ``chmod 444`` (not app-user-writable), so additions happen only out of band. Cryptographic
signing of pipeline provenance is noted as future hardening (out of scope here).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from kgspin_loom.ingest.batch_runner import Provenance

# The sentinel a build emits when it has NOT been content-hashed — must never pass.
UNHASHED_SENTINEL = "@unhashed"

# Default on-disk registry location (env-overridable). Intended perms: 444, admin-owned.
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY_PATH = Path(
    os.environ.get("LOOM_BUNDLE_REGISTRY", str(_REPO_ROOT / "config" / "known_bundles.json"))
)


def bundle_content_hash(*parts: str) -> str:
    """Deterministic content hash for a bundle (sha256 hex of its descriptor parts).

    Stand-in for hashing the actual bundle artifact bytes; deterministic so the
    caller + registry agree. The point is content-addressing: a forged bundle name
    cannot fabricate a matching hash without the real content.
    """
    h = hashlib.sha256()
    for p in parts:
        h.update(b"\x00")
        h.update(str(p).encode("utf-8"))
    return h.hexdigest()


# ── classified failure (fail-closed) ──────────────────────────────────────────
class ProvenanceValidationError(Exception):
    """Provenance failed validation — the transition is refused (fail-closed).

    ``code`` is a stable machine label (``PROVENANCE_UNHASHED`` /
    ``PROVENANCE_NOT_FOUND`` / ``PROVENANCE_HASH_MISMATCH`` /
    ``PROVENANCE_INCOMPLETE``). The message references the bundle id / hashes only —
    never raw entity payload / PII.
    """

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class BundleRecord:
    """One authoritative registry entry: bundle id → expected content hash + owner."""

    bundle_version: str
    content_hash: str
    owner: str = "admin"
    note: str = ""


class BundleRegistry:
    """Read-only, in-memory allow-list of known bundles (loaded once; no N+1).

    There is intentionally NO ``add`` / ``write`` method — additions happen out of
    band by an admin editing the access-controlled file, never by application code.
    """

    def __init__(self, records: dict[str, BundleRecord]) -> None:
        self._records = dict(records)

    # -- construction (read-only loads) ------------------------------------
    @classmethod
    def from_file(cls, path: str | Path | None = None) -> "BundleRegistry":
        """Load the allow-list from the access-controlled JSON file (read-only)."""
        p = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
        data = json.loads(Path(p).read_text())
        records = {
            b["bundle_version"]: BundleRecord(
                bundle_version=b["bundle_version"],
                content_hash=b["content_hash"],
                owner=b.get("owner", "admin"),
                note=b.get("note", ""),
            )
            for b in data.get("bundles", [])
        }
        return cls(records)

    @classmethod
    def from_records(cls, records: list[BundleRecord]) -> "BundleRegistry":
        return cls({r.bundle_version: r for r in records})

    def get(self, bundle_version: str) -> BundleRecord | None:
        return self._records.get(bundle_version)

    def __contains__(self, bundle_version: str) -> bool:
        return bundle_version in self._records

    def __len__(self) -> int:
        return len(self._records)


def validate_provenance(
    provenance: Provenance,
    registry: BundleRegistry,
    *,
    claimed_content_hash: str | None = None,
) -> BundleRecord:
    """Validate a provenance triple against the registry — or raise (fail-closed).

    Rejects, in order: an incomplete triple (missing ``code_sha`` /
    ``pipeline_version`` — an unverifiable / synthesized triple), an ``@unhashed``
    or empty ``bundle_version``, a bundle not in the authoritative registry
    (``PROVENANCE_NOT_FOUND``), no claimed content-hash (``PROVENANCE_HASH_MISSING``:
    a bundle approved by name alone is not checked at all), and a claimed content-hash
    that does not match the registry's recorded hash (``PROVENANCE_HASH_MISMATCH``).
    Returns the matched :class:`BundleRecord` on success.
    """
    bundle = provenance.bundle_version
    # incomplete / unverifiable triple → reject (no spoofing a half-filled triple)
    if not provenance.code_sha or not provenance.pipeline_version:
        raise ProvenanceValidationError(
            "PROVENANCE_INCOMPLETE",
            f"triple missing code_sha/pipeline_version (bundle={bundle!r})",
        )
    if not bundle or bundle == UNHASHED_SENTINEL:
        raise ProvenanceValidationError(
            "PROVENANCE_UNHASHED",
            f"bundle_version is unhashed/empty ({bundle!r}) — not content-addressed",
        )
    record = registry.get(bundle)
    if record is None:
        raise ProvenanceValidationError(
            "PROVENANCE_NOT_FOUND",
            f"bundle {bundle!r} is not in the authoritative known-bundle registry",
        )
    if not claimed_content_hash:
        raise ProvenanceValidationError(
            "PROVENANCE_HASH_MISSING",
            f"bundle {bundle!r}: no content hash was claimed, so the bundle cannot be checked against the registry",
        )
    if claimed_content_hash != record.content_hash:
        raise ProvenanceValidationError(
            "PROVENANCE_HASH_MISMATCH",
            f"bundle {bundle!r} content-hash mismatch "
            f"(claimed {claimed_content_hash[:12]}…, expected {record.content_hash[:12]}…)",
        )
    return record
