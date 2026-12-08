"""Join-spec content-hash provenance.

A stitched world is only meaningful relative to the *lens* (join-spec) that
produced it. Comparing two stitched worlds — for drift, for caching, for
"did the answer change?" gating — is only valid when they were produced by the
**same** lens. This module stamps the join-spec's content hash into the
stitched-world provenance payload so that comparability can be gated on the
exact lens used.

The hash is computed over the **resolved AST /
canonicalized dict**, never the raw YAML bytes. Two specs that differ only in
whitespace or key order are the *same lens* and MUST hash identically — hashing
raw bytes would produce false-negative comparability gates. We therefore route
through :func:`kgspin_interface.hashing.sha256_hex`, which canonicalizes via
``model_dump(mode="json")`` → sorted-key, separator-compact JSON → SHA-256. The
schema version is folded into the canonical dict so a wire-shape bump is
correctly treated as a different lens.

This module imports the contract's hashing reference implementation rather than
re-implementing it, so loom, core and any caller using the contract all produce
the same fingerprint for the same lens (the shared canonical-hash contract).
"""

from __future__ import annotations

from typing import Any

from kgspin_interface.hashing import sha256_hex
from kgspin_interface.join_spec import JoinSpec

from kgspin_loom.relation_direction import DIRECTION_RULE_VERSION

JOIN_SPEC_HASH_ALGORITHM = "sha256"

__all__ = [
    "JOIN_SPEC_HASH_ALGORITHM",
    "are_comparable",
    "join_spec_canonical_dict",
    "join_spec_content_hash",
    "stitch_provenance",
]


def join_spec_canonical_dict(spec: JoinSpec) -> dict[str, Any]:
    """The canonical, hashable dict form of a join spec (resolved AST).

    ``model_dump(mode="json")`` produces the resolved AST as plain JSON-able
    values — enums as their string values, nested predicate/path models fully
    expanded. Key order and whitespace are irrelevant here; the downstream
    canonical-bytes step sorts keys and strips whitespace, so this dict is a
    stable fingerprint of the lens's *meaning*, not its source text.

    The edge-direction READ RULE is part of the lens's meaning —
    the same spec stitched under a different reading of ``direction`` (undirected
    edges joined from either endpoint, one edge per canonical pair) is a different
    lens. :data:`~kgspin_loom.relation_direction.DIRECTION_RULE_VERSION` is folded
    in under a reserved key, so a rule change changes every hash exactly once.
    """
    out = spec.model_dump(mode="json")
    out["direction_rule_version"] = DIRECTION_RULE_VERSION
    return out


def join_spec_content_hash(spec: JoinSpec) -> str:
    """SHA-256 hex of the join spec's canonical AST (not raw YAML).

    Whitespace- and key-order-invariant by construction (see module docstring).
    Two specs with identical meaning hash identically; any semantic difference
    (a changed predicate, hop, limit, the schema version, or the direction read
    rule version) changes the hash.
    """
    return sha256_hex(join_spec_canonical_dict(spec))


def stitch_provenance(
    spec: JoinSpec,
    *,
    backend: str | None = None,
    execution_mode: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the provenance payload to embed in a stitched world.

    Carries the lens fingerprint (``join_spec_hash`` + algorithm + schema
    version + name) plus optional execution context (which backend served it,
    in which mode). ``extra`` merges caller-supplied provenance (timestamps,
    code_sha, …) without it being able to clobber the reserved keys.
    """
    payload: dict[str, Any] = {
        "join_spec_hash": join_spec_content_hash(spec),
        "join_spec_hash_algorithm": JOIN_SPEC_HASH_ALGORITHM,
        "join_spec_version": spec.join_spec_version,
        "join_spec_name": spec.name,
        "direction_rule_version": DIRECTION_RULE_VERSION,
    }
    if backend is not None:
        payload["backend"] = backend
    if execution_mode is not None:
        payload["execution_mode"] = execution_mode
    if extra:
        # Reserved provenance keys win — extra cannot overwrite the fingerprint.
        for k, v in extra.items():
            payload.setdefault(k, v)
    return payload


def are_comparable(prov_a: dict[str, Any], prov_b: dict[str, Any]) -> bool:
    """Two stitched worlds are comparable iff produced by the same lens.

    The gate is a single equality on the canonical content hash. A missing hash
    on either side is fail-closed (not comparable) — an un-fingerprinted world
    cannot be asserted equivalent to anything.
    """
    a = prov_a.get("join_spec_hash")
    b = prov_b.get("join_spec_hash")
    if not a or not b:
        return False
    return a == b
