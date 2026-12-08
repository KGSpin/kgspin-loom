"""DB-agnostic data-model contracts (relocated from the deleted ``db/schema.py``).

loom has no SurrealDB layer — the SurrealQL DDL,
``SCHEMA_STATEMENTS``, and the ``LoomClient`` connection belong to a graph store
implementing the interface. The pure-data constants and the value-flattening
contract that used to live alongside that DDL are NOT database-specific: they are
loom's own retrieval dimensions, its SIC filter vocabulary, and the
``search_terms`` flatten rule. They belong with loom's other dependency-free
schemas (this :mod:`kgspin_loom.schemas` package), so the join/stitch/serialize
code that depends on them keeps working with zero ``surrealdb`` import.

  * **retrieval constants** — ``EMBED_MODEL_NAME`` / ``EMBED_DIM`` / ``RRF_K``
    (mirror spanlake; the embedding dimensionality + reciprocal-rank-fusion damping).
  * **the flatten contract** — :func:`flatten_search_terms` builds the indexed
    ``search_terms`` array so "exact-match any value against any metadata field"
    is the O(1) ``search_terms CONTAINS $v`` lookup wherever a store materializes
    it. The function is a pure transform over a metadata dict — it neither reads
    nor writes a database.
"""

from __future__ import annotations

# ── retrieval constants (mirror spanlake) ────────────────────────────────────
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
RRF_K = 60  # reciprocal-rank-fusion damping (standard)

# NOTE: the class-code range table (``class -> (lo, hi)``) used to live here as a
# hard-coded constant naming one industry classification scheme's families. It
# was domain data and is REMOVED — loom ships no classification
# table. The ranges now travel as data on the world definition
# (``membership.code_ranges``), injected into the membership gate.


# ── the flatten contract ───────────────────────────────────
def _stringify(value: object) -> list[str]:
    """Flatten one VARIANT value into its searchable string atoms.

    Scalars become one term; lists/dicts recurse into their VALUES (keys are
    structure, not searchable payload — the contract is "match a value against
    ANY field", so we index values, not field names). Empty/None drop out.
    """
    out: list[str] = []
    if value is None:
        return out
    if isinstance(value, bool):
        out.append("true" if value else "false")
    elif isinstance(value, (str, int, float)):
        s = str(value).strip()
        if s:
            out.append(s)
    elif isinstance(value, dict):
        for v in value.values():
            out.extend(_stringify(v))
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            out.extend(_stringify(v))
    return out


def flatten_search_terms(
    metadata: dict | None,
    *,
    extra: object = (),
) -> list[str]:
    """Build the indexed ``search_terms`` array for a row.

    Flattens every VALUE in the ``metadata`` VARIANT bag plus any ``extra``
    high-value atoms (canonical surface, ticker, sic, cik, nct_id, …) into a
    deduplicated, sorted list of strings. A store stamps this on write so
    "exact-match any value against any metadata field" is the O(1) indexed
    lookup ``WHERE search_terms CONTAINS $value`` — never an O(N) VARIANT scan.

    Sorted output keeps writes deterministic (idempotent re-loads produce the
    identical array, so the round-trip is stable).
    """
    terms: list[str] = []
    terms.extend(_stringify(metadata or {}))
    terms.extend(_stringify(extra))
    # dedupe (case-preserving) but keep deterministic order
    seen: set[str] = set()
    uniq: list[str] = []
    for t in terms:
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)
    return sorted(uniq)


__all__ = [
    "EMBED_MODEL_NAME",
    "EMBED_DIM",
    "RRF_K",
    "flatten_search_terms",
]
