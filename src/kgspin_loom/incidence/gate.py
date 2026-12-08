"""The resolution gate — resolution, not confidence.

Consume core's **unresolved** ``unattached_mentions`` (the extraction-pure,
fingerprint-stable cache §2a) and resolve each surface against the
**caller-injected** resolution universe (masters / offering-aliases) by the exact
alias-within-type law. A surface that resolves to a canonical identity survives as
an incidence; one that does not is dropped exactly as zero-orphan drops it today.
"Intel" resolves and survives; "The Board" does not and dies.

The gate defines the resolution **interface**; the universes are injected by the
caller (the ``snapper`` the caller constructs over its own master data / alias
map). Loom is domain-agnostic: nothing here names a domain, a master table, or a
company — the whole universe arrives as data (the ``type_compatibility.yaml`` leak
class stays out of loom by construction).

**Grain — the key is ``(doc_id, canonical_id)``, never the span** (§2 / §4
handler 3): a document mentioning "Intel" forty times is ONE incidence with forty
occurrences, not forty incidences. The occurrence spans are carried **by
pass-through** from core — this gate performs zero coordinate interpretation (no
source-text slicing, no offset arithmetic), so it is span-independent and its
output is unaffected by how core numbers offsets (canonical vs
document-absolute); the span *values* follow core's numbering on
re-incorporation (delete-and-rewrite).
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Any, Mapping, Protocol, Sequence

from kgspin_interface.graph_store import (
    MentionIncidence,
    MentionOccurrence,
    MentionVoteProvenance,
    SourceSpan,
)

# The gate admits ONLY exact snaps (``snap_method`` is ``exact:<key_type>`` for an
# exact resolution — :func:`SnapConfig.snap_method_for_key_type`). This enforces
# the exact-first-**never-fuzzy** identity law at the gate itself, independent of
# whatever ``SnapConfig.enable_fuzzy`` the caller's snapper was built with: a fuzzy
# resolution never becomes an incidence.
_EXACT_METHOD_PREFIX = "exact:"


class _Resolver(Protocol):
    """The one method the gate needs — the ``ReadTimeSnapper`` propose surface.

    Any object exposing this call resolves the gate (the caller injects the
    universe by constructing it). ``propose`` returns a ``Resolution``-like with
    ``.canonical_id`` (None ⇒ no-snap) and ``.snap_method``.
    """

    def propose(
        self,
        surface: str,
        *,
        surface_type: str = ...,
        corroboration_status: str = ...,
    ) -> Any: ...


def fingerprint_universe(*parts: Any) -> str:
    """A deterministic, **domain-agnostic** universe-version stamp (§6 clause 2).

    The resolution-universe fingerprint pins the FULL universe (masters + offering
    aliases) an incidence was resolved under — resolution is universe-relative, so
    an incidence is only meaningful paired with the fingerprint it was resolved
    against (a consumer/measurement gates on it; any universe delta invalidates a
    run). This helper hashes whatever universe content the caller hands it, in a
    content-canonical (sort-keyed) form, so the same universe always yields the
    same stamp regardless of dict/set iteration order. It interprets **no** domain
    structure — it hashes bytes — so it carries no domain content into loom.

    The caller owns the stamp (§6 clause 2 stamps it on the registration); this is
    the mechanical default when the caller wants loom to derive it from the
    injected universe rather than pin its own.
    """
    blob = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _vote_provenance(raw: Any) -> MentionVoteProvenance | None:
    """Map core's per-mention provenance → the optional ``MentionVoteProvenance``.

    The **None ≠ empty** discipline is load-bearing (§2a / §6 clause 7:
    ``typing_sources`` is the sole difference between the two measurement arms).
    Core omits the ``provenance`` key entirely on the baseline arm ⇒ ``None`` here
    (no vote at all). A present, non-empty provenance list ⇒ a treatment-arm
    ``MentionVoteProvenance`` carrying the affirming typing-source component refs,
    reconstructed as VALUES (the contract carries the attribution; it does not
    re-validate the component-ref grammar).
    """
    if not raw:
        # None or empty ⇒ absent (baseline arm). Core only emits the key when the
        # list is non-empty, so "present-and-empty" does not occur; treating it as
        # absent here preserves the None ≠ empty sense at the port.
        return None
    sources: list[str] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            sources.append(str(entry))
            continue
        kind = str(entry.get("kind", "typing_source"))
        mode = str(entry.get("mode", ""))
        etype = str(entry.get("type", ""))
        ref = f"{kind}:{mode}:{etype}"
        score = entry.get("score")
        if score is not None:
            ref = f"{ref}@{score}"
        sources.append(ref)
    return MentionVoteProvenance(typing_sources=tuple(sources))


def _occurrences_for_mention(mention: Mapping[str, Any]) -> list[MentionOccurrence]:
    """Expand one core unattached-mention into its ``(surface, span, type)`` payload.

    One :class:`MentionOccurrence` per span. **Span pass-through** — the core span
    ints are carried verbatim into ``SourceSpan``; the gate never interprets the
    coordinate space. A mention with no spans yields no occurrence
    (an incidence requires ≥1 occurrence; a surface with zero span evidence cannot
    be represented and is skipped at the grain).
    """
    surface = str(mention.get("surface", ""))
    entity_type = str(mention.get("type", "") or "")
    vote = _vote_provenance(mention.get("provenance"))
    occurrences: list[MentionOccurrence] = []
    for span in mention.get("spans", ()) or ():
        # Defensive: a well-formed span is a 2-int [start, end]. Skip malformed.
        if not isinstance(span, Sequence) or len(span) != 2:
            continue
        occurrences.append(
            MentionOccurrence(
                surface=surface,
                span=SourceSpan(char_start=int(span[0]), char_end=int(span[1])),
                entity_type=entity_type,
                vote_provenance=vote,
            )
        )
    return occurrences


def resolve_incidences(
    doc_id: str,
    unattached_mentions: Sequence[Mapping[str, Any]] | None,
    snapper: _Resolver,
    *,
    resolution_universe_fingerprint: str,
    corroboration_status: str = "uncorroborated",
) -> tuple[MentionIncidence, ...]:
    """Resolve one document's ``unattached_mentions`` into its incidences (§1/§2).

    For each emitted (unresolved, extraction-pure) mention, propose a snap against
    the injected universe. **Admit only exact snaps** (exact-first, never fuzzy);
    a resolved surface contributes its occurrences to the ``(doc_id,
    canonical_id)`` incidence, an unresolved one is **dropped**. Occurrences that
    resolve to the same ``canonical_id`` within the document coalesce into ONE
    incidence (the grain: density counts distinct pairs, never spans).

    :param doc_id: the source document being incorporated — the incidence write
        scope (``MentionIncidence.doc_id`` for every returned incidence equals it).
    :param unattached_mentions: core's ``ExtractionResult.unattached_mentions``
        (each a mapping with ``surface``, ``type``, ``spans``, optional
        ``provenance``); ``None``/empty ⇒ no incidences.
    :param snapper: the caller-built resolver (the injected universe). Exposes
        ``propose(surface, *, surface_type, corroboration_status)``.
    :param resolution_universe_fingerprint: the universe-version stamp (§6 clause
        2), non-empty — an incidence resolved under NO universe is a contradiction.
    :returns: the document's incidences, ordered by ``canonical_id`` (deterministic;
        storage is keyed, so order is presentational only).
    """
    if not resolution_universe_fingerprint:
        raise ValueError(
            "resolution_universe_fingerprint must be non-empty: resolution is "
            "universe-relative and an incidence resolved under NO universe is a "
            "contradiction."
        )

    # First-seen order preserved per canonical_id; occurrences accrue in mention
    # order. Deterministic given the input order — no hash/iteration-order input.
    by_canonical: OrderedDict[str, list[MentionOccurrence]] = OrderedDict()
    for mention in unattached_mentions or ():
        surface = str(mention.get("surface", "") or "").strip()
        if not surface:
            continue
        surface_type = str(mention.get("type", "") or "")
        resolution = snapper.propose(
            surface,
            surface_type=surface_type,
            corroboration_status=corroboration_status,
        )
        canonical_id = getattr(resolution, "canonical_id", None)
        if not canonical_id:
            continue  # no-snap ⇒ dropped ("The Board" dies)
        snap_method = str(getattr(resolution, "snap_method", "") or "")
        if not snap_method.startswith(_EXACT_METHOD_PREFIX):
            continue  # never fuzzy: only an exact resolution is an admission event
        occurrences = _occurrences_for_mention(mention)
        if not occurrences:
            continue
        by_canonical.setdefault(canonical_id, []).extend(occurrences)

    return tuple(
        MentionIncidence(
            doc_id=doc_id,
            canonical_id=canonical_id,
            occurrences=tuple(occurrences),
            resolution_universe_fingerprint=resolution_universe_fingerprint,
        )
        for canonical_id, occurrences in sorted(by_canonical.items())
    )
