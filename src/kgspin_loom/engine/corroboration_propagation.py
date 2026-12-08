"""Multi-signal corroboration propagation.

The gap: on a built world-graph only the focus master was corroborated; entities
without master data never reached ``CORROBORATED``. This module makes **master-snap the STRONGEST signal where master data
exists, but not the only one** — a master-less dimension can still be corroborated
by structural agreement signals. This module is the single home for that promotion,
and — critically — for the **over-trust guard**: the promotion path can NEVER reach
``AUTHORITATIVE`` (the over-trust guard; that tier is born-from-authoritative-source only).

The SPECIFIED signal set (implemented EXACTLY):

  * **master-snap** — the surface snaps to a canonical master. The
    strongest signal where master data exists. Computed by the snapper and passed in
    as ``master_snapped``.
  * **RIS (Repeated-Independent-Source)** — the SAME ``canonical_id`` (post-
    resolution, the bridge key — NOT a surface string) is asserted by **≥3
    independent source documents**: distinct ``source_doc_id`` AND distinct
    publisher/domain. Syndication is de-duped (the same wire story across N outlets
    counts ONCE); the same corpus-id family counts once; N mentions inside one
    document count once (one ``source_doc_id`` → one source). N = 3.
  * **CCA (Cross-Corpus Agreement)** — the same ``canonical_id`` appears in **≥2
    distinct corpora** (financial + clinical/arxiv/news). Identity-agreement only:
    it corroborates that the entity EXISTS, never any claim/edge. Rides the
    cross-corpus stitch.

An entity corroborated by ≥1 signal → ``CORROBORATED``. The MUST-NOT cases
(written as tests): a single-source LLM assertion (1 doc → stays
``UNCORROBORATED``); co-occurrence of two entities in one doc/sentence (≠ agreement,
each still has 1 source); mention-frequency within one source; a ``canonical_id``
reached ONLY via an aggressive alias-merge (recomputing after an unmerge demotes,
since corroboration is a pure deterministic function of the current graph state).

The promotion CHOKEPOINT is :func:`promote_corroboration` — the single ``==`` test
point for the never-AUTHORITATIVE invariant: a maximally
corroborated extracted entity (master-snapped AND RIS AND CCA) asserts
``CORROBORATED``, never ``AUTHORITATIVE``. ``AUTHORITATIVE`` is reachable ONLY by a
born-from-authoritative-source ingest stamp (EDGAR / CT.gov verified backbone,
stamped at source-ingest by
:func:`kgspin_loom.build.world_graph.corroboration_status_for_class`) — never here,
on the snap/corroboration promotion path.

DB-agnostic: pure functions over the assembled index's in-memory state (the postings
per bridge key + the born tiers in ``key_meta``). No store call, no SurQL.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgspin_interface.graph_store import CorroborationStatus

from kgspin_loom.corroboration import coerce_corroboration_status

# The SPECIFIED thresholds — N=3 (not 2) independent sources for
# RIS; ≥2 distinct corpora for CCA. Named constants so the gate is one auditable edit.
RIS_MIN_INDEPENDENT_SOURCES = 3
CCA_MIN_CORPORA = 2

# Signal labels (stable wire strings carried on the node so a consumer sees WHY a
# node is corroborated — master-snap vs structural agreement).
SIGNAL_MASTER_SNAP = "master_snap"
SIGNAL_RIS = "RIS"
SIGNAL_CCA = "CCA"


def corpus_of(source_graph_id: str, source_meta: dict | None = None) -> str:
    """The corpus a source document belongs to (the CCA partition).

    Convention: a ``source_doc_id`` is ``corpus[:rest]`` (``edgar:NVDA``,
    ``arxiv:2401``, ``ctgov:NCT…``, ``news:reuters:…``) — the corpus is the segment
    before the first ``:``. An explicit ``source_meta[sgid]["corpus"]`` override wins
    (a caller may pass richer provenance). Lower-cased so corpus identity is
    case-stable.
    """
    if source_meta and source_graph_id in source_meta:
        c = (source_meta[source_graph_id] or {}).get("corpus")
        if c:
            return str(c).strip().lower()
    sgid = (source_graph_id or "").strip()
    head = sgid.split(":", 1)[0] if ":" in sgid else sgid
    return head.strip().lower()


def independent_source_of(source_graph_id: str, source_meta: dict | None = None) -> str:
    """The RIS *independent-source* key of a source document (syndication-de-duped).

    Two documents are the same independent source (and count ONCE) when they share
    this key. The default key is ``corpus:publisher`` — the first two ``:``-segments
    — so the same filer/outlet collapses (the same corpus-id family = 1; N mentions
    in one 10-K = 1, since one ``source_doc_id`` already collapses) while distinct
    publishers count separately. Syndication ACROSS publishers (one wire story in N
    outlets) is de-duped by an explicit ``source_meta[sgid]["independent_key"]`` (or
    ``["wire_id"]``) override — the N copies share one key, so they count once.
    """
    if source_meta and source_graph_id in source_meta:
        meta = source_meta[source_graph_id] or {}
        key = meta.get("independent_key") or meta.get("wire_id")
        if key:
            return str(key).strip().lower()
    sgid = (source_graph_id or "").strip()
    parts = [p for p in sgid.split(":") if p != ""]
    if len(parts) >= 2:
        return f"{parts[0].strip().lower()}:{parts[1].strip().lower()}"
    return sgid.strip().lower()


@dataclass(frozen=True)
class NodeCorroboration:
    """The corroboration verdict for ONE resolved node (one bridge key).

    ``status`` is the NEW ladder wire value emitted on the resolve_view node. ``signals``
    lists which signals fired (order: master_snap, RIS, CCA) — empty ⇒ no promotion.
    The structural counts are carried so the contract is auditable / honest
    (``Sources>0`` / cross-corpus shown by real numbers, not a boolean).
    """

    bridge_key: str
    status: str
    signals: list[str] = field(default_factory=list)
    independent_sources: int = 0
    corpora: list[str] = field(default_factory=list)
    master_snapped: bool = False
    born_status: str | None = None

    @property
    def corroborated(self) -> bool:
        cs = coerce_corroboration_status(self.status)
        return cs is not None and cs.rank >= CorroborationStatus.CORROBORATED.rank

    def to_dict(self) -> dict:
        return {
            "corroboration_status": self.status,
            "corroboration_signals": list(self.signals),
            "independent_sources": self.independent_sources,
            "corpora": list(self.corpora),
            "master_snapped": self.master_snapped,
        }


def promote_corroboration(
    born_status: object | None, signal_fired: bool
) -> CorroborationStatus:
    """The PROMOTION CHOKEPOINT — the single ``==`` test point.

    The over-trust guard lives here and ONLY here:

      * ``AUTHORITATIVE`` is returned IFF the node is *born* ``AUTHORITATIVE`` (the
        ingest stamp from the verified backbone / EDGAR / CT.gov). No volume of
        snap/RIS/CCA signal can reach it — a maximally-corroborated EXTRACTED entity
        tops out at ``CORROBORATED``.
      * otherwise a fired signal promotes to ``CORROBORATED``;
      * otherwise the born tier is preserved (``None`` ≡ ``UNCORROBORATED``,
        fail-safe — never silently authoritative).
    """
    born = coerce_corroboration_status(born_status)
    if born == CorroborationStatus.AUTHORITATIVE:
        return CorroborationStatus.AUTHORITATIVE
    if signal_fired:
        return CorroborationStatus.CORROBORATED
    return born if born is not None else CorroborationStatus.UNCORROBORATED


def corroborate_node(
    bridge_key: str,
    source_graph_ids,
    *,
    born_status: object | None = None,
    master_snapped: bool = False,
    source_meta: dict | None = None,
) -> NodeCorroboration:
    """Compute a node's corroboration from its asserting source documents.

    ``source_graph_ids`` are the documents that assert this ``bridge_key`` (the
    node's ``source_graph_ids`` in the resolved view — the post-resolution postings,
    NOT surface strings). RIS counts distinct :func:`independent_source_of` keys; CCA
    counts distinct :func:`corpus_of` corpora. A fired signal promotes through the
    :func:`promote_corroboration` chokepoint.
    """
    sgids = list(source_graph_ids)
    independent = {independent_source_of(s, source_meta) for s in sgids}
    corpora = sorted({corpus_of(s, source_meta) for s in sgids})
    ris = len(independent) >= RIS_MIN_INDEPENDENT_SOURCES
    cca = len(corpora) >= CCA_MIN_CORPORA
    signals: list[str] = []
    if master_snapped:
        signals.append(SIGNAL_MASTER_SNAP)
    if ris:
        signals.append(SIGNAL_RIS)
    if cca:
        signals.append(SIGNAL_CCA)
    status = promote_corroboration(born_status, bool(signals))
    return NodeCorroboration(
        bridge_key=bridge_key,
        status=str(status),
        signals=signals,
        independent_sources=len(independent),
        corpora=corpora,
        master_snapped=master_snapped,
        born_status=(str(coerce_corroboration_status(born_status))
                     if born_status is not None else None),
    )
