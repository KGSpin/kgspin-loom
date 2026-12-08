"""The resolution gate.

Resolved ⇒ incidence, unresolved ⇒ dropped; exact-first-never-fuzzy; the
``(doc_id, canonical_id)`` grain; span pass-through (independent of span handling); the
None ≠ empty vote-provenance discipline; universe-fingerprint stamping. The live
Intel-survives / "The Board"-dies demo runs through the REAL exact matcher over a
caller-injected synthetic universe.
"""

from __future__ import annotations

import pytest

from kgspin_loom.incidence import fingerprint_universe, resolve_incidences
from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.engine import SnappingEngine
from kgspin_loom.snapping.candidates import InMemoryCandidateProvider
from kgspin_loom.snapping.models.resolution import MasterCandidate, Resolution, no_snap

FP = "sha256:test-universe"


# --------------------------------------------------------------------------- #
# A deterministic stub resolver for the pure-logic unit tests.                 #
# --------------------------------------------------------------------------- #
class _StubSnapper:
    """Resolves surfaces via an injected ``{surface: canonical_id}`` map.

    ``method`` picks the snap_method label so the never-fuzzy guard is testable.
    """

    def __init__(self, table: dict[str, str], *, method: str = "exact:name") -> None:
        self.table = table
        self.method = method

    def propose(self, surface, *, surface_type="", corroboration_status="uncorroborated"):
        cid = self.table.get(surface)
        if cid is None:
            return no_snap(surface, surface_type, corroboration_status,
                           reason="no_candidates")
        return Resolution(
            surface=surface,
            surface_type=surface_type,
            original_corroboration_status=corroboration_status,
            canonical_id=cid,
            snap_method=self.method,
            snap_confidence=1.0,
        )


def _mention(surface, spans, *, mtype="ORG", provenance=None):
    m = {"surface": surface, "type": mtype, "spans": spans}
    if provenance is not None:
        m["provenance"] = provenance
    return m


# --------------------------------------------------------------------------- #
# resolved ⇒ incidence, unresolved ⇒ dropped                                   #
# --------------------------------------------------------------------------- #
def test_resolved_survives_unresolved_dropped():
    snapper = _StubSnapper({"Intel": "intel"})
    mentions = [
        _mention("Intel", [[10, 15]]),
        _mention("The Board", [[40, 49]]),  # resolves to nothing
    ]
    incs = resolve_incidences("doc-1", mentions, snapper,
                              resolution_universe_fingerprint=FP)
    assert [i.canonical_id for i in incs] == ["intel"]
    assert incs[0].doc_id == "doc-1"
    assert incs[0].resolution_universe_fingerprint == FP


def test_empty_and_none_mentions_yield_no_incidences():
    snapper = _StubSnapper({"Intel": "intel"})
    assert resolve_incidences("d", [], snapper, resolution_universe_fingerprint=FP) == ()
    assert resolve_incidences("d", None, snapper, resolution_universe_fingerprint=FP) == ()


# --------------------------------------------------------------------------- #
# the grain: (doc_id, canonical_id), never the span                           #
# --------------------------------------------------------------------------- #
def test_many_spans_of_one_surface_is_one_incidence_many_occurrences():
    snapper = _StubSnapper({"Intel": "intel"})
    # "Intel" mentioned three times in one doc ⇒ ONE incidence, three occurrences.
    mentions = [_mention("Intel", [[10, 15], [80, 85], [120, 125]])]
    incs = resolve_incidences("doc-1", mentions, snapper,
                              resolution_universe_fingerprint=FP)
    assert len(incs) == 1
    assert len(incs[0].occurrences) == 3


def test_distinct_surfaces_same_canonical_coalesce_to_one_incidence():
    # Two surfaces ("Intel", "Intel Corp") resolving to the same master ⇒ ONE
    # incidence with the occurrences of both.
    snapper = _StubSnapper({"Intel": "intel", "Intel Corp": "intel"})
    mentions = [_mention("Intel", [[1, 6]]), _mention("Intel Corp", [[20, 30]])]
    incs = resolve_incidences("doc-1", mentions, snapper,
                              resolution_universe_fingerprint=FP)
    assert len(incs) == 1
    assert incs[0].canonical_id == "intel"
    assert {o.surface for o in incs[0].occurrences} == {"Intel", "Intel Corp"}


def test_incidences_sorted_by_canonical_id_deterministic():
    snapper = _StubSnapper({"Zeta": "z", "Alpha": "a", "Mid": "m"})
    mentions = [_mention("Zeta", [[1, 5]]), _mention("Alpha", [[6, 11]]),
                _mention("Mid", [[12, 15]])]
    incs = resolve_incidences("d", mentions, snapper,
                              resolution_universe_fingerprint=FP)
    assert [i.canonical_id for i in incs] == ["a", "m", "z"]


# --------------------------------------------------------------------------- #
# span pass-through: carried verbatim, never interpreted                       #
# --------------------------------------------------------------------------- #
def test_spans_passed_through_verbatim():
    snapper = _StubSnapper({"Intel": "intel"})
    incs = resolve_incidences("d", [_mention("Intel", [[95730, 95735]])], snapper,
                              resolution_universe_fingerprint=FP)
    span = incs[0].occurrences[0].span
    assert (span.char_start, span.char_end) == (95730, 95735)


def test_mention_with_no_spans_produces_no_incidence():
    snapper = _StubSnapper({"Intel": "intel"})
    incs = resolve_incidences("d", [_mention("Intel", [])], snapper,
                              resolution_universe_fingerprint=FP)
    assert incs == ()


# --------------------------------------------------------------------------- #
# exact-first, NEVER fuzzy — the gate rejects a non-exact snap_method          #
# --------------------------------------------------------------------------- #
def test_fuzzy_resolution_is_never_admitted():
    fuzzy = _StubSnapper({"Intell": "intel"}, method="fuzzy:jaro")
    incs = resolve_incidences("d", [_mention("Intell", [[1, 7]])], fuzzy,
                              resolution_universe_fingerprint=FP)
    assert incs == ()  # a fuzzy hit is not an admission event


# --------------------------------------------------------------------------- #
# vote provenance — None ≠ empty                                               #
# --------------------------------------------------------------------------- #
def test_baseline_arm_carries_no_vote_provenance():
    snapper = _StubSnapper({"Intel": "intel"})
    incs = resolve_incidences("d", [_mention("Intel", [[1, 6]])], snapper,
                              resolution_universe_fingerprint=FP)
    assert incs[0].occurrences[0].vote_provenance is None


def test_treatment_arm_carries_typing_sources():
    snapper = _StubSnapper({"Intel": "intel"})
    prov = [{"kind": "typing_source", "mode": "vote", "type": "ORG", "score": 0.9}]
    incs = resolve_incidences("d", [_mention("Intel", [[1, 6]], provenance=prov)],
                              snapper, resolution_universe_fingerprint=FP)
    vp = incs[0].occurrences[0].vote_provenance
    assert vp is not None
    assert vp.typing_sources == ("typing_source:vote:ORG@0.9",)


# --------------------------------------------------------------------------- #
# universe fingerprint is required + deterministic                            #
# --------------------------------------------------------------------------- #
def test_empty_fingerprint_rejected():
    snapper = _StubSnapper({"Intel": "intel"})
    with pytest.raises(ValueError):
        resolve_incidences("d", [_mention("Intel", [[1, 6]])], snapper,
                           resolution_universe_fingerprint="")


def test_fingerprint_universe_is_deterministic_and_order_independent():
    a = fingerprint_universe({"z": 1, "a": 2}, ["intel", "nvidia"])
    b = fingerprint_universe({"a": 2, "z": 1}, ["intel", "nvidia"])
    assert a == b and a.startswith("sha256:")
    assert fingerprint_universe(["nvidia", "intel"]) != a


# --------------------------------------------------------------------------- #
# LIVE demo — the real exact matcher over a caller-injected synthetic universe #
# --------------------------------------------------------------------------- #
class _EngineSnapper:
    """Adapts a real :class:`SnappingEngine` to the gate's resolver call."""

    def __init__(self, engine: SnappingEngine) -> None:
        self.engine = engine

    def propose(self, surface, *, surface_type="", corroboration_status="uncorroborated"):
        return self.engine.propose(surface, surface_type=surface_type,
                                   original_corroboration_status=corroboration_status)


def _live_snapper() -> _EngineSnapper:
    # A DISJOINT, invented universe injected as data — loom holds none of this.
    masters = [
        MasterCandidate(
            canonical_id="intel-master",
            master_type="company_master",
            canonical_surface="Intel",
            exact_keys=[("Intel", "name")],
            search_terms=["Intel", "the board"],  # "board" retrieved, not an id key
        ),
    ]
    engine = SnappingEngine(InMemoryCandidateProvider(masters), config=SnapConfig())
    return _EngineSnapper(engine)


def test_live_gate_intel_survives_the_board_dies():
    """'Intel' resolves and survives; 'The Board' does not."""
    snapper = _live_snapper()
    mentions = [
        _mention("Intel", [[100, 105]]),      # resolves to the injected master
        _mention("The Board", [[200, 209]]),  # seen (via 'board') but no identity key
    ]
    incs = resolve_incidences("sealed-doc-1", mentions, snapper,
                              resolution_universe_fingerprint=FP)
    assert [i.canonical_id for i in incs] == ["intel-master"]
    assert incs[0].occurrences[0].surface == "Intel"
    # And the snap that admitted it was EXACT.
    r = snapper.propose("Intel", surface_type="ORG")
    assert r.snap_method.startswith("exact:")
    assert snapper.propose("The Board", surface_type="ORG").canonical_id is None
