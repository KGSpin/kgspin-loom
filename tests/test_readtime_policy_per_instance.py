"""A ReadTimeSnapper carries its own NormalizationPolicy, and snap_world honours a caller ``skip``.
Lorem fixtures."""

from __future__ import annotations

from kgspin_interface.graph_store import Alias, Entity, GraphQuery

from gog_fakes import InMemoryGraphStore
from kgspin_loom.engine.assembly import AssemblyIndex
from kgspin_loom.engine.service import snap_world
from kgspin_loom.snapping import ReadTimeSnapper
from kgspin_loom.snapping.normalize import (
    EMPTY_NORMALIZATION_POLICY,
    NormalizationPolicy,
    default_policy,
    normalize_for_match,
    scoped_policy,
)

PEEL = NormalizationPolicy(safe_suffixes=("inc",))


def _store():
    return InMemoryGraphStore([Entity(
        entity_id="master:lorem", entity_type="COMPANY", name="Lorem Inc",
        master_type="company_master", extraction_method="registry",
        alias_entries=(Alias(surface="Lorem Inc", kind="legal_name"),))], [])


def test_scoped_policy_outranks_the_process_default_and_unwinds(monkeypatch):
    monkeypatch.delenv("LOOM_NORMALIZATION_POLICY_CONFIG", raising=False)
    assert default_policy() is EMPTY_NORMALIZATION_POLICY
    with scoped_policy(PEEL):
        assert normalize_for_match("Lorem Inc") == "lorem"
    assert normalize_for_match("Lorem Inc") == "lorem inc"
    with scoped_policy(None):
        assert default_policy() is EMPTY_NORMALIZATION_POLICY


def test_two_snappers_in_one_process_run_under_their_own_policy(monkeypatch):
    monkeypatch.delenv("LOOM_NORMALIZATION_POLICY_CONFIG", raising=False)
    view = _store().query(GraphQuery())
    peeling = ReadTimeSnapper.from_view(view, normalization_policy=PEEL)
    plain = ReadTimeSnapper.from_view(view)
    assert peeling.snap("Lorem", surface_type="COMPANY").snapped
    assert not plain.snap("Lorem", surface_type="COMPANY").snapped
    assert default_policy() is EMPTY_NORMALIZATION_POLICY     # nothing leaked


class _CountingSnapper:
    def __init__(self):
        self.seen = []

    def snap(self, surface, *, surface_type=""):
        self.seen.append(surface)

        class V:
            snapped, canonical_id = False, None
        return V()


def test_snap_world_never_hands_a_skipped_key_to_the_snapper():
    idx = AssemblyIndex()
    idx.key_meta["COMPANY|a"] = {"canonical_surface": "A", "entity_type": "COMPANY"}
    idx.key_meta["COMPANY|b"] = {"canonical_surface": "B", "entity_type": "COMPANY"}
    s = _CountingSnapper()
    snap_world(idx, s, skip=lambda bkey, meta: bkey.endswith("|a"))
    assert s.seen == ["B"]
