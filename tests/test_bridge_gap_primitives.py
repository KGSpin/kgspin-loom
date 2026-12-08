"""BRIDGE-GAP primitives (bridge discovery).

Covers:

  * **components() union-find.** Correctness on disjoint groups AND the N=1
    REQUIRED degeneration; pending (un-fetched) atoms never join a component;
    deterministic labeling.
  * **bridge_gap_report().** Ranked boundary-entity pairs per component-pair,
    hub-cap exclusion, determinism; the N=1 degeneration emits frontier-expansion
    targets + within-component near-miss pairs instead (same primitive).
  * **simulate_admission().** Known-answer: a 2-component fixture + a candidate
    touching both -> ``component_merges == 1``; touching <=1 component scores 0.
  * **tag_admission_on_resume().** The resume-seam tag
    (bridge_positive / in_component_only / bridge_neutral) from the ACTUAL delta on
    re-assembly; the all-neutral honest-empty verdict.
  * **AntiBridgeRegistry (in-memory only).** ``register_pending``
    refuses to re-open a dead gap under the SAME lens; a different lens retries; the
    identity path (no registry injected) is UNCHANGED.

loom stays DOMAIN-BLIND: fixtures use abstract THING/HUBTYPE placeholder types, no
real-world entities — mirrors loom's mechanism-only contract.
"""

from __future__ import annotations

import pytest

from kgspin_loom.engine.anti_bridge import AntiBridgeRegistry, DeadGapError
from kgspin_loom.engine.assembly import AssemblyIndex
from kgspin_loom.engine.components import (
    BRIDGE_NEUTRAL,
    BRIDGE_POSITIVE,
    IN_COMPONENT_ONLY,
    BoundaryPair,
    bridge_gap_report,
    components,
    simulate_admission,
    summarize_admission_tags,
    tag_admission_on_resume,
)
from kgspin_loom.engine.config import BridgeGapConfig

from gog_fakes import build_index

K = lambda t, s: f"{t}|{s}"  # noqa: E731 -- terse canonical-key builder for fixtures


# ══════════════════════════════════════════════════════════════════════════════════
# components() union-find
# ══════════════════════════════════════════════════════════════════════════════════


def _two_disjoint_groups_index():
    """Group A (sgA1<->sgA2 via 'alpha') and group B (sgB1<->sgB2 via 'beta'); no
    entity shared across groups."""
    return build_index({
        "sgA1": {"entities": [{"type": "THING", "surface": "alpha"}]},
        "sgA2": {"entities": [{"type": "THING", "surface": "alpha"}]},
        "sgB1": {"entities": [{"type": "THING", "surface": "beta"}]},
        "sgB2": {"entities": [{"type": "THING", "surface": "beta"}]},
    })


def test_components_two_disjoint_groups():
    idx = _two_disjoint_groups_index()
    labeling = components(idx)
    assert labeling.n_components == 2
    label_a = labeling.component_of("sgA1")
    label_b = labeling.component_of("sgB1")
    assert label_a != label_b
    assert labeling.component_of("sgA2") == label_a
    assert labeling.component_of("sgB2") == label_b
    assert labeling.members[label_a] == frozenset({"sgA1", "sgA2"})
    assert labeling.members[label_b] == frozenset({"sgB1", "sgB2"})


def test_components_n1_required_degeneration():
    """A chain sgA-(q)-sgB-(r)-sgC folds into exactly ONE component."""
    idx = build_index({
        "sgA": {"entities": [{"type": "THING", "surface": "p"}, {"type": "THING", "surface": "q"}]},
        "sgB": {"entities": [{"type": "THING", "surface": "q"}, {"type": "THING", "surface": "r"}]},
        "sgC": {"entities": [{"type": "THING", "surface": "r"}, {"type": "THING", "surface": "s"}]},
    })
    labeling = components(idx)
    assert labeling.n_components == 1
    only_label = labeling.component_of("sgA")
    assert labeling.component_of("sgB") == only_label
    assert labeling.component_of("sgC") == only_label
    assert labeling.members[only_label] == frozenset({"sgA", "sgB", "sgC"})


def test_components_pending_atoms_excluded():
    idx = _two_disjoint_groups_index()
    idx.register_pending("sgGap", K("THING", "alpha"))
    labeling = components(idx)
    assert "sgGap" not in labeling.label_of
    assert all("sgGap" not in members for members in labeling.members.values())


def test_components_deterministic():
    idx = _two_disjoint_groups_index()
    first = components(idx)
    second = components(idx)
    assert first.label_of == second.label_of
    assert first.members == second.members
    assert first.n_components == second.n_components


# ══════════════════════════════════════════════════════════════════════════════════
# bridge_gap_report(): hub-cap exclusion, ranking, determinism, N=1 degeneration
# ══════════════════════════════════════════════════════════════════════════════════

# small thresholds so the fixture stays tiny and deterministic (config layer:
# caller-overridable, never a magic number baked into components.py).
_SMALL_CONFIG = BridgeGapConfig(hub_cap=3, df_band_min=2, df_band_max=3, top_k=5)


def _two_component_hub_fixture():
    """Group A: alpha/gamma (non-hub) + hub_x pushed to df=4 (over hub_cap=3) by three
    hub-only docs. Group B: beta/delta (non-hub). A and B share nothing."""
    return build_index({
        "sgA1": {"entities": [{"type": "THING", "surface": "alpha"}, {"type": "HUBTYPE", "surface": "hub_x"}]},
        "sgA2": {"entities": [{"type": "THING", "surface": "alpha"}, {"type": "THING", "surface": "gamma"}]},
        "sgA3": {"entities": [{"type": "HUBTYPE", "surface": "hub_x"}]},
        "sgA4": {"entities": [{"type": "HUBTYPE", "surface": "hub_x"}]},
        "sgA5": {"entities": [{"type": "HUBTYPE", "surface": "hub_x"}]},
        "sgB1": {"entities": [{"type": "THING", "surface": "beta"}]},
        "sgB2": {"entities": [{"type": "THING", "surface": "beta"}, {"type": "THING", "surface": "delta"}]},
    })


def test_bridge_gap_report_excludes_hub_and_ranks_boundary_pairs():
    idx = _two_component_hub_fixture()
    assert idx.document_frequency(K("HUBTYPE", "hub_x")) == 4  # > hub_cap=3

    report = bridge_gap_report(idx, config=_SMALL_CONFIG)
    assert report.n_components == 2
    assert report.frontier_expansion_targets == ()
    assert report.near_miss_pairs == ()
    assert len(report.component_pairs) == 1

    pair_gap = report.component_pairs[0]
    assert pair_gap.pairs, "expected ranked boundary pairs between the two components"

    hub_key = K("HUBTYPE", "hub_x")
    group_a_keys = {K("THING", "alpha"), K("THING", "gamma")}
    group_b_keys = {K("THING", "beta"), K("THING", "delta")}
    for pair in pair_gap.pairs:
        assert pair.ent_a != hub_key and pair.ent_b != hub_key, "hub entity must be excluded"
        assert pair.expected_gain == 1
        # one endpoint from each side (order not guaranteed which label is "a").
        sides = {pair.ent_a, pair.ent_b}
        assert (sides & group_a_keys) and (sides & group_b_keys)

    # the highest-specificity pair (both endpoints at df=2, inside the mid-df band)
    # ranks first: alpha<->beta.
    top = pair_gap.pairs[0]
    assert {top.ent_a, top.ent_b} == {K("THING", "alpha"), K("THING", "beta")}


def test_bridge_gap_report_deterministic():
    idx = _two_component_hub_fixture()
    first = bridge_gap_report(idx, config=_SMALL_CONFIG)
    second = bridge_gap_report(idx, config=_SMALL_CONFIG)
    assert first == second


def test_bridge_gap_report_n1_degeneration_emits_frontier_and_near_miss():
    idx = build_index({
        "sgA": {"entities": [{"type": "THING", "surface": "p"}, {"type": "THING", "surface": "q"}]},
        "sgB": {"entities": [{"type": "THING", "surface": "q"}, {"type": "THING", "surface": "r"}]},
    })
    report = bridge_gap_report(idx, config=_SMALL_CONFIG)
    assert report.n_components == 1
    assert report.degenerate is True
    assert report.component_pairs == ()
    assert report.frontier_expansion_targets, "N=1 must still emit a candidate set"
    assert report.near_miss_pairs, "N=1 must still emit within-component latent pairs"
    assert all(isinstance(p, BoundaryPair) and p.expected_gain == 0 for p in report.near_miss_pairs)


# ══════════════════════════════════════════════════════════════════════════════════
# simulate_admission(): known-answer + the <=1-component-scores-0 precision gate
# ══════════════════════════════════════════════════════════════════════════════════


def _two_singleton_components_index():
    """The simplest 2-component fixture: one doc per component, no internal bridge."""
    return build_index({
        "sgA": {"entities": [{"type": "THING", "surface": "alpha"}]},
        "sgB": {"entities": [{"type": "THING", "surface": "beta"}]},
    })


def test_simulate_admission_known_answer_touching_both_scores_one_merge():
    idx = _two_singleton_components_index()
    labeling = components(idx)
    assert labeling.n_components == 2

    result = simulate_admission(idx, {K("THING", "alpha"), K("THING", "beta")}, labeling=labeling)
    assert result.component_merges == 1
    assert result.connectivity_gain == 1.0
    assert len(result.touched_components) == 2


def test_simulate_admission_touching_one_component_scores_zero():
    idx = _two_singleton_components_index()
    labeling = components(idx)
    result = simulate_admission(idx, {K("THING", "alpha")}, labeling=labeling)
    assert result.component_merges == 0
    assert result.connectivity_gain == 0.0


def test_simulate_admission_touching_nothing_scores_zero():
    idx = _two_singleton_components_index()
    labeling = components(idx)
    result = simulate_admission(idx, {K("THING", "nowhere")}, labeling=labeling)
    assert result.component_merges == 0
    assert result.connectivity_gain == 0.0
    assert result.touched_components == frozenset()


# ══════════════════════════════════════════════════════════════════════════════════
# tag_admission_on_resume(): the ACTUAL delta at the needs_fetch resume seam
# ══════════════════════════════════════════════════════════════════════════════════


def test_tag_admission_on_resume_bridge_positive_merges_components():
    before = _two_singleton_components_index()
    before_labeling = components(before)
    after = build_index({
        "sgA": {"entities": [{"type": "THING", "surface": "alpha"}]},
        "sgB": {"entities": [{"type": "THING", "surface": "beta"}]},
        "sgC": {"entities": [{"type": "THING", "surface": "alpha"}, {"type": "THING", "surface": "beta"}]},
    })
    tag = tag_admission_on_resume(before, after, "sgC", before_labeling=before_labeling)
    assert tag == BRIDGE_POSITIVE


def test_tag_admission_on_resume_in_component_only_extends_without_merge():
    before = _two_singleton_components_index()
    before_labeling = components(before)
    after = build_index({
        "sgA": {"entities": [{"type": "THING", "surface": "alpha"}]},
        "sgB": {"entities": [{"type": "THING", "surface": "beta"}]},
        "sgD": {"entities": [{"type": "THING", "surface": "alpha"}, {"type": "THING", "surface": "new_in_a"}]},
    })
    tag = tag_admission_on_resume(before, after, "sgD", before_labeling=before_labeling)
    assert tag == IN_COMPONENT_ONLY


def test_tag_admission_on_resume_bridge_neutral_touches_nothing():
    before = _two_singleton_components_index()
    before_labeling = components(before)
    after = build_index({
        "sgA": {"entities": [{"type": "THING", "surface": "alpha"}]},
        "sgB": {"entities": [{"type": "THING", "surface": "beta"}]},
        "sgE": {"entities": [{"type": "THING", "surface": "isolated"}]},
    })
    tag = tag_admission_on_resume(before, after, "sgE", before_labeling=before_labeling)
    assert tag == BRIDGE_NEUTRAL


def test_summarize_admission_tags_all_neutral_is_honest_empty():
    tags = {"sgE": BRIDGE_NEUTRAL, "sgF": BRIDGE_NEUTRAL}
    summary = summarize_admission_tags(tags)
    assert summary["verdict"] == "no bridge material"
    assert summary["bridge_positive"] == 0
    assert summary["total"] == 2


def test_summarize_admission_tags_mixed_verdicts():
    positive_mix = summarize_admission_tags({"a": BRIDGE_POSITIVE, "b": BRIDGE_NEUTRAL})
    assert positive_mix["verdict"] == "bridge material found"

    extend_only = summarize_admission_tags({"a": IN_COMPONENT_ONLY, "b": IN_COMPONENT_ONLY})
    assert extend_only["verdict"] == "extends existing components only"

    assert summarize_admission_tags({})["verdict"] is None


# ══════════════════════════════════════════════════════════════════════════════════
# AntiBridgeRegistry (descoped, in-memory only): suppress + retry semantics
# ══════════════════════════════════════════════════════════════════════════════════


def test_anti_bridge_registry_suppresses_same_lens_reopen():
    registry = AntiBridgeRegistry()
    registry.mark_resolved_empty((0, 1), K("THING", "x"), "lensA")
    assert registry.is_dead((0, 1), K("THING", "x"), "lensA") is True
    # component_pair is order-normalized.
    assert registry.is_dead((1, 0), K("THING", "x"), "lensA") is True

    idx = AssemblyIndex.from_rows([], [])
    with pytest.raises(DeadGapError):
        idx.register_pending(
            "gap_sg", K("THING", "x"), registry=registry, component_pair=(0, 1), lens="lensA"
        )
    assert "gap_sg" not in idx.pending_source_graphs


def test_anti_bridge_registry_allows_different_lens_retry():
    registry = AntiBridgeRegistry()
    registry.mark_resolved_empty((0, 1), K("THING", "x"), "lensA")

    idx = AssemblyIndex.from_rows([], [])
    idx.register_pending(
        "gap_sg", K("THING", "x"), registry=registry, component_pair=(0, 1), lens="lensB"
    )
    assert idx.pending_source_graphs["gap_sg"] == {"provenance": None}


def test_register_pending_identity_path_unchanged_without_registry():
    """No ``registry`` injected -> behaviour is BYTE-IDENTICAL to the registry-less path."""
    idx = AssemblyIndex.from_rows([], [])
    idx.register_pending("gap_sg", K("THING", "x"))
    assert idx.pending_source_graphs["gap_sg"] == {"provenance": None}
    assert K("THING", "x") in idx.by_canonical_key
    assert "gap_sg" in idx.by_canonical_key[K("THING", "x")]
