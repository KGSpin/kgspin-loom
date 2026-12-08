"""Bridge expansion engine — N×K, ranked-K, dedup, bounding."""

from __future__ import annotations

from gog_fakes import build_index
from test_gog_assembly import LAKE

from kgspin_loom.engine.config import GoGConfig
from kgspin_loom.engine.expansion import ExpansionEngine
from kgspin_loom.engine.lenses import BridgeRule
from kgspin_loom.models.manifest import STATUS_COMPLETE


def _engine(idx, *, scorer_gate_passed=True, **cfg):
    # these tests exercise the live non-obviousness discovery scorer, so the gate
    # is treated as passed; the fallback path is covered separately below.
    config = GoGConfig(**{"default_n": 2, "default_k": 50, "max_n": 3, "max_k": 50, **cfg})
    rule = BridgeRule.from_entity_types(["CHIP"], name="ai")
    return ExpansionEngine(idx, config=config, bridge_rule=rule,
                           scorer_gate_passed=scorer_gate_passed)


def test_start_resolves_seed_and_seeds_frontier():
    idx = build_index(LAKE)
    eng = _engine(idx)
    m = eng.start("edgar:NVDA", "financial", n=1, k=50)
    assert m.source_graph_ids == ["edgar:NVDA"]
    # depth-1 frontier carries the H100 bridge (CHIP rule), not Blackwell (unique)
    keys = {b["canonical_key"] for b in m.frontier.unexpanded_bridges}
    assert "CHIP|h100" in keys
    assert "CHIP|blackwell" not in keys


def test_expansion_stitches_cross_corpus_via_shared_chip():
    idx = build_index(LAKE)
    eng = _engine(idx)
    m = eng.start("edgar:NVDA", "financial", n=1, k=50)
    eng.expand(m)
    # NVDA-10Q → H100 ← arxiv:1 stitches by construction; AMD too (shares H100).
    assert "arxiv:1" in m.source_graph_ids
    assert "edgar:AMD" in m.source_graph_ids
    assert m.status == STATUS_COMPLETE


def test_depth_n_controls_recursion_depth():
    idx = build_index(LAKE)
    eng = _engine(idx)
    # N=1: only the seed's direct bridges. arxiv:2 is reached only via AMD→MI300X (depth 2).
    m1 = eng.start("edgar:NVDA", "financial", n=1, k=50)
    eng.expand(m1)
    assert "arxiv:2" not in m1.source_graph_ids
    # N=2: AMD (depth 1) → MI300X → arxiv:2 (depth 2) now stitches.
    m2 = eng.start("edgar:NVDA", "financial", n=2, k=50)
    eng.expand(m2)
    assert "arxiv:2" in m2.source_graph_ids


def test_breadth_k_caps_per_level_and_is_ranked():
    idx = build_index(LAKE)
    eng = _engine(idx)
    # K=1 at level 1: NVDA shares H100 with {arxiv:1, edgar:AMD}; only the top-ranked
    # one is stitched (cross-lens arxiv outranks same-lens AMD).
    m = eng.start("edgar:NVDA", "financial", n=1, k=1)
    res = eng.expand_level(m)
    assert len(res.added_source_graph_ids) == 1
    assert res.added_source_graph_ids == ["arxiv:1"]  # cross-lens discovery ranked first
    assert any(c["to_source_graph_id"] == "edgar:AMD" for c in res.could_have_chosen)


def test_n_and_k_are_clamped_to_absolute_ceilings():
    idx = build_index(LAKE)
    eng = ExpansionEngine(idx, config=GoGConfig(max_n=2, max_k=3))
    m = eng.start("edgar:NVDA", "financial", n=99, k=99)
    assert m.n == 2 and m.k == 3  # clamped server-side, client cannot exceed


def test_frontier_dedups_a_key_across_the_whole_build():
    idx = build_index(LAKE)
    eng = _engine(idx)
    m = eng.start("edgar:NVDA", "financial", n=2, k=50)
    eng.expand(m)
    # H100 is expanded exactly once even though many graphs hold it.
    assert "CHIP|h100" in m.frontier.expanded_keys
    # no source-graph appears twice in the manifest (dedup by construction)
    assert len(m.source_graph_ids) == len(set(m.source_graph_ids))


def test_scorer_gate_falls_back_to_default_when_not_passed():
    # finding 1: when the baseline gate has NOT passed, the engine must NOT use the
    # non-obviousness discovery scorer — it falls back to the documented default.
    from kgspin_loom.engine.scoring.obviousness import default_scorer, score_bridge

    idx = build_index(LAKE)
    rule = BridgeRule.from_entity_types(["CHIP"], name="ai")
    cfg = GoGConfig(default_n=1, default_k=50, max_n=3, max_k=50)
    not_passed = ExpansionEngine(idx, config=cfg, bridge_rule=rule, scorer_gate_passed=False)
    assert not_passed._scorer is default_scorer
    passed = ExpansionEngine(idx, config=cfg, bridge_rule=rule, scorer_gate_passed=True)
    assert passed._scorer is score_bridge
    # an explicit scorer override always wins regardless of the gate
    custom = ExpansionEngine(idx, config=cfg, bridge_rule=rule, scorer=score_bridge)
    assert custom._scorer is score_bridge


def test_resume_does_not_bypass_absolute_n_ceiling():
    # finding 3: a persisted/tampered manifest.n must be clamped to config.max_n on
    # the resume (levels=None) path, exactly as K is re-clamped.
    idx = build_index(LAKE)
    eng = _engine(idx, max_n=1)
    m = eng.start("edgar:NVDA", "financial", n=1, k=50)
    eng.expand(m)
    # forge a tampered manifest claiming N=99 and resume — must not exceed max_n=1.
    m.n = 99
    eng.expand(m)
    # depth never advanced past the absolute ceiling (no depth-2 graph stitched).
    assert "arxiv:2" not in m.source_graph_ids


def test_any_entity_bridge_rule_is_permissive_default():
    idx = build_index(LAKE)
    eng = ExpansionEngine(idx, config=GoGConfig(default_n=1, default_k=50, max_n=3))
    m = eng.start("edgar:NVDA", "financial", n=1, k=50)
    # with the permissive rule, NVIDIA (COMPANY/RESEARCH_LAB) is not a shared key
    # (different types), but H100 still bridges → arxiv:1 + AMD stitch.
    eng.expand(m)
    assert "arxiv:1" in m.source_graph_ids
