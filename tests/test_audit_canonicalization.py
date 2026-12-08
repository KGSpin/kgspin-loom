"""Cross-domain canonicalization precision audit + bridge retention."""

from __future__ import annotations

from gog_fakes import build_index
from test_gog_assembly import LAKE

from kgspin_loom.tools.audit_canonicalization import (
    MIN_AUDIT_N,
    PRECISION_GATE,
    VERDICT_AGREED,
    VERDICT_AMBIGUOUS,
    VERDICT_DISAGREED,
    bridge_retention_rate,
    build_worklist,
    enumerate_canonicalization_events,
    precision_from_verdicts,
    sample_for_audit,
)


def test_enumerate_only_bridging_canonicalizations():
    idx = build_index(LAKE)
    events = enumerate_canonicalization_events(idx, min_df=2)
    keys = {e.canonical_key for e in events}
    # H100 (df=3) and MI300X (df=2) bridge; Blackwell (df=1) does not.
    assert "CHIP|h100" in keys
    assert "CHIP|mi300x" in keys
    assert "CHIP|blackwell" not in keys
    # one membership event per holder of H100 (df=3 → 3 events for that key)
    h100_events = [e for e in events if e.canonical_key == "CHIP|h100"]
    assert len(h100_events) == 3


def test_admits_filter_narrows_population():
    idx = build_index(LAKE)
    events = enumerate_canonicalization_events(
        idx, admits=lambda k, m: m.get("entity_type", "").upper() == "CHIP"
    )
    assert all(e.entity_type == "CHIP" for e in events)


def test_sample_is_reproducible_and_worklist_has_instructions():
    idx = build_index(LAKE)
    events = enumerate_canonicalization_events(idx)
    s1 = sample_for_audit(events, 3, seed=7)
    s2 = sample_for_audit(events, 3, seed=7)
    assert [e.canonical_key for e in s1] == [e.canonical_key for e in s2]
    work = build_worklist(s1)
    assert all("same entity" in row["instruction"].lower() for row in work)


def _graded(n_agreed, n_disagreed, n_ambiguous):
    from kgspin_loom.tools.audit_canonicalization import CanonEvent

    out = []
    for _ in range(n_agreed):
        out.append(CanonEvent("CHIP|x", "sg", "CHIP", "X", 2, verdict=VERDICT_AGREED))
    for _ in range(n_disagreed):
        out.append(CanonEvent("CHIP|y", "sg", "CHIP", "Y", 2, verdict=VERDICT_DISAGREED))
    for _ in range(n_ambiguous):
        out.append(CanonEvent("CHIP|z", "sg", "CHIP", "Z", 2, verdict=VERDICT_AMBIGUOUS))
    return out


def test_precision_passes_gate_with_high_precision_and_enough_n():
    # 60 agreed, 1 disagreed → precision ~0.984, CI low comfortably > 0.90.
    audit = precision_from_verdicts(_graded(60, 1, 3))
    assert audit.precision is not None and audit.precision > 0.95
    assert audit.ci_low > PRECISION_GATE
    assert audit.meets_gate is True
    assert audit.sample_below_min is False


def test_precision_fails_gate_on_false_merges():
    # 40 agreed, 12 disagreed → precision ~0.77, CI low below 0.90 → rejected.
    audit = precision_from_verdicts(_graded(40, 12, 0))
    assert audit.meets_gate is False
    assert audit.ci_low <= PRECISION_GATE
    assert len(audit.false_merges) == 12


def test_underpowered_sample_cannot_pass_even_if_perfect():
    # all agreed but n < MIN_AUDIT_N → gate cannot pass.
    audit = precision_from_verdicts(_graded(MIN_AUDIT_N - 5, 0, 0))
    assert audit.sample_below_min is True
    assert audit.meets_gate is False


def test_ambiguous_excluded_from_denominator():
    audit = precision_from_verdicts(_graded(50, 0, 10))
    # precision = 50/(50+0) = 1.0; ambiguous not in the denominator.
    assert audit.precision == 1.0
    assert audit.ambiguous == 10


def test_bridge_retention_reports_when_gold_dense():
    idx = build_index(LAKE)
    world = ["edgar:NVDA", "arxiv:1", "edgar:AMD", "arxiv:2"]
    # 30+ gold bridges so the slice is dense; H100/MI300X retained, fakes missed.
    gold = [{"canonical_key": "CHIP|h100",
             "source_graph_ids": ["edgar:NVDA", "arxiv:1"]}]
    gold += [{"canonical_key": "CHIP|mi300x",
              "source_graph_ids": ["edgar:AMD", "arxiv:2"]}]
    gold += [{"canonical_key": f"FAKE|{i}", "source_graph_ids": ["a", "b"]}
             for i in range(30)]
    readout = bridge_retention_rate(idx, world, gold)
    assert readout["status"] == "Reported"
    assert readout["retained"] == 2
    assert readout["retention_rate"] == round(2 / 32, 4)


def test_bridge_retention_inconclusive_on_sparse_gold():
    idx = build_index(LAKE)
    world = ["edgar:NVDA", "arxiv:1"]
    gold = [{"canonical_key": "CHIP|h100", "source_graph_ids": ["edgar:NVDA", "arxiv:1"]}]
    readout = bridge_retention_rate(idx, world, gold)
    # only 1 gold bridge << MIN_GOLD_DENSITY → Inconclusive, not a confirmed null.
    assert readout["status"] == "Inconclusive"
    assert readout["retention_rate"] is None
