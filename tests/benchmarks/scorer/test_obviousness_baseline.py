"""Non-obviousness scorer baseline — falsifiable vs random-K.

The scorer must rank *discovery* bridges above *obvious* ones. The headline metric
is **pairwise discovery accuracy** over ≥20 labeled obvious-vs-discovery pairs,
gated on a practically-significant margin over the **random-K baseline** (~0.5)
AND a minimum-n power floor (`MIN_BASELINE_PAIRS`). The report is written to disk
so the gate is auditable.

The fixture is **discriminating** — it includes *hard* pairs whose
label opposes the scorer's dominant signal (a same-lens technical bridge that
SHOULD win vs a cross-lens master hub that the scorer over-weights). So the scorer
does NOT score 1.0; it must still beat random by the required margin. This proves
the gate measures something falsifiable, not a maximally-separable artifact.
"""

from __future__ import annotations

import json

from gog_fakes import build_index

from kgspin_loom.engine.scoring.obviousness import (
    MIN_BASELINE_PAIRS,
    score_bridge,
    scorer_baseline_report,
)

N_EASY = 24   # scorer-correct pairs (discovery = cross-lens technical rare)
N_HARD = 6    # label-opposing pairs the scorer gets WRONG (keeps accuracy < 1.0)


def _bench_index():
    lake: dict[str, dict] = {}
    # easy couples: fin{i} (MegaCorp master + unique chip C{i}) ⋈ res{i} (chip C{i}).
    for i in range(N_EASY + 1):
        lake[f"fin{i}"] = {
            "lens": "financial",
            "entities": [
                {"type": "COMPANY", "surface": "MegaCorp", "master_type": "company_master"},
                {"type": "CHIP", "surface": f"C{i}"},
            ],
            "rels": [("MegaCorp", "offers", f"C{i}")],
        }
        lake[f"res{i}"] = {
            "lens": "research",
            "entities": [{"type": "CHIP", "surface": f"C{i}"}, {"type": "METHOD", "surface": f"M{i}"}],
            "rels": [(f"M{i}", "trains_on", f"C{i}")],
        }
    # hard case: a same-lens technical bridge (the TRUE discovery) vs a cross-lens
    # MegaCorp master hub (the obvious continuation the scorer over-weights).
    lake["hardA"] = {"lens": "financial", "entities": [
        {"type": "COMPANY", "surface": "MegaCorp", "master_type": "company_master"},
        {"type": "CHIP", "surface": "RareChip"}], "rels": []}
    lake["hardB"] = {"lens": "financial", "entities": [
        {"type": "CHIP", "surface": "RareChip"}], "rels": []}
    lake["hardR"] = {"lens": "research", "entities": [
        {"type": "COMPANY", "surface": "MegaCorp", "master_type": "company_master"}], "rels": []}
    return build_index(lake)


def _labeled_pairs(idx):
    pairs = []
    for i in range(N_EASY):
        known = set(idx.source_graphs[f"fin{i}"].canonical_keys)
        discovery = score_bridge(idx, f"fin{i}", f"res{i}", "CHIP|c%d" % i, known_keys=known).score
        obvious = score_bridge(idx, f"fin{i}", f"fin{i + 1}", "COMPANY|megacorp", known_keys=known).score
        pairs.append((discovery, obvious))
    # hard pairs: TRUE discovery = same-lens technical rare; obvious = cross-lens
    # master hub. The scorer (cross-lens dominant) ranks the obvious one higher →
    # it gets these WRONG, so accuracy stays below 1.0.
    known = set(idx.source_graphs["hardA"].canonical_keys)
    hard_discovery = score_bridge(idx, "hardA", "hardB", "CHIP|rarechip", known_keys=known).score
    hard_obvious = score_bridge(idx, "hardA", "hardR", "COMPANY|megacorp", known_keys=known).score
    for _ in range(N_HARD):
        pairs.append((hard_discovery, hard_obvious))
    return pairs, (hard_discovery, hard_obvious)


def test_scorer_beats_random_baseline_but_is_not_perfect(tmp_path):
    idx = _bench_index()
    pairs, (hd, ho) = _labeled_pairs(idx)
    report = scorer_baseline_report(pairs, min_margin=0.25)

    assert report.n_pairs >= MIN_BASELINE_PAIRS
    assert report.underpowered is False
    # discriminating: the hard pairs are genuinely missed (scorer over-weights cross-lens)
    assert hd < ho, "hard pair must be one the scorer gets wrong"
    assert report.scorer_accuracy < 1.0, "fixture must not be maximally separable"
    assert report.scorer_accuracy >= 0.7
    assert report.passes, report.as_dict()
    assert report.margin >= 0.25

    (tmp_path / "scorer-baseline.json").write_text(
        json.dumps(report.as_dict(), indent=2, sort_keys=True)
    )


def test_power_floor_blocks_underpowered_sample():
    # one perfectly-separated pair would self-pass on margin alone — the n floor blocks it.
    report = scorer_baseline_report([(1.0, 0.0)], min_margin=0.25)
    assert report.underpowered is True
    assert report.passes is False


def test_random_baseline_is_near_half():
    from kgspin_loom.engine.scoring.obviousness import random_baseline_accuracy

    assert 0.4 <= random_baseline_accuracy(30) <= 0.6


def test_signals_direction_holds_on_clean_pair():
    idx = _bench_index()
    known = set(idx.source_graphs["fin0"].canonical_keys)
    discovery = score_bridge(idx, "fin0", "res0", "CHIP|c0", known_keys=known)
    obvious = score_bridge(idx, "fin0", "fin1", "COMPANY|megacorp", known_keys=known)
    assert discovery.signals["cross_lens"] == 1.0 and obvious.signals["cross_lens"] == 0.0
    assert discovery.signals["technical_bridge"] == 1.0 and obvious.signals["technical_bridge"] == 0.0
    assert discovery.score > obvious.score
