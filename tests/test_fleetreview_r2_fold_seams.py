"""Plural-fold seam fixes.

Covers:

  * **Seam 1** — ``stitch_two_hop`` emits FOLDED offering keys while world
    node ids are minted UNFOLDED; ``_stitched_seed_ids`` silently dropped every
    plural-surface stitched seed (the previously-working "chips"="chips" case
    REGRESSED). Proven fixed END-TO-END through ``assemble_world`` +
    ``serialize_world`` — not just plural.py in isolation.
  * **Seam 2** — ``build/scorer.py`` compared unfolded node norms against the
    now-folded ``JoinGuard.allowlist`` / ``near_misses`` sets: spurious
    ``weak_join`` on gazetteer-allowlisted plural nodes, silently dead
    ``near_miss``. Both signals proven to fire correctly again.
  * **Mis-folds** — caches→cach, axes→ax, windows→window,
    philips→philip, news→new, aws→aw, ses→se. All listed cases now fold
    correctly or not at all; the cache/caches pair MERGES; the normalizer
    contract version is bumped so snapshots built before the fix cross-miss.

Domain vocabulary in this file is injected test FIXTURE data (loom src ships none of it — see tests/test_domain_token_gate.py).
"""

from __future__ import annotations

import pytest

from kgspin_loom.build.scorer import investigation_candidates
from kgspin_loom.build.world_graph import (
    _stitched_seed_ids,
    assemble_world,
    serialize_world,
    source_from_edge_list,
)
from kgspin_loom.engine.merge_policy import NONMASTER_NORMALIZER_VERSION
from kgspin_loom.stitch.naive_join import StitchSpec, key_normalize
from kgspin_loom.stitch.plural import (
    DEFAULT_IRREGULAR_FOLDS,
    DEFAULT_PLURAL_EXCEPTIONS,
    default_plural_irregulars,
    load_plural_irregulars,
    strip_trailing_plural,
)

# ── injected stitch vocabulary (fixture data — loom ships none) ───────────────
STITCH_SPEC = StitchSpec(
    bridge_type="COMMERCIAL_OFFERING",
    seed_type="COMPANY",
    target_type="CONDITION",
    left_predicate="offers",
    right_predicate="treats",
    frequency_guard_types=frozenset({"COMMERCIAL_OFFERING"}),
)


def _world(fin_offering: str, clin_offering: str, *, gazetteer=None,
           clin_condition: str = "Fever"):
    """A minimal two-lens world stitched through one bridge surface."""
    fin = {
        "entities": [
            {"text": "Acme Corp", "entity_type": "COMPANY"},
            {"text": fin_offering, "entity_type": "COMMERCIAL_OFFERING"},
        ],
        "relationships": [
            {"subject": "Acme Corp", "predicate": "offers", "object": fin_offering},
        ],
    }
    clin = {
        "entities": [
            {"text": clin_offering, "entity_type": "COMMERCIAL_OFFERING"},
            {"text": clin_condition, "entity_type": "CONDITION"},
        ],
        "relationships": [
            {"subject": clin_offering, "predicate": "treats", "object": clin_condition},
        ],
    }
    sources = [
        source_from_edge_list(fin, {"id": "f1", "lens": "left", "partition": "ACME",
                                     "extraction_class": "deterministic"}),
        source_from_edge_list(clin, {"id": "c1", "lens": "right",
                                      "extraction_class": "curated"}),
    ]
    return assemble_world(sources, stitch_pair=("left", "right"),
                          stitch_spec=STITCH_SPEC, gazetteer_surfaces=gazetteer)


# ══════════════════════════════════════════════════════════════════════════════
# Seam 1 — stitched seeds survive the fold, end-to-end through world_graph
# ══════════════════════════════════════════════════════════════════════════════
def test_chips_case_stitches_and_seeds_end_to_end():
    """The regressed both-graphs-say-"chips" case: the path stitches AND its
    plural-surface nodes come back as serialized seeds (they were silently
    dropped at world_graph.py:_stitched_seed_ids pre-fix)."""
    world = _world("Chips", "Chips")
    assert len(world.stitched_paths) == 1
    p = world.stitched_paths[0]
    assert p.bridge == "chip"            # the FOLDED join key
    assert p.bridge_display == "chips"   # the real surface, for display

    seeds = _stitched_seed_ids(world)
    assert "COMMERCIAL_OFFERING|chips" in seeds   # plural node id found again
    assert "COMPANY|acme corp" in seeds
    assert "CONDITION|fever" in seeds

    payload = serialize_world(world)
    served = {n["id"] for n in payload["nodes"]}
    assert "COMMERCIAL_OFFERING|chips" in served
    # the serialized path shows the REAL surface again, key rides along
    sp = payload["stitched_paths"][0]
    assert sp["bridge"] == "chips"
    assert sp["bridge_key"] == "chip"
    assert "chips" in sp["rendered"]


def test_cross_plural_stitch_seeds_both_equivalence_class_nodes():
    """The fold's raison d'être: "GPU" (left) joins "GPUs" (right); BOTH nodes
    of the folded equivalence class become seeds."""
    world = _world("GPU", "GPUs")
    assert len(world.stitched_paths) == 1
    assert world.stitched_paths[0].bridge == "gpu"
    seeds = _stitched_seed_ids(world)
    assert "COMMERCIAL_OFFERING|gpu" in seeds
    assert "COMMERCIAL_OFFERING|gpus" in seeds


def test_singular_case_unchanged():
    world = _world("Paxlovid", "Paxlovid")
    assert len(world.stitched_paths) == 1
    sp = serialize_world(world)["stitched_paths"][0]
    assert sp["bridge"] == sp["bridge_key"] == "paxlovid"
    assert "COMMERCIAL_OFFERING|paxlovid" in _stitched_seed_ids(world)


# ══════════════════════════════════════════════════════════════════════════════
# Seam 2 — scorer signals compare in the folded key space
# ══════════════════════════════════════════════════════════════════════════════
def test_gazetteer_allowlisted_plural_node_does_not_fire_weak_join():
    """A plural-labeled seam node whose surface IS gazetteer-allowlisted must
    not fire ``weak_join`` (pre-fix: unfolded "chips" ∉ folded {"chip"} →
    spurious signal)."""
    world = _world("Chips", "Chips", gazetteer=frozenset({"Chips"}))
    seam_edges = [
        c for c in investigation_candidates(world)
        if "COMMERCIAL_OFFERING|chips" in (c["from"], c["to"])
    ]
    assert seam_edges, "expected edges touching the seam node"
    assert all(not c["signals"]["weak_join"] for c in seam_edges)


def test_weak_join_still_fires_without_gazetteer():
    """Control: the same seam WITHOUT gazetteer provenance is a weak join."""
    world = _world("Chips", "Chips")
    seam_edges = [
        c for c in investigation_candidates(world)
        if "COMMERCIAL_OFFERING|chips" in (c["from"], c["to"])
    ]
    assert seam_edges
    assert all(c["signals"]["weak_join"] for c in seam_edges)


def test_near_miss_fires_for_plural_labeled_adjacent_node():
    """``near_misses`` emits FOLDED surfaces; a plural-labeled node adjacent to
    a refused almost-join must fire ``near_miss`` (pre-fix: silently dead)."""
    world = _world("Remicade Kits", "Remicades", clin_condition="Arthritis")
    assert world.stitched_paths == []          # no exact join
    assert world.near_misses, "expected a near-miss between the two surfaces"
    cands = [
        c for c in investigation_candidates(world)
        if "COMMERCIAL_OFFERING|remicades" in (c["from"], c["to"])
    ]
    assert cands
    assert all(c["signals"]["near_miss"] for c in cands)


# ══════════════════════════════════════════════════════════════════════════════
# The listed mis-folds fold correctly or not at all
# ══════════════════════════════════════════════════════════════════════════════
def test_cache_caches_pair_merges():
    """The brief's binding case: cache/caches MUST merge (pre-fix: caches→cach)."""
    assert strip_trailing_plural("caches") == "cache"
    assert key_normalize("Caches") == key_normalize("Cache") == "cache"
    assert "caches" in DEFAULT_IRREGULAR_FOLDS


@pytest.mark.parametrize("word", [
    "axes",       # axe-or-axis: ambiguous → never folded (was "ax")
    "windows",    # proper/product form (was "window")
    "philips",    # proper noun (was "philip")
    "news",       # invariant mass noun (was "new")
    "aws",        # 3-char acronym (was "aw") — length guard
    "ses",        # 3-char acronym (was "se") — length guard
    "vegas",      # proper noun (was "vega")
    "analytics",  # mass noun (was "analytic")
    "sales",      # mass/function noun (was "sale")
    "analysis",   # -sis Greek singular (was "analysi")
    "basis", "crisis", "thesis", "diagnosis",   # -sis guard, unlisted
    "https",      # all-consonant fold result — vowel guard (was "http")
    "axis",       # exception-listed (plain-s rule would give "axi")
])
def test_listed_mis_folds_no_longer_fold(word):
    assert strip_trailing_plural(word) == word


@pytest.mark.parametrize("plural,singular", [
    ("gpus", "gpu"), ("chips", "chip"), ("boxes", "box"),
    ("watches", "watch"), ("dishes", "dish"), ("classes", "class"),
    ("niches", "niche"), ("headaches", "headache"),   # irregular map
    ("metrics", "metric"), ("topics", "topic"),       # -ics plurals still fold
    ("skis", "ski"), ("taxis", "taxi"),               # -is plurals still fold
])
def test_regular_folds_still_work(plural, singular):
    assert strip_trailing_plural(plural) == singular


def test_short_token_guard_is_three_chars():
    for tok in ("aws", "ses", "abs", "gas", "ids"):
        assert strip_trailing_plural(tok) == tok
    assert strip_trailing_plural("cats") == "cat"   # 4 chars folds


def test_normalizer_version_bumped_for_r2():
    """The plural-fold guard changes shift the non-master key space — cached snapshots
    keyed under v2 must cross-miss (brief task 3)."""
    assert NONMASTER_NORMALIZER_VERSION == 3


def test_review_listed_exceptions_shipped_in_default_list():
    for word in ("news", "axes", "axis", "windows", "philips", "vegas",
                 "analytics", "sales"):
        assert word in DEFAULT_PLURAL_EXCEPTIONS


def test_irregular_folds_env_config_is_additive(tmp_path, monkeypatch):
    fixture = tmp_path / "plural.yaml"
    fixture.write_text(
        "version: 1\nexceptions: [widgets]\nirregular_folds:\n  pastiches: pastiche\n"
    )
    monkeypatch.setenv("LOOM_PLURAL_EXCEPTIONS_CONFIG", str(fixture))
    irr = default_plural_irregulars()
    assert irr["pastiches"] == "pastiche"     # caller addition honoured
    assert irr["caches"] == "cache"           # built-in never dropped
    assert load_plural_irregulars(str(fixture))["caches"] == "cache"
    assert strip_trailing_plural("pastiches", frozenset(), irr) == "pastiche"
