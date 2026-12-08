"""Unit tests for the world-graph naive join .

Pure / offline — no network, no extraction engine. Exercises normalization,
the INJECTED predicate mapping (loom ships no domain
vocabulary — tests carry it as fixture data), the pre-indexed lookup, join
statistics, the two-hop stitch, and near-miss detection, plus one integration
check against the durable financial reference fixture + the MVP-collapsed
clinical gold.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest

from kgspin_loom.stitch.naive_join import (
    Graph,
    NodeIndex,
    canonical_predicate,
    join_statistics,
    near_misses,
    normalize_surface,
    stitch_two_hop,
)

REPO = Path(__file__).resolve().parents[1]
FIN_FIXTURE = REPO / "tests/fixtures/world_graph_reference/g_PFE-roundF-c5f9968.json"
CORPUS = REPO / "tests/fixtures/clinical"

# A deployment's stitch vocabulary — injected fixture DATA
# (loom ships none of it).
BRIDGE_TYPE = "COMMERCIAL_OFFERING"
FIN_PRED = "offers"
CLIN_PRED = "treats"
PREDICATE_MAPPING = {
    "offers": "offers", "develops": "offers", "sponsors": "offers",
    "markets": "offers", "manufactures": "offers", "funds": "offers",
    "produces": "offers",
}


def _stitch(fin, clin, **kw):
    return stitch_two_hop(
        fin, clin,
        bridge_type=BRIDGE_TYPE,
        left_predicate=FIN_PRED,
        right_predicate=CLIN_PRED,
        predicate_mapping=PREDICATE_MAPPING,
        **kw,
    )


def _near_misses(fin, clin, **kw):
    return near_misses(
        fin, clin,
        bridge_type=BRIDGE_TYPE,
        right_predicate=CLIN_PRED,
        predicate_mapping=PREDICATE_MAPPING,
        **kw,
    )


# ── normalization + predicate mapping ────────────────────────────────────────

def test_normalize_surface_strips_suffix_and_lowercases():
    assert normalize_surface("Pfizer Inc.") == "pfizer inc"
    assert normalize_surface("  COMIRNATY  ") == "comirnaty"
    assert normalize_surface("Bristol & Myers") == "bristol and myers"


def test_canonical_predicate_maps_develops_to_offers_via_injected_mapping():
    """develops→offers only through the INJECTED mapping — loom ships none."""
    assert canonical_predicate("offers", PREDICATE_MAPPING) == "offers"
    assert canonical_predicate("develops", PREDICATE_MAPPING) == "offers"
    assert canonical_predicate("SPONSORS", PREDICATE_MAPPING) == "offers"
    assert canonical_predicate("manufactures", PREDICATE_MAPPING) == "offers"
    # unmapped predicate falls through unchanged (lowercased)
    assert canonical_predicate("Treats", PREDICATE_MAPPING) == "treats"


def test_canonical_predicate_default_is_identity():
    """Loom's no-domain default: without an injected mapping,
    canonicalization is strip+lower identity — 'develops' stays 'develops'."""
    assert canonical_predicate("develops") == "develops"
    assert canonical_predicate("  Offers ") == "offers"
    assert canonical_predicate("Treats") == "treats"


# ── node index (O(1) lookup) ─────────────────────────────────────────────────

def test_node_index_build_and_lookup():
    g = Graph("d", entities=[
        {"text": "Pfizer Inc.", "entity_type": "COMPANY"},
        {"text": "Paxlovid", "entity_type": "COMMERCIAL_OFFERING"},
    ])
    idx = NodeIndex.build(g)
    assert idx.has("COMMERCIAL_OFFERING", "paxlovid")
    assert idx.has("company", "Pfizer Inc.")  # case/suffix-insensitive
    assert not idx.has("CONDITION", "paxlovid")
    assert idx.types_for_surface("Paxlovid") == {"COMMERCIAL_OFFERING"}


# ── stitch (the acceptance image) ────────────────────────────────────────────

def _tiny_graphs():
    financial = Graph("financial",
        entities=[
            {"text": "pfizer inc.", "entity_type": "COMPANY"},
            {"text": "paxlovid", "entity_type": "COMMERCIAL_OFFERING"},
        ],
        relationships=[{"subject": "pfizer inc.", "predicate": "offers", "object": "paxlovid"}],
    )
    clinical = Graph("clinical",
        entities=[
            {"text": "Paxlovid", "entity_type": "COMMERCIAL_OFFERING"},
            {"text": "COVID-19", "entity_type": "CONDITION"},
        ],
        relationships=[{"subject": "Paxlovid", "predicate": "treats", "object": "COVID-19"}],
    )
    return financial, clinical


def test_stitch_two_hop_acceptance_path():
    financial, clinical = _tiny_graphs()
    paths = _stitch(financial, clinical)
    assert len(paths) == 1
    p = paths[0]
    assert p.seed == "pfizer inc"
    assert p.bridge == "paxlovid"
    assert p.target == "covid-19"
    assert p.render() == "pfizer inc —offers→ paxlovid —treats→ covid-19"


def test_stitch_honors_injected_offers_develops_mapping():
    """A financial graph using `develops` still stitches when the caller-injected
    mapping canonicalizes it (loom itself ships no mapping)."""
    financial, clinical = _tiny_graphs()
    # Rename the financial edge to `develops`; the injected mapping maps it to offers.
    financial.relationships[0]["predicate"] = "develops"
    paths = _stitch(financial, clinical)
    assert len(paths) == 1
    assert paths[0].render() == "pfizer inc —offers→ paxlovid —treats→ covid-19"


def test_stitch_requires_bridge_typed_object():
    """An offers edge whose object is NOT a bridge-typed node does not stitch."""
    financial = Graph("financial",
        entities=[{"text": "pfizer inc.", "entity_type": "COMPANY"}],  # no paxlovid entity
        relationships=[{"subject": "pfizer inc.", "predicate": "offers", "object": "paxlovid"}],
    )
    _, clinical = _tiny_graphs()
    assert _stitch(financial, clinical) == []


# ── join statistics + near misses ────────────────────────────────────────────

def test_join_statistics_counts_merges_by_type():
    financial, clinical = _tiny_graphs()
    stats = join_statistics(financial, clinical)
    assert stats.merges_by_type.get("COMMERCIAL_OFFERING") == 1
    assert "paxlovid" in stats.merged_surfaces["COMMERCIAL_OFFERING"]
    assert stats.total_merges == 1


def test_near_misses_flags_brand_variants():
    financial = Graph("financial", entities=[
        {"text": "paxlovid", "entity_type": "COMMERCIAL_OFFERING"},
        {"text": "xeljanz", "entity_type": "COMMERCIAL_OFFERING"},
    ])
    clinical = Graph("clinical",
        entities=[{"text": "Tofacitinib 5 mg [Xeljanz]", "entity_type": "COMMERCIAL_OFFERING"}],
        relationships=[{"subject": "Tofacitinib 5 mg [Xeljanz]", "predicate": "treats",
                        "object": "Dermatomyositis"}],
    )
    misses = _near_misses(financial, clinical)
    assert any(m.candidate_left_surface == "xeljanz" for m in misses)


def test_near_misses_skips_exact_joins_and_short_surfaces():
    financial = Graph("financial",
        entities=[{"text": "paxlovid", "entity_type": "COMMERCIAL_OFFERING"}])
    clinical = Graph("clinical",
        relationships=[
            {"subject": "Paxlovid", "predicate": "treats", "object": "COVID-19"},  # exact -> not a miss
            {"subject": "ai", "predicate": "treats", "object": "X"},               # too short -> skipped
        ],
        entities=[{"text": "Paxlovid", "entity_type": "COMMERCIAL_OFFERING"}],
    )
    misses = _near_misses(financial, clinical)
    assert misses == []


# ── integration: real financial fixture + MVP-collapsed clinical gold ─────────

@pytest.mark.skipif(not FIN_FIXTURE.exists(), reason="optional reference graph fixture (tests/fixtures/world_graph_reference/) is not present")
@pytest.mark.skipif(not list(CORPUS.glob("*.gold.json")), reason="optional clinical fixture set (tests/fixtures/clinical/) is not present")
def test_integration_real_fixture_yields_paxlovid_path():
    financial = Graph.from_dict(json.loads(FIN_FIXTURE.read_text()), "financial")
    ents, rels, seen = [], [], set()
    for gp in sorted(glob.glob(str(CORPUS / "*.gold.json"))):
        for t in json.loads(Path(gp).read_text())["mvp_collapsed_triples"]:
            rels.append({"subject": t["subject_text"], "predicate": t["predicate"],
                         "object": t["object_text"]})
            for txt, ty in [(t["subject_text"], t["subject_type"]),
                            (t["object_text"], t["object_type"])]:
                if (ty, txt.lower()) not in seen:
                    seen.add((ty, txt.lower()))
                    ents.append({"text": txt, "entity_type": ty})
    clinical = Graph("clinical", entities=ents, relationships=rels)

    paths = _stitch(financial, clinical)
    rendered = {p.render() for p in paths}
    assert any("paxlovid" in r and "offers" in r and "treats" in r for r in rendered)
    # The reference join image (object hop: paxlovid -> covid-19 variant).
    assert any(r.startswith("pfizer inc —offers→ paxlovid —treats→ covid") for r in rendered)
