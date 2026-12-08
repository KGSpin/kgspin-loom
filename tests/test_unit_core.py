"""Pure unit tests (no DB): temporal, flatten contract, caps, scorer, span-NLP
metadata, retrieval profiles + legacy BM25.

The world-definition registry + SIC-family table are DOMAIN DATA and were
relocated OUT of loom (they belong to the calling application); their tests
moved with them. Loom's
domain-agnostic membership gate is covered by ``test_membership_gate.py``.
"""

from __future__ import annotations

from datetime import timezone

import pytest

from kgspin_loom.schemas.contracts import flatten_search_terms
from kgspin_loom.temporal import parse_iso_utc
from kgspin_loom.build.caps import resolve_caps
from kgspin_loom.build.world_graph import World, assemble_world, serialize_world
from kgspin_loom.build.scorer import investigation_candidates, SCORER_SIGNAL_WEIGHTS
from kgspin_loom.text.spans import span_nlp_metadata


# ── temporal (strict ISO-8601, null-on-failure, never guessed) ───────────────

def test_temporal_parses_iso_variants_tz_aware():
    assert parse_iso_utc("2024-02-22").tzinfo == timezone.utc
    assert parse_iso_utc("2024-02-22T16:30:18.000Z").hour == 16
    assert parse_iso_utc("2022-01").month == 1   # year-month
    assert parse_iso_utc("2022").year == 2022


def test_temporal_unparseable_is_null_not_guessed():
    assert parse_iso_utc("Q3 2024") is None
    assert parse_iso_utc("sometime in 2024") is None
    assert parse_iso_utc("") is None
    assert parse_iso_utc(None) is None


# ── flatten contract (exact-match on any VARIANT value) ──────────────────────

def test_flatten_search_terms_recurses_values_and_dedupes():
    md = {"ticker": "PFE", "filing": {"form": "10-K", "filingDate": "2024-02-22"},
          "exchanges": ["NYSE", "NASDAQ"], "ticker_dup": "PFE"}
    terms = flatten_search_terms(md, extra=["pfizer inc"])
    assert "PFE" in terms and "10-K" in terms and "2024-02-22" in terms
    assert "NYSE" in terms and "NASDAQ" in terms and "pfizer inc" in terms
    assert terms == sorted(terms)               # deterministic
    assert terms.count("PFE") == 1              # deduped


# ── caps ──────────────────────────────────────────────────────────────────────

def test_resolve_caps_payload_wins_and_validates():
    caps = resolve_caps({"hops": 3})
    assert caps["hops"] == 3 and caps["max_agent_steps"] == 16
    with pytest.raises(ValueError):
        resolve_caps({"unknown_cap": 1})
    with pytest.raises(ValueError):
        resolve_caps({"hops": -1})
    with pytest.raises(ValueError):
        resolve_caps({"hops": True})           # bool is not a valid int cap


# ── scorer (exact weights, degree is the floor) ──────────────────────────────

def _scorer_world() -> World:
    """A synthetic world: one stochastic-only edge, one corroborated backbone."""
    det = {
        "lens": "financial", "source_id": "det", "partition": "PFE",
        "extraction_class": "deterministic", "extraction_method": "kgen",
        "entities": [{"text": "Pfizer", "entity_type": "COMPANY"},
                     {"text": "Paxlovid", "entity_type": "COMMERCIAL_OFFERING"}],
        "relationships": [{"subject": "Pfizer", "predicate": "offers", "object": "Paxlovid"}],
        "records": [{"subject": "Pfizer", "subject_type": "COMPANY", "predicate": "offers",
                     "object": "Paxlovid", "object_type": "COMMERCIAL_OFFERING", "confidence": None,
                     "doc_id": "PFE 10-K", "doc_path": "", "evidence_text": ""}],
    }
    stoch = {
        "lens": "financial", "source_id": "stoch", "partition": "PFE",
        "extraction_class": "stochastic", "extraction_method": "agentic_flash",
        "entities": [{"text": "Pfizer", "entity_type": "COMPANY"},
                     {"text": "Mystery Drug", "entity_type": "COMMERCIAL_OFFERING"}],
        "relationships": [{"subject": "Pfizer", "predicate": "offers", "object": "Mystery Drug"}],
        "records": [{"subject": "Pfizer", "subject_type": "COMPANY", "predicate": "offers",
                     "object": "Mystery Drug", "object_type": "COMMERCIAL_OFFERING", "confidence": 0.4,
                     "doc_id": "blog", "doc_path": "", "evidence_text": ""}],
    }
    return assemble_world([det, stoch])


def test_scorer_stochastic_only_outranks_corroborated_backbone():
    world = _scorer_world()
    ranked = investigation_candidates(world)
    top = ranked[0]
    # the stochastic-only edge (Pfizer→Mystery Drug) must be the most worthy
    assert "Mystery Drug".lower() in top["to"].lower()
    assert top["signals"]["stochastic_only"] is True
    assert top["score"] >= SCORER_SIGNAL_WEIGHTS["stochastic_only"]
    # the corroborated deterministic backbone edge scores below it
    assert ranked[-1]["score"] < top["score"]


# ── span-NLP metadata (the low-fidelity placeholder seam, relocated to text/) ──
# The listed-entity source→row mappers (company_to_entity_row / study_to_entity_row)
# left the repo with the sources/ package; the generic STORAGE behaviour they fed
# (VARIANT round-trip + dual-temporal hoisting + first-class columns) is covered
# against representative payloads in tests/test_integration_storage.py.

def test_span_nlp_metadata_is_low_fidelity_placeholder():
    md = span_nlp_metadata("Pfizer offers Paxlovid", document_time="2024-02-22")
    assert md["nlp_fidelity"] == "low" and md["extractor"] == "placeholder-span-nlp"
    assert md["surface_tokens"] == ["pfizer", "offers", "paxlovid"]
    assert md["document_time"] == "2024-02-22"        # inherited, not minted


# ── serialize bounds ─────────────────────────────────────────────────────────

def test_serialize_world_is_node_capped():
    world = _scorer_world()
    out = serialize_world(world, hops=2)
    assert out["stats"]["served_nodes"] <= world.caps["max_nodes"]
    assert "cap" in out["stats"]
