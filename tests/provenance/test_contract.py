"""Cross-repo provenance contract unit tests (provenance-contract-20260617).

Covers the leaf contract module that backs the by-id relationship lookup: the
Phase-A projection (``source_span`` offsets-only + ``source_sentence`` +
``source_doc_id``), the grounded/ungrounded ``provenance | null`` envelope, and
the Phase-B value-range validation that guards the reserved fields WHEN populated
without requiring or returning them this phase.
"""

from __future__ import annotations

import pytest

from kgspin_loom.provenance.contract import (
    PROVENANCE_PHASE_A_FIELDS,
    VERIFICATION_STATUS_ENUM,
    is_grounded,
    project_provenance,
    project_source_span,
    validate_provenance,
)

_GROUNDED = {
    "source_span": {"char_start": 120, "char_end": 184},
    "source_sentence": "NVIDIA offers the DGX platform to enterprise customers.",
    "source_doc_id": "edgar:NVDA:10-Q",
}


# ── Phase A projection: the three locked fields, structurally correct ──────────

def test_grounded_row_projects_full_phase_a_block():
    block = project_provenance(dict(_GROUNDED))
    assert set(block) == set(PROVENANCE_PHASE_A_FIELDS)
    assert block["source_span"] == {"char_start": 120, "char_end": 184}
    assert block["source_sentence"].startswith("NVIDIA offers the DGX")
    assert block["source_doc_id"] == "edgar:NVDA:10-Q"


def test_source_span_is_offsets_only():
    """The contract locks source_span to nothing but the two offsets."""
    src = {**_GROUNDED, "source_span": {"char_start": 1, "char_end": 5, "sentence": "leak", "x": 9}}
    block = project_provenance(src)
    assert block["source_span"] == {"char_start": 1, "char_end": 5}  # extras stripped


def test_ungrounded_row_projects_to_null():
    """No source_sentence → an honest null envelope, not a block of nulls."""
    assert project_provenance({"source_doc_id": "d1"}) is None
    assert project_provenance({}) is None
    assert project_provenance(None) is None


def test_span_without_sentence_is_still_ungrounded():
    """A span alone is not renderable evidence — the demo-signal is the sentence."""
    assert project_provenance({"source_span": {"char_start": 0, "char_end": 4}}) is None


def test_is_grounded_predicate():
    assert is_grounded({"source_sentence": "real sentence"}) is True
    assert is_grounded({"source_sentence": "   "}) is False
    assert is_grounded({"source_sentence": None}) is False
    assert is_grounded(None) is False


# ── Phase B fields are never returned, only validated ──────────────────────────

def test_phase_b_fields_not_returned_even_when_present():
    src = {**_GROUNDED, "confidence": 0.83, "verification_status": "VERIFIED_SUPPORTED"}
    block = project_provenance(src)
    assert "confidence" not in block
    assert "verification_status" not in block


def test_valid_phase_b_values_pass():
    validate_provenance({**_GROUNDED, "confidence": 0.0, "verification_status": "UNVERIFIED"})
    validate_provenance({**_GROUNDED, "confidence": 1.0})
    project_provenance({**_GROUNDED, "confidence": 0.5})  # no raise


@pytest.mark.parametrize("bad_conf", [-0.01, 1.01, 2, "high"])
def test_out_of_range_confidence_rejected(bad_conf):
    with pytest.raises(ValueError, match="confidence"):
        project_provenance({**_GROUNDED, "confidence": bad_conf})


def test_unknown_verification_status_rejected():
    with pytest.raises(ValueError, match="verification_status"):
        project_provenance({**_GROUNDED, "verification_status": "PROBABLY_TRUE"})


def test_verification_status_enum_matches_contract():
    assert VERIFICATION_STATUS_ENUM == frozenset(
        {"UNVERIFIED", "VERIFIED_SUPPORTED", "VERIFIED_INCORRECT"}
    )


def test_validate_tolerates_empty():
    validate_provenance(None)
    validate_provenance({})


# ── malformed span rejected at the projection boundary ─────────────────────────

@pytest.mark.parametrize("bad_span", [
    {"char_start": 5, "char_end": 3},      # backwards
    {"char_start": -1, "char_end": 10},    # negative
    {"char_start": 1.5, "char_end": 9},    # non-int
    {"char_start": True, "char_end": 9},   # bool is not an offset
    "120-184",                              # not an object
])
def test_malformed_source_span_rejected(bad_span):
    with pytest.raises(ValueError, match="source_span"):
        project_provenance({**_GROUNDED, "source_span": bad_span})


def test_project_source_span_passthrough_and_null():
    assert project_source_span(None) is None
    assert project_source_span({"char_start": 0, "char_end": 0}) == {"char_start": 0, "char_end": 0}
