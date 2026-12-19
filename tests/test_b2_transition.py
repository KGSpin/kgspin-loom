"""Gated-transition + provenance-validation unit tests (no DB).

Proves that status transitions are constructor-enforced (illegal transitions
and unaccompanied corroborations raise), and provenance is VALIDATED against the
known-bundle registry — unhashed / unknown / mismatched / incomplete triples are
refused fail-closed (no spoofing).
"""

from __future__ import annotations

import pytest

from kgspin_loom.gate import (
    AUTHORITATIVE,
    CORROBORATED,
    UNCORROBORATED,
    BundleRecord,
    BundleRegistry,
    EdgeTransition,
    ProvenanceValidationError,
    TransitionError,
    bundle_content_hash,
    validate_provenance,
    validated_transition,
)
from kgspin_loom.ingest.batch_runner import Provenance

GOOD_HASH = bundle_content_hash("b-good")
REGISTRY = BundleRegistry.from_records([BundleRecord("b-good", GOOD_HASH)])
GOOD_PROV = Provenance(code_sha="sha1", bundle_version="b-good", pipeline_version="pv1")


# ── constructor-enforced transitions ──────────────────────────────────────────
def test_corroboration_requires_evidence():
    with pytest.raises(TransitionError, match="evidence"):
        EdgeTransition(rel_id="r1", from_status=UNCORROBORATED, to_status=CORROBORATED,
                       provenance=GOOD_PROV, evidence=())


def test_legal_corroboration_constructs():
    t = EdgeTransition(rel_id="r1", from_status=UNCORROBORATED, to_status=CORROBORATED,
                       provenance=GOOD_PROV, evidence=("company_master:1",))
    assert t.is_advance and t.is_corroboration


def test_illegal_transition_from_authoritative_rejected():
    with pytest.raises(TransitionError, match="illegal"):
        EdgeTransition(rel_id="r1", from_status=AUTHORITATIVE, to_status=CORROBORATED,
                       provenance=GOOD_PROV, evidence=("m:1",))


def test_noop_same_status_is_allowed_and_not_advance():
    t = EdgeTransition(rel_id="r1", from_status=CORROBORATED, to_status=CORROBORATED,
                       provenance=GOOD_PROV)
    assert not t.is_advance and not t.is_corroboration


def test_incomplete_triple_on_corroboration_rejected():
    bad = Provenance(code_sha="", bundle_version="b-good", pipeline_version="pv")
    with pytest.raises(TransitionError, match="provenance"):
        EdgeTransition(rel_id="r1", from_status=UNCORROBORATED, to_status=CORROBORATED,
                       provenance=bad, evidence=("m:1",))


# ── provenance validation against the registry (fail-closed) ──────────────────
def test_validate_provenance_accepts_known_bundle_and_hash():
    rec = validate_provenance(GOOD_PROV, REGISTRY, claimed_content_hash=GOOD_HASH)
    assert rec.bundle_version == "b-good"


def test_validate_provenance_rejects_unhashed():
    prov = Provenance("sha", "@unhashed", "pv")
    with pytest.raises(ProvenanceValidationError) as ei:
        validate_provenance(prov, REGISTRY)
    assert ei.value.code == "PROVENANCE_UNHASHED"


def test_validate_provenance_rejects_unknown_bundle():
    prov = Provenance("sha", "forged-bundle-v9", "pv")
    with pytest.raises(ProvenanceValidationError) as ei:
        validate_provenance(prov, REGISTRY)
    assert ei.value.code == "PROVENANCE_NOT_FOUND"


def test_validate_provenance_rejects_hash_mismatch():
    with pytest.raises(ProvenanceValidationError) as ei:
        validate_provenance(GOOD_PROV, REGISTRY, claimed_content_hash="deadbeef")
    assert ei.value.code == "PROVENANCE_HASH_MISMATCH"


def test_validate_provenance_rejects_a_missing_hash():
    """Fail-closed: a known bundle name with no content hash is not approved on its name alone."""
    for missing in (None, ""):
        with pytest.raises(ProvenanceValidationError) as ei:
            validate_provenance(GOOD_PROV, REGISTRY, claimed_content_hash=missing)
        assert ei.value.code == "PROVENANCE_HASH_MISSING"


def test_validate_provenance_rejects_incomplete_triple():
    prov = Provenance("", "b-good", "pv")
    with pytest.raises(ProvenanceValidationError) as ei:
        validate_provenance(prov, REGISTRY)
    assert ei.value.code == "PROVENANCE_INCOMPLETE"


def test_error_message_carries_no_raw_pii():
    """SEC-03: refusal messages reference bundle ids/hashes, never raw payload."""
    prov = Provenance("sha", "forged-bundle-v9", "pv")
    try:
        validate_provenance(prov, REGISTRY)
    except ProvenanceValidationError as exc:
        msg = str(exc)
        assert "forged-bundle-v9" in msg and "NVIDIA" not in msg


# ── validated_transition: the gated wrapper ───────────────────────────────────
def test_validated_transition_passes_good_advance():
    t = EdgeTransition(rel_id="r1", from_status=UNCORROBORATED, to_status=CORROBORATED,
                       provenance=GOOD_PROV, evidence=("m:1",))
    vt = validated_transition(t, REGISTRY, claimed_content_hash=GOOD_HASH)
    assert vt.bundle.bundle_version == "b-good"


def test_validated_transition_fails_closed_on_spoof():
    spoof = Provenance("sha", "forged", "pv")
    t = EdgeTransition(rel_id="r1", from_status=UNCORROBORATED, to_status=CORROBORATED,
                       provenance=spoof, evidence=("m:1",))
    with pytest.raises(ProvenanceValidationError):
        validated_transition(t, REGISTRY)


def test_validated_transition_noop_skips_registry():
    """A same-status no-op needs no provenance validation (no advance to gate)."""
    t = EdgeTransition(rel_id="r1", from_status=CORROBORATED, to_status=CORROBORATED,
                       provenance=Provenance("", "", ""))
    vt = validated_transition(t, REGISTRY)   # must not raise
    assert vt.transition.is_advance is False
