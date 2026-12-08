"""Unit tests for the entity-mastering foundation.

Offline (no DB, no LLM): the composite-key primitive, the forensic receipt's
confidence↔context binding, the index-backed dedupe-on-read collapse + audit mode,
the O(1) anti-alias pre-check, and the stratified shadow export.
"""

from __future__ import annotations

import pytest

from kgspin_loom.registries.anti_alias import (
    MANUAL_CORRECTION,
    AntiAliasRegistry,
    anti_alias_pair_key,
)
from kgspin_loom.schemas.export import (
    ShadowExportRecord,
    confidence_stratum,
    stratified_sample,
)
from kgspin_loom.schemas.lineage import (
    CandidateScore,
    LineageReceiptError,
    MergeReceipt,
)
from kgspin_loom.storage.models import (
    CompositeKeyError,
    composite_key,
    parse_composite_key,
)
from kgspin_loom.storage.views import CanonicalIndex


# ── GENERIC composite key (domain-agnostic) ───────────────────────────────────
def test_composite_key_is_generic_parent_child_shape():
    # parent is opaque, child surface normalized, joined by ``::`` — no domain logic.
    assert composite_key("NVDA", "DGX Spark") == "NVDA::dgx spark"
    # a parent that is itself a record id (single colon) round-trips on the last ``::``
    key = composite_key("edgar10q:NVDA", "DGX Spark")
    assert parse_composite_key(key) == ("edgar10q:NVDA", "dgx spark")


def test_composite_key_rejects_empty_halves():
    with pytest.raises(CompositeKeyError):
        composite_key("", "x")
    with pytest.raises(CompositeKeyError):
        composite_key("NVDA", "   ")
    with pytest.raises(CompositeKeyError):
        parse_composite_key("no-separator-here")


def test_composite_key_collapses_raw_casing():
    # two raw casings of the same child collapse to one key (normalize_surface).
    assert composite_key("NVDA", "DGX  Spark") == composite_key("NVDA", "dgx spark")


# ── forensic receipt confidence↔context binding ─────────────────────────────
def test_calibrated_confidence_requires_full_context():
    with pytest.raises(LineageReceiptError):
        MergeReceipt(calibrated_confidence=0.97)  # no model context → meaningless
    with pytest.raises(LineageReceiptError):
        MergeReceipt(calibrated_confidence=0.97, model_id="m", model_hash="h")  # partial


def test_calibrated_confidence_with_full_context_ok():
    r = MergeReceipt(
        calibrated_confidence=0.97,
        model_id="resolver-v2",
        model_hash="sha256:abcd",
        cascade_version="cascade-7",
        calibration_map_id="calib-2026-06",
        candidate_scores=[
            CandidateScore("NVDA", 0.97, tier="learned", chosen=True),
            CandidateScore("NVDQ", 0.41, tier="learned"),
        ],
        rationale="exact ticker + name agreement",
    )
    assert r.chosen_candidate.canonical_id == "NVDA"
    assert MergeReceipt.from_dict(r.to_dict()) == r


def test_deterministic_receipt_needs_no_context():
    # an exact-tier snap (no model) is allowed to omit the context (confidence None).
    r = MergeReceipt.deterministic_exact(rationale="exact ticker match")
    assert r.deterministic and r.calibrated_confidence is None
    assert MergeReceipt.from_dict(r.to_dict()).deterministic


def test_receipt_rejects_out_of_range_confidence():
    with pytest.raises(LineageReceiptError):
        MergeReceipt(
            calibrated_confidence=1.4, model_id="m", model_hash="h",
            cascade_version="c", calibration_map_id="k",
        )


# ── index-backed dedupe-on-read ──────────────────────────────────────────────
def _nvidia_rows():
    """NVDA surfaces that must collapse to ONE node, plus a distinct product that
    must stay split (named signal)."""
    return [
        {"entity_id": "e1", "canonical_key": "COMPANY|nvidia", "entity_type": "COMPANY",
         "canonical_surface": "NVIDIA Corporation", "canonical_id": "NVDA",
         "source_id": "edgar10q:NVDA", "merge_lineage": []},
        {"entity_id": "e2", "canonical_key": "COMPANY|nvidia corp", "entity_type": "COMPANY",
         "canonical_surface": "NVIDIA CORP", "canonical_id": "NVDA",
         "source_id": "technews:nvda", "merge_lineage": ["COMPANY|nvidia corp"]},
        {"entity_id": "e3", "canonical_key": "TICKER|nvda", "entity_type": "TICKER",
         "canonical_surface": "NVDA", "canonical_id": "NVDA",
         "source_id": "edgar10q:NVDA", "merge_lineage": ["TICKER|nvda"]},
        # a DISTINCT product surface — its own canonical node, must NOT collapse onto NVDA
        {"entity_id": "e4", "canonical_key": "PRODUCT|dgx spark", "entity_type": "PRODUCT",
         "canonical_surface": "DGX Spark", "canonical_id": None,
         "source_id": "technews:nvda", "merge_lineage": []},
    ]


def test_collapsed_view_folds_nvda_surfaces_into_one_node():
    idx = CanonicalIndex.from_rows(_nvidia_rows())
    view = idx.resolve_view()
    by_id = {n["canonical_id"]: n for n in view["nodes"]}
    # the three NVDA surfaces collapse to ONE node (canonical_id == NVDA)
    assert "NVDA" in by_id
    nvda = by_id["NVDA"]
    assert nvda["member_count"] == 3
    assert set(nvda["surfaces"]) == {"NVIDIA Corporation", "NVIDIA CORP", "NVDA"}
    # the distinct product stays its own separate node (not folded onto NVDA)
    assert "PRODUCT|dgx spark" in by_id
    assert by_id["PRODUCT|dgx spark"]["member_count"] == 1
    assert view["stats"]["collapsed_count"] == 1  # exactly one node folded ≥2 surfaces


def test_collapsed_label_prefers_master_surface_not_absorbed_alias():
    # even with a folded alias indexed first, the node renders the master surface.
    rows = list(reversed(_nvidia_rows()))
    idx = CanonicalIndex.from_rows(rows)
    nvda = next(n for n in idx.resolve_view()["nodes"] if n["canonical_id"] == "NVDA")
    # representative is the row carrying canonical_id==NVDA with empty merge_lineage
    assert nvda["label"] == "NVIDIA Corporation"
    assert nvda["node_type"] == "COMPANY"


def test_raw_members_audit_mode_is_uncollapsed(_rows=None):
    idx = CanonicalIndex.from_rows(_nvidia_rows())
    # bypass_dedupe → the uncollapsed groups (audit path)
    audit = idx.resolve_view(bypass_dedupe=True)
    assert audit["mode"] == "uncollapsed"
    nvda = next(g for g in audit["groups"] if g["canonical_id"] == "NVDA")
    assert nvda["member_count"] == 3
    # raw_members returns the exact surfaces that were grouped
    members = idx.raw_members("NVDA")
    assert {m["canonical_surface"] for m in members} == {
        "NVIDIA Corporation", "NVIDIA CORP", "NVDA"
    }


def test_alias_to_canonical_is_o1_mapping():
    # The resolution is a pre-built dict lookup, not a scan.
    idx = CanonicalIndex.from_rows(_nvidia_rows())
    assert idx.canonical_for("e2") == "NVDA"
    assert idx.canonical_for("COMPANY|nvidia") == "NVDA"
    assert idx.canonical_for("unknown") is None


def test_view_scoped_to_source_graph_ids():
    idx = CanonicalIndex.from_rows(_nvidia_rows())
    view = idx.resolve_view(source_graph_ids=["edgar10q:NVDA"])
    nvda = next(n for n in view["nodes"] if n["canonical_id"] == "NVDA")
    # only the two edgar surfaces are in scope
    assert nvda["member_count"] == 2
    assert nvda["source_graph_ids"] == ["edgar10q:NVDA"]


# ── anti-alias O(1) pre-check + manual_correction tag ───────────────────────
def test_pair_key_is_order_independent():
    assert anti_alias_pair_key("NVIDIA CORP", "NVIDIA DRIVE") == anti_alias_pair_key(
        "NVIDIA DRIVE", "NVIDIA CORP"
    )


def test_pair_key_rejects_self_pair():
    with pytest.raises(ValueError):
        anti_alias_pair_key("NVDA", "nvda")


def test_anti_alias_blocks_confuser_pair_o1():
    reg = AntiAliasRegistry()
    assert not reg.is_blocked("NVIDIA CORP", "NVIDIA DRIVE")
    row = reg.block("NVIDIA CORP", "NVIDIA DRIVE", reason="confuser")
    assert row["origin"] == MANUAL_CORRECTION
    assert reg.is_blocked("NVIDIA CORP", "NVIDIA DRIVE")
    assert reg.is_blocked("NVIDIA DRIVE", "NVIDIA CORP")  # order-independent
    assert ("NVIDIA CORP", "NVIDIA DRIVE") in reg


def test_anti_alias_cross_domain_collision(nvda=None):
    # A CROSS-DOMAIN confuser (Apple fruit vs Apple tech), not just NVIDIA.
    reg = AntiAliasRegistry()
    reg.block("AAPL", "food:apple", reason="Apple tech ⊥ Apple fruit")
    assert reg.is_blocked("AAPL", "food:apple")
    assert len(reg) == 1


def test_anti_alias_rejects_non_manual_origin():
    reg = AntiAliasRegistry()
    with pytest.raises(ValueError):
        reg.block("a", "b", origin="sampled_negative")


# ── shadow export — raw surface + stratified sampling ─────────────────────────
def test_export_row_requires_raw_surface():
    with pytest.raises(ValueError):
        ShadowExportRecord(
            surface="", master_id="NVDA", calibrated_confidence=None,
            model_id="", model_hash="", cascade_version="", calibration_map_id="",
        )


def test_export_confidence_requires_context():
    with pytest.raises(ValueError):
        ShadowExportRecord(
            surface="NVIDIA", master_id="NVDA", calibrated_confidence=0.8,
            model_id="m", model_hash="", cascade_version="", calibration_map_id="",
        )


def test_confidence_strata():
    assert confidence_stratum(None) == "deterministic"
    assert confidence_stratum(0.95) == "high"
    assert confidence_stratum(0.7) == "mid"
    assert confidence_stratum(0.3) == "low"


def test_stratified_sample_is_not_a_blind_dump():
    # 200 high + 3 mid + 2 low: a blind head-dump would miss the boundary cases;
    # the stratified sample keeps ALL the rare mid/low rows and caps the high mass.
    def rec(conf, i):
        return ShadowExportRecord(
            surface=f"s{i}", master_id="M", calibrated_confidence=conf,
            model_id="m", model_hash="h", cascade_version="c", calibration_map_id="k",
        )
    recs = (
        [rec(0.95, i) for i in range(200)]
        + [rec(0.7, i) for i in range(3)]
        + [rec(0.3, i) for i in range(2)]
    )
    sample = stratified_sample(recs, per_stratum=10)
    strata = [r.stratum for r in sample]
    assert strata.count("high") == 10   # capped
    assert strata.count("mid") == 3     # all rare mid kept
    assert strata.count("low") == 2     # all rare low kept
