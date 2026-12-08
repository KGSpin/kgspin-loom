"""Read-time snapping — unit tests (no store).

Covers the pure pieces of the read-time snap-over-the-port path: the
``Entity → MasterCandidate`` mapping, the AXIS-B trust positive allowlist,
the read-time :class:`BridgedEntityView` (reversible, snap_method
carried, per-field authority), and the dry-run blast-radius + stratified precision
audit.
"""

from __future__ import annotations

from kgspin_interface.graph_store import Alias, Entity

from kgspin_loom.snapping import (
    AuditResult,
    Resolution,
    TrustPolicy,
    authority_of,
    blast_radius,
    bridge_resolution,
    entity_to_master_candidate,
    index_masters,
    render_inherited_fields,
    stratified_precision,
)
from kgspin_loom.snapping.bridged_view import BridgedEntityView

# The deployment's alias-kind vocabulary — DOMAIN data the test injects.
# Loom's default ALIAS_KIND_TO_KEY_TYPE ships only the generic
# legal_name/strong_alias kinds; registry-grade kinds (ticker/cik/nct) live here.
ALIAS_MAP = {
    "ticker": "ticker",
    "cik": "cik",
    "nct_id": "nct",
    "nct": "nct",
    "legal_name": "strong_alias",
    "strong_alias": "strong_alias",
}

# The deployment's authoritative birth-labels — DOMAIN data the test injects.
# Loom's default TrustPolicy allowlist is EMPTY (no authority named in loom).
EDGAR_TRUST = TrustPolicy(authoritative_methods=frozenset({"edgar"}))


def _master_entity(**kw) -> Entity:
    base = dict(entity_type="COMPANY", master_type="company_master")
    base.update(kw)
    return Entity(**base)


# ── Entity → MasterCandidate mapping ──────────────────────────────────────────
def test_entity_to_candidate_kinded_keys_and_softterms():
    e = _master_entity(
        entity_id="company_master:AAPL", name="Apple Inc.",
        extraction_method="edgar",
        alias_entries=(
            Alias(surface="AAPL", kind="ticker"),
            Alias(surface="0000320193", kind="cik"),
            Alias(surface="Apple", kind="aka"),
        ),
        metadata={"sic": "3571"},
    )
    # ticker/cik are the DEPLOYMENT's registry kinds — injected, not loom defaults.
    c = entity_to_master_candidate(e, alias_map=ALIAS_MAP)
    assert c.canonical_id == "company_master:AAPL"
    # name + ticker + cik are EXACT identity keys; aka is a SOFT term (fuzzy-only)
    assert ("Apple Inc.", "name") in c.exact_keys
    assert ("AAPL", "ticker") in c.exact_keys
    assert ("0000320193", "cik") in c.exact_keys
    assert c.soft_terms == ["Apple"]
    assert ("Apple", "name") not in c.exact_keys
    # the birth-label + variant ride along
    assert c.extraction_method == "edgar"
    assert c.variant == {"sic": "3571"}


def test_entity_legal_name_is_strong_alias_exact_key():
    e = _master_entity(
        entity_id="company_master:X", name="Acme",
        alias_entries=(Alias(surface="Acme Corporation", kind="legal_name"),),
    )
    c = entity_to_master_candidate(e)
    assert ("Acme Corporation", "strong_alias") in c.exact_keys


def test_non_master_entity_maps_to_none():
    plain = Entity(entity_id="COMPANY|x", entity_type="COMPANY", name="x")
    assert entity_to_master_candidate(plain) is None


def test_index_masters_skips_non_masters():
    masters = index_masters(
        type("V", (), {"entities": (
            _master_entity(entity_id="company_master:A", name="A"),
            Entity(entity_id="COMPANY|b", entity_type="COMPANY", name="B"),  # not a master
        )})
    )
    assert [m.canonical_id for m in masters] == ["company_master:A"]


# ── AXIS-B trust: corroboration_status primary, extraction_method fallback ────
def test_authority_corroboration_status_is_primary():
    # corroboration_status is consulted FIRST and authoritatively.
    assert authority_of("authoritative") == "fact"
    assert authority_of("corroborated") == "fact"
    assert authority_of("uncorroborated") == "unverified"
    # a present UNCORROBORATED is NEVER overridden by an allowlisted method.
    assert authority_of("uncorroborated", "edgar") == "unverified"


def test_authority_extraction_method_strict_is_none_fallback():
    # only when corroboration_status is None is the birth-label allowlist consulted.
    # The DEFAULT allowlist is EMPTY: loom names no
    # authority, so even an "edgar"-labeled unstamped master is unverified.
    assert authority_of(None, "edgar") == "unverified"
    assert authority_of(None, "llm_derived:gemini") == "unverified"
    assert authority_of(None, None) == "unverified"     # unlabeled → unverified (fail-safe)
    assert authority_of(None, "") == "unverified"
    assert authority_of(None, "some_unknown_method") == "unverified"
    # the deployment INJECTS its registry-grade labels — only then is edgar fact.
    assert authority_of(None, "edgar", policy=EDGAR_TRUST) == "fact"
    assert authority_of(None, "llm_derived:gemini", policy=EDGAR_TRUST) == "unverified"


def test_render_inherited_fields_stamps_every_field():
    # corroboration-primary
    corrob = render_inherited_fields({"sic": "3571", "name": "Apple"}, "authoritative")
    assert all(f.authority == "fact" for f in corrob.values())
    llm = render_inherited_fields({"valuation": "$180B", "status": "active"}, "uncorroborated")
    assert all(f.authority == "unverified" for f in llm.values())
    assert llm["valuation"].value == "$180B"
    # fallback path (no corroboration_status yet → birth-label allowlist).
    # DEFAULT allowlist is empty → an edgar-labeled unstamped master is unverified;
    # only the deployment-injected policy renders it fact.
    edgar_default = render_inherited_fields({"sic": "3571"}, None, "edgar")
    assert all(f.authority == "unverified" for f in edgar_default.values())
    edgar_injected = render_inherited_fields({"sic": "3571"}, None, "edgar", policy=EDGAR_TRUST)
    assert all(f.authority == "fact" for f in edgar_injected.values())


def test_injected_trust_policy_can_widen_allowlist():
    policy = TrustPolicy(authoritative_methods=frozenset({"edgar", "human_annotated"}))
    assert policy.authority_of(None, "human_annotated") == "fact"
    assert policy.authority_of(None, "llm_derived:x") == "unverified"


# ── read-time BridgedEntityView ───────────────────────────────────────────────
def _snapped_resolution(method_label: str, variant: dict, snap_method="exact:name",
                        master_cs=None) -> Resolution:
    return Resolution(
        surface="SpaceX", surface_type="COMPANY",
        original_corroboration_status="uncorroborated",
        canonical_id="unicorn_master:COMPANY|spacex",
        canonical_master_type="unicorn_master",
        canonical_surface="SpaceX",
        snap_method=snap_method, snap_confidence=1.0,
        inherited_variant=variant,
        canonical_extraction_method=method_label,
        canonical_corroboration_status=master_cs,
        reason="exact_identity_match",
    )


def test_bridge_llm_master_renders_unverified_metadata():
    """Surface → UNCORROBORATED private-company master → bridge
    HAPPENS AND the inherited valuation is exposed as `unverified`, never
    authoritative metadata; the snapped surface's IDENTITY is read-time promoted to
    `corroborated` while the metadata stays `unverified`."""
    r = _snapped_resolution("llm_derived:gemini", {"valuation": "$180B", "status": "private"},
                            master_cs="uncorroborated")
    view = bridge_resolution(r)
    assert view.snapped and view.canonical_id == "unicorn_master:COMPANY|spacex"  # identity stitched
    assert view.field("valuation").value == "$180B"          # exposed
    assert view.field("valuation").authority == "unverified"  # NOT laundered to fact
    assert view.has_unverified_inheritance is True
    # identity read-time promoted on snap; original preserved for reversibility
    assert view.corroboration_status == "corroborated"
    assert view.original_corroboration_status == "uncorroborated"


def test_metadata_trust_keyed_off_master_not_promoted_surface():
    """The laundering-proof MECHANISM. The inherited
    metadata authority is keyed off the MASTER's corroboration_status, NOT the
    snapped surface's promoted identity tier — so forcing the surface tier up does
    not launder the metadata."""
    import dataclasses
    r = _snapped_resolution("llm_derived:gemini", {"valuation": "$180B"}, master_cs="uncorroborated")
    view = bridge_resolution(r)
    assert view.corroboration_status == "corroborated"          # surface promoted
    assert view.field("valuation").authority == "unverified"    # metadata still unverified
    # force the surface tier to AUTHORITATIVE — metadata authority is UNCHANGED,
    # because it is keyed off the master's label, not the surface tier.
    forced = dataclasses.replace(view, corroboration_status="authoritative")
    assert forced.field("valuation").authority == "unverified"


def test_bridge_edgar_master_default_policy_renders_unverified():
    # loom's new no-domain DEFAULT: an "edgar"-labeled
    # master with no corroboration_status renders UNVERIFIED — no authority is
    # named in loom, so the un-injected fallback fails safe.
    r = _snapped_resolution("edgar", {"sic": "3571"}, snap_method="exact:ticker")
    view = bridge_resolution(r)
    assert view.field("sic").authority == "unverified"
    assert view.has_unverified_inheritance is True


def test_bridge_edgar_master_renders_fact_metadata_with_injected_policy():
    # fallback path: master has no corroboration_status yet → the DEPLOYMENT-injected
    # birth-label allowlist (edgar) renders fact.
    r = _snapped_resolution("edgar", {"sic": "3571"}, snap_method="exact:ticker")
    view = bridge_resolution(r, trust_policy=EDGAR_TRUST)
    assert view.field("sic").authority == "fact"
    assert view.has_unverified_inheritance is False
    # snap_method is carried VISIBLY — a ticker bridge is a stronger
    # identity claim than a name bridge, distinguishable on the view.
    assert view.snap_method == "exact:ticker"


def test_bridged_view_is_reversible_preserves_original():
    r = _snapped_resolution("llm_derived:gemini", {"valuation": "$180B"}, master_cs="uncorroborated")
    view = bridge_resolution(r)
    restored = view.restore()
    assert restored.snapped is False and restored.canonical_id is None
    assert restored.inherited_fields == {}
    # restore PRESERVES the original pre-snap tier, undoing the promotion
    assert restored.corroboration_status == "uncorroborated"


def test_no_snap_resolution_renders_no_snap_view():
    r = Resolution(surface="analytics", surface_type="", original_corroboration_status="uncorroborated",
                   reason="seen_but_no_identity_match")
    view = bridge_resolution(r)
    assert isinstance(view, BridgedEntityView)
    assert view.snapped is False and view.canonical_id is None
    assert view.corroboration_status == "uncorroborated"  # no promotion without a snap


# ── dry-run blast-radius + stratified precision ───────────────────────────────
def test_blast_radius_counts():
    rs = [
        Resolution("AAPL", "COMPANY", "uncorroborated", canonical_id="m:1",
                   snap_method="exact:ticker", reason="exact_identity_match"),
        Resolution("SpaceX", "COMPANY", "uncorroborated", canonical_id="m:2",
                   snap_method="exact:name", reason="exact_identity_match"),
        Resolution("DUP", "COMPANY", "uncorroborated", reason="ambiguous_identity_collision",
                   candidates_seen=2),
        Resolution("zzz", "COMPANY", "uncorroborated", reason="no_candidates"),
    ]
    br = blast_radius(rs)
    assert br["candidates"] == 4
    assert br["snaps"] == 2
    assert br["ambiguous"] == 1
    assert br["no_snap"] == 1
    assert br["by_method"] == {"exact:ticker": 1, "exact:name": 1}


def test_stratified_precision_per_method_with_ci():
    audited = [
        Resolution("AAPL", "COMPANY", "uncorroborated", canonical_id="m:1",
                   snap_method="exact:ticker", audit_result=AuditResult.AGREED),
        Resolution("MSFT", "COMPANY", "uncorroborated", canonical_id="m:2",
                   snap_method="exact:ticker", audit_result=AuditResult.AGREED),
        Resolution("Acme", "COMPANY", "uncorroborated", canonical_id="m:3",
                   snap_method="exact:name", audit_result=AuditResult.AGREED),
        Resolution("Acme2", "COMPANY", "uncorroborated", canonical_id="m:4",
                   snap_method="exact:name", audit_result=AuditResult.DISAGREED),
    ]
    strat = stratified_precision(audited)
    assert set(strat) == {"exact:ticker", "exact:name"}
    assert strat["exact:ticker"].precision == 1.0
    assert strat["exact:name"].precision == 0.5          # the name-stratum tripwire signal
    # each stratum reports its own n + a 95% CI
    assert strat["exact:name"].n_audited == 2
    assert strat["exact:name"].ci_low is not None and strat["exact:name"].ci_high is not None
