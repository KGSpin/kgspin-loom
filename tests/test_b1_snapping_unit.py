"""B1 snapping unit tests (no DB) — matchers, models, engine, dry-run gate, audit.

Runs entirely offline over the DISJOINT synthetic fixtures + controlled pairs.
Proves the conservative-exact-first contract: exact identity-key
snaps + inherited VARIANT, structural generic-term rejection, the non-laundering
invariant, opt-in/bounded/calibrated fuzzy, and the propose/measure write-block.
"""

from __future__ import annotations

import json
from pathlib import Path

import pathlib

import pytest

from kgspin_loom.snapping import normalize as loom_normalize

from kgspin_loom.snapping import (
    AuditResult,
    ExactMatcher,
    FuzzyMatcher,
    InMemoryCandidateProvider,
    LiveGraphWriteBlocked,
    MasterCandidate,
    ReadOnlyGuardClient,
    Resolution,
    SnapConfig,
    SnappingEngine,
    calibrate,
    dry_run,
    jaro_winkler,
    levenshtein,
    load_fixture_masters,
    most_frequent_surfaces,
    precision_from_audit,
    recall_readout,
    sample_for_audit,
    wilson_interval,
)
from kgspin_loom.snapping import type_policy
from kgspin_loom.snapping.normalize import normalize_for_match

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "synthetic_master_data.json"
# The disjoint synthetic masters mix company / clinical / private-company master types, so these
# tests depend on the surface-type↔master-type SEPARATION (a COMPANY surface must not
# fuzzy-collide with a clinical_master that shares a token). That separation is DOMAIN
# knowledge — loom ships none of it; default_policy() is the
# empty/permissive policy. So, like the real caller, inject the domain policy via the
# $LOOM_TYPE_COMPAT_CONFIG override pointed at the test fixture.
_TYPE_COMPAT_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "type_compatibility.fixture.yaml"
)


@pytest.fixture(autouse=True)
def _inject_type_compat_policy(monkeypatch):
    monkeypatch.setenv(type_policy._ENV_OVERRIDE, str(_TYPE_COMPAT_FIXTURE))
    type_policy._load_cached.cache_clear()
    yield
    type_policy._load_cached.cache_clear()


@pytest.fixture
def masters():
    return load_fixture_masters(FIXTURE)


@pytest.fixture
def surfaces():
    return json.loads(FIXTURE.read_text())["surfaces"]


@pytest.fixture
def engine(masters):
    return SnappingEngine(InMemoryCandidateProvider(masters))


# ── normalization (conservative) ──────────────────────────────────────────────
@pytest.mark.parametrize("raw,expected", [
    ("Zephyr Dynamics, Inc.", "zephyr dynamics"),
    ("Zephyr Dynamics Inc.", "zephyr dynamics"),
    ("ACME  &  CO", "acme and"),          # & → and, then 'co' suffix peeled
    ("Nimbus Compute", "nimbus compute"),
    ("Inc", "inc"),                        # never emptied to nothing
    ("ZPHR", "zphr"),
])
def test_normalize_for_match(raw, expected):
    assert normalize_for_match(raw) == expected


# ── EXACT matcher (the default, structural false-bridge elimination) ──────────
def test_exact_strict_ticker_snaps(masters):
    m = ExactMatcher()
    out = m.match("ZPHR", [c for c in masters if c.master_type == "company_master"])
    assert out.matched and out.snap_method == "exact:ticker" and out.confidence == 1.0


def test_exact_normalized_name_snaps(masters):
    m = ExactMatcher()
    zephyr = [c for c in masters if c.canonical_id == "company_master:0009990001"]
    out = m.match("Zephyr Dynamics, Inc.", zephyr)
    assert out.matched and out.snap_method == "exact:name" and out.confidence == 0.95


def test_exact_generic_seen_but_rejected():
    """A generic surface that IS retrieved (attribute value) is ACTIVELY rejected."""
    cand = MasterCandidate(
        canonical_id="unicorn_master:x", master_type="unicorn_master",
        canonical_surface="Vertex Analytics",
        exact_keys=[("Vertex Analytics", "name")],
        search_terms=["Vertex Analytics", "analytics"],
    )
    out = ExactMatcher().match("analytics", [cand])
    assert not out.matched and out.reason == "seen_but_no_identity_match"


def test_exact_ambiguous_collision_rejects():
    """An identity key shared by two distinct masters → no snap (toxic collision)."""
    a = MasterCandidate("m:a", "company_master", "A", exact_keys=[("DUP", "ticker")])
    b = MasterCandidate("m:b", "company_master", "B", exact_keys=[("DUP", "ticker")])
    out = ExactMatcher().match("DUP", [a, b])
    assert not out.matched and out.reason == "ambiguous_identity_collision"


def test_exact_too_short_rejected():
    cand = MasterCandidate("m:a", "company_master", "X", exact_keys=[("X", "ticker")])
    assert not ExactMatcher().match("X", [cand]).matched


# ── deterministic fuzzy metrics + calibration ────────────────────────────────
@pytest.mark.parametrize("a,b,d", [
    ("zephyr dynamics", "zephyr dynmaics", 2),
    ("abc", "abc", 0),
    ("kitten", "sitting", 3),
    ("", "abc", 3),
])
def test_levenshtein(a, b, d):
    assert levenshtein(a, b) == d


def test_jaro_winkler_bounds_and_prefix():
    assert jaro_winkler("abc", "abc") == 1.0
    assert 0.0 <= jaro_winkler("abc", "xyz") < 0.6
    # common-prefix boost: shared prefix scores higher than a mid-word diff
    assert jaro_winkler("martha", "marhta") > 0.95


def test_calibration_set_is_separable():
    cal = calibrate()
    # TP min must clear negative max — thresholds are data-justified, not intuition
    assert cal["separable"] is True
    assert cal["true_positive"]["jw_min"] > cal["negative"]["jw_max"]
    assert SnapConfig().fuzzy_min_jaro_winkler <= cal["true_positive"]["jw_min"]


def test_fuzzy_bounded_and_collision_capped():
    cfg = SnapConfig(enable_fuzzy=True)
    fm = FuzzyMatcher(cfg)
    real = MasterCandidate("c:1", "company_master", "Zephyr Dynamics Inc.",
                           exact_keys=[("Zephyr Dynamics Inc.", "name")])
    out = fm.match("Zephyr Dynmaics", [real])
    assert out.matched and out.snap_method == "fuzzy:name"
    assert out.confidence <= cfg.fuzzy_max_confidence  # bounded below exact
    # two distinct masters within bound → collision cap rejects
    a = MasterCandidate("c:a", "company_master", "Acme Robotics",
                        exact_keys=[("Acme Robotics", "name")])
    b = MasterCandidate("c:b", "company_master", "Acme Robotcs Co",
                        exact_keys=[("Acme Robotcs", "name")])
    assert not fm.match("Acme Robotcs", [a, b]).matched


# ── engine: conservative-exact-first default; fuzzy opt-in ────────────────────
def test_engine_default_is_exact_only(masters):
    eng = SnappingEngine(InMemoryCandidateProvider(masters))
    assert eng.fuzzy is None  # fuzzy not even constructed by default
    typo = eng.propose("Zephyr Dynmaics", surface_type="COMPANY")
    assert not typo.snapped  # conservative: a typo does NOT snap under EXACT default


def test_engine_fuzzy_optin_snaps_typo(masters):
    eng = SnappingEngine(InMemoryCandidateProvider(masters), config=SnapConfig(enable_fuzzy=True))
    typo = eng.propose("Zephyr Dynmaics", surface_type="COMPANY")
    assert typo.snapped and typo.snap_method == "fuzzy:name"
    assert typo.canonical_id == "company_master:0009990001"


def test_engine_inherits_variant_without_laundering(masters):
    """A snapped unverified private-company master entry inherits canonical_id+VARIANT, status STAYS unverified."""
    eng = SnappingEngine(InMemoryCandidateProvider(masters))
    r = eng.propose("Nimbus Compute", surface_type="COMPANY",
                    original_corroboration_status="uncorroborated")
    assert r.snapped and r.canonical_id == "unicorn_master:COMPANY|nimbus compute"
    assert r.inherited_variant.get("industry") == "AI Infrastructure"   # authoritative VARIANT flowed
    assert r.corroboration_status == "uncorroborated"                         # NOT laundered to corroborated/verified
    assert r.original_corroboration_status == "uncorroborated"


# ── fixture-driven structural integrity (every expected outcome) ──────────────
def test_fixture_all_outcomes(engine, surfaces):
    for spec in surfaces:
        r = engine.propose(spec["surface"], surface_type=spec["surface_type"],
                            original_corroboration_status=spec["corroboration_status"])
        assert r.snapped == (spec["expect"] == "snap"), f"{spec['surface']}: {r.reason}"
        if r.snapped:
            assert r.canonical_id == spec["expect_canonical_id"]
            assert r.snap_method == spec["expect_method"]
        else:
            assert r.canonical_id is None


def test_generic_terms_structurally_fail(engine):
    for generic in ["analytics", "Analytics", "platform", "AI/ML", "COMPLETED"]:
        r = engine.propose(generic, surface_type="COMMERCIAL_OFFERING")
        assert r.canonical_id is None, f"{generic} false-bridged"


def test_top_frequent_non_identity_surfaces_zero_snap(masters, engine):
    """Frequent NON-identity surfaces (generic attrs) must zero-snap."""
    identity = {normalize_for_match(t) for m in masters for t, _ in m.exact_keys}
    top = most_frequent_surfaces(masters, n=100)
    generic_frequent = [t for t, _ in top if normalize_for_match(t) not in identity]
    assert generic_frequent  # the fixture seeds shared generic attrs
    for t in generic_frequent:
        assert engine.propose(t, surface_type="").canonical_id is None, f"{t} bridged"


# ── non-laundering invariant enforced by the model constructor ────────────────
def test_resolution_blocks_laundering():
    with pytest.raises(ValueError, match="launder"):
        Resolution(surface="x", surface_type="COMPANY",
                   original_corroboration_status="uncorroborated",
                   corroboration_status="authoritative")  # attempt to upgrade → blocked


def test_resolution_defaults_status_to_original():
    r = Resolution(surface="x", surface_type="COMPANY",
                   original_corroboration_status="uncorroborated")
    assert r.corroboration_status == "uncorroborated"


# ── dry-run gate: the live-graph write block (Side-Effect Audit) ──────────────
class _SpyClient:
    """A stand-in LoomClient that records reads and FAILS LOUDLY on any write."""

    def __init__(self):
        self.reads = 0

    def match_master(self, value, *, table, limit=50):
        self.reads += 1
        return []

    def query(self, sql, binds=None):
        self.reads += 1
        return []

    def upsert_entities(self, *a, **k):
        raise AssertionError("engine wrote to the live graph!")


def test_readonly_guard_blocks_writes():
    guard = ReadOnlyGuardClient(_SpyClient())
    with pytest.raises(LiveGraphWriteBlocked):
        guard.upsert_entities([{"x": 1}])
    with pytest.raises(LiveGraphWriteBlocked):
        guard.query("UPDATE entity SET canonical_id = 'x';")
    with pytest.raises(LiveGraphWriteBlocked):
        guard.wipe("entity")
    # reads pass through
    assert guard.match_master("ZPHR", table="company_master") == []
    assert guard.writes_attempted  # the attempts were recorded


def test_engine_never_writes_via_surreal_provider():
    """Side-Effect Audit: a full propose run issues only reads (guard would raise)."""
    from kgspin_loom.snapping import SurrealCandidateProvider
    spy = _SpyClient()
    guard = ReadOnlyGuardClient(spy)
    eng = SnappingEngine(SurrealCandidateProvider(guard))
    eng.propose("ZPHR", surface_type="COMPANY")  # must not raise
    assert spy.reads > 0


# ── ShadowWriter metrics ──────────────────────────────────────────────────────
def test_shadow_writer_metrics(engine, surfaces):
    sink = dry_run(engine, surfaces)
    m = sink.metrics()
    assert m["snapped"] >= 1 and m["rejected"] >= 1
    assert m["rejected_with_candidates_seen"] >= 1  # active rejection, not "never seen"
    assert set(m["by_method"]) <= {"exact:ticker", "exact:cik", "exact:nct", "exact:name"}


def test_shadow_writer_json_roundtrip(engine, surfaces, tmp_path):
    sink = dry_run(engine, surfaces)
    out = sink.write_json(tmp_path / "proposed_snaps.json")
    data = json.loads(out.read_text())
    assert "metrics" in data and "proposed_snaps" in data
    assert len(data["proposed_snaps"]) == len(surfaces)


# ── audit protocol (precision vs source text, 95% CI) ─────────────────────────
def test_wilson_interval_brackets_point_estimate():
    lo, hi = wilson_interval(9, 10)
    assert lo < 0.9 < hi and 0.0 <= lo and hi <= 1.0


def test_precision_excludes_ambiguous_from_denominator():
    rs = [
        Resolution("a", "COMPANY", "uncorroborated", canonical_id="m:1",
                   audit_result=AuditResult.AGREED),
        Resolution("b", "COMPANY", "uncorroborated", canonical_id="m:2",
                   audit_result=AuditResult.AGREED),
        Resolution("c", "COMPANY", "uncorroborated", canonical_id="m:3",
                   audit_result=AuditResult.DISAGREED),
        Resolution("d", "COMPANY", "uncorroborated", canonical_id="m:4",
                   audit_result=AuditResult.AMBIGUOUS),
    ]
    pr = precision_from_audit(rs)
    assert pr.agreed == 2 and pr.disagreed == 1 and pr.ambiguous == 1
    assert pr.precision == round(2 / 3, 4)  # ambiguous excluded
    assert pr.ci_low is not None and pr.ci_high is not None


def test_sample_for_audit_is_reproducible_and_snapped_only(engine, surfaces):
    rs = dry_run(engine, surfaces).proposals
    s1 = sample_for_audit(rs, 3, seed=7)
    s2 = sample_for_audit(rs, 3, seed=7)
    assert [r.surface for r in s1] == [r.surface for r in s2]  # reproducible
    assert all(r.snapped for r in s1)                          # snapped-only


def test_recall_inconclusive_on_sparse_gold():
    sparse = recall_readout("offers", gold_rows=5, recovered=2)
    assert sparse["status"] == "Inconclusive" and sparse["recall"] is None
    dense = recall_readout("offers", gold_rows=100, recovered=80)
    assert dense["status"] == "Reported" and dense["recall"] == 0.8


# Suffix normalization is CALLER-INJECTED: loom's snapping.normalize ships an EMPTY suffix policy, so
# these tests inject the realistic entity-form suffix tiers the way a real
# deployment does — via the $LOOM_NORMALIZATION_POLICY_CONFIG env override
# pointed at the test fixture. Exercising the override doubles as coverage that
# the caller-injection path works.
_NORMALIZATION_FIXTURE = (
    pathlib.Path(__file__).resolve().parents[0] / "fixtures" / "normalization_policy.fixture.json"
)


@pytest.fixture(autouse=True)
def _inject_normalization_policy(monkeypatch):
    monkeypatch.setenv(loom_normalize._ENV_OVERRIDE, str(_NORMALIZATION_FIXTURE))
    loom_normalize._load_cached.cache_clear()
    yield
    loom_normalize._load_cached.cache_clear()
