"""Stage-1 L1 — key-type PRECEDENCE for the winning candidate.

The matcher must label the winning candidate's ``snap_method`` by the STRONGEST
matching key-type across strict ∪ normalized hits (``cik>ticker>nct>strong_alias>name``),
so a registered-name surface tags ``exact:strong_alias`` (STRICT-admissible downstream)
whether it matched RAW or NORMALIZED — including the EDGAR shape where a master's
``legal_name`` is byte-identical to its ``name``. A surface matching
ONLY the common ``name`` key stays ``exact:name`` (homonym safety — never promoted).
The precedence is caller-INJECTED via ``SnapConfig.key_type_precedence`` (registry key-type vocabulary is deployment data,
not a loom constant — these tests inject an example deployment's ordering; loom's own default ranks only strong_alias > name).
This is WITHIN-candidate (same canonical_id) — the cross-master ambiguous-collision guard
and the snap target/confidence-by-tier are unchanged; only the recorded label moves.
"""

from __future__ import annotations

import pathlib

import pytest

from kgspin_loom.snapping import normalize as loom_normalize
from kgspin_loom.snapping.config import DEFAULT_KEY_TYPE_PRECEDENCE, SnapConfig
from kgspin_loom.snapping.matchers.exact import ExactMatcher
from kgspin_loom.snapping.models.resolution import MasterCandidate

# The demo deployment's injected key-type ordering (strongest -> weakest).
INJECTED_PRECEDENCE = ("cik", "ticker", "nct", "strong_alias", "name")


def _matcher() -> ExactMatcher:
    return ExactMatcher(SnapConfig(key_type_precedence=INJECTED_PRECEDENCE))


def _cand(cid: str, keys: list[tuple[str, str]]) -> MasterCandidate:
    return MasterCandidate(
        canonical_id=cid, master_type="company_master",
        canonical_surface=keys[0][0], exact_keys=keys,
    )


# ── the precedence is injected config; loom's default is domain-free ──────────
def test_precedence_is_injected_and_loom_default_is_generic():
    assert DEFAULT_KEY_TYPE_PRECEDENCE == ("strong_alias", "name")
    assert SnapConfig().key_type_precedence == DEFAULT_KEY_TYPE_PRECEDENCE
    assert SnapConfig(key_type_precedence=INJECTED_PRECEDENCE).key_type_precedence == INJECTED_PRECEDENCE


# ── raw-equals-name (EDGAR legal_name == name) promotes to alias ────
def test_raw_equals_name_and_alias_tags_strong_alias_strict():
    """A surface that RAW-equals both ``name`` and ``strong_alias`` (byte-identical
    legal_name — the common EDGAR shape) tags exact:strong_alias at strict confidence,
    NOT the weaker exact:name."""
    cand = _cand(
        "m:globex",
        [("Globex Corporation", "name"), ("Globex Corporation", "strong_alias")],
    )
    out = _matcher().match("Globex Corporation", [cand])
    assert out.matched
    assert out.snap_method == "exact:strong_alias"
    assert out.confidence == 1.0  # raw match → strict tier (unchanged)


# ── normalized-only variant also promotes ─────────────────────────────────────
def test_normalized_only_name_and_alias_tags_strong_alias_normalized():
    """Surface matches name + strong_alias only AFTER normalization (case / legal
    suffix) → exact:strong_alias at the normalized confidence tier (0.95)."""
    cand = _cand(
        "m:acme",
        [("Acme Corporation", "name"), ("Acme Corporation, Inc.", "strong_alias")],
    )
    out = _matcher().match("ACME CORPORATION", [cand])
    assert out.matched
    assert out.snap_method == "exact:strong_alias"
    assert out.confidence == 0.95  # normalized-only → normalized tier (unchanged)


# ── homonym safety: a name-ONLY surface stays BALANCED (never promoted) ───────
def test_name_only_surface_stays_exact_name_strict():
    cand = _cand("m:initech", [("Initech LLC", "name")])
    out = _matcher().match("Initech LLC", [cand])
    assert out.matched and out.snap_method == "exact:name" and out.confidence == 1.0


def test_name_only_surface_stays_exact_name_normalized():
    cand = _cand("m:initech", [("Initech LLC", "name")])
    out = _matcher().match("initech, llc", [cand])
    assert out.matched and out.snap_method == "exact:name" and out.confidence == 0.95


# ── cik / ticker still win the label over a co-matching weaker key ────────────
def test_ticker_wins_over_name_within_candidate():
    cand = _cand("m:zphr", [("ZPHR", "name"), ("ZPHR", "ticker")])
    out = _matcher().match("ZPHR", [cand])
    assert out.matched and out.snap_method == "exact:ticker"


def test_cik_outranks_strong_alias_within_candidate():
    cand = _cand("m:cyb", [("0001234567", "strong_alias"), ("0001234567", "cik")])
    out = _matcher().match("0001234567", [cand])
    assert out.matched and out.snap_method == "exact:cik"


def test_plain_ticker_match_unchanged():
    cand = _cand("m:zphr", [("ZPHR", "ticker")])
    out = _matcher().match("ZPHR", [cand])
    assert out.matched and out.snap_method == "exact:ticker" and out.confidence == 1.0


# ── within-candidate multi-key is NOT a collision (guard keyed on canonical_id) ─
def test_within_candidate_multikey_is_not_ambiguous():
    """One master keyed by the surface under several of its OWN key-types snaps —
    the ambiguous-collision guard counts DISTINCT masters, not keys."""
    cand = _cand(
        "m:one",
        [("Vertex", "name"), ("Vertex", "strong_alias"), ("Vertex", "ticker")],
    )
    out = _matcher().match("Vertex", [cand])
    assert out.matched and out.snap_method == "exact:ticker"


def test_cross_master_ambiguous_collision_still_rejected():
    """Two DISTINCT masters keyed by the same surface → no snap (unchanged by L1)."""
    a = _cand("m:a", [("DUP", "strong_alias"), ("DUP", "name")])
    b = _cand("m:b", [("DUP", "ticker")])
    out = _matcher().match("DUP", [a, b])
    assert not out.matched and out.reason == "ambiguous_identity_collision"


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
