"""Unit tests for the domain-agnostic membership gate.

Axis naming: loom replaced the
industry-classification-specific axis vocabulary with the generic ``class_code``
axis (``class_code`` / ``class_name`` / ``code_ranges`` / ``admitted_classes``).
The deprecated key shims that rename shipped have since been DELETED. The "retired axis vocabulary" block below is
what those shim guards became: it asserts each retired spelling now fails, and
names the canonical key when it does.

The retired spellings appear here as TEST DATA (``tests/`` is an excluded root
of the domain-agnostic audit); they no longer appear in ``src/`` at all.
"""

from __future__ import annotations

import warnings

import pytest

from kgspin_loom.gates import (
    MembershipGate,
    MembershipSpec,
    build_gate_registry,
    gate_for,
)

# Class-code ranges are DATA the caller injects — loom ships no classification
# table. The test owns this fixture, exactly as a world
# definition would carry it in ``membership.code_ranges``. The class NAMES are
# the test's own labels; the gate never branches on them.
CODE_RANGES = {
    "class_a": ("2830", "2839"),
    "class_b": ("3841", "3851"),
    "class_c": ("8000", "8099"),
}


def _gate(*classes):
    return MembershipGate(
        MembershipSpec(admitted_classes=tuple(classes), code_ranges=CODE_RANGES)
    )


def test_classify_is_code_data_derived():
    g = _gate("class_a", "class_b", "class_c")
    assert g.classify("2834") == "class_a"
    assert g.classify("3841") == "class_b"
    assert g.classify("8050") == "class_c"
    assert g.classify("7372") is None  # outside every admitted range


def test_classify_respects_admitted_subset():
    g = _gate("class_a")
    assert g.classify("2834") == "class_a"
    assert g.classify("3841") is None  # class_b not admitted by this world


def test_classify_fails_closed_on_bad_codes():
    g = _gate("class_a")
    assert g.classify(None) is None
    assert g.classify("") is None
    assert g.classify("abc") is None
    assert g.classify("28341") is None  # too long


def test_is_member():
    g = _gate("class_a")
    assert g.is_member("2834") is True
    assert g.is_member("7372") is False


def test_spec_rejects_unknown_class_at_build():
    with pytest.raises(ValueError):
        MembershipSpec(admitted_classes=("not_a_real_class",), code_ranges=CODE_RANGES)


def test_spec_requires_injected_code_ranges():
    """No classification table ships in loom: a world definition that omits the
    ranges fails closed."""
    with pytest.raises(ValueError):
        MembershipSpec.from_world_definition({"membership": {"admitted_classes": ["class_a"]}})


def test_decide_lake_first():
    g = _gate("class_a")
    d = g.decide(
        "pfe",
        lake_lookup=lambda t: {"class_code": "2834", "span_id": "s1", "doc_id": "d1"},
        class_code_fallback=lambda t: None,
    )
    assert d.member is True
    assert d.class_name == "class_a"
    assert d.class_code == "2834"
    assert d.in_lake is True
    assert "s1" in d.evidence
    # as_dict payload key: loom's generic default is "member_key"; the deployment's column vocabulary is INJECTED via
    # key_label, never a loom literal.
    default_payload = d.as_dict("PFE")
    assert default_payload["member_key"] == "PFE"
    assert default_payload["class_code"] == "2834"
    assert default_payload["class_name"] == "class_a"
    injected_payload = d.as_dict("PFE", key_label="member_id")
    assert injected_payload["member_id"] == "PFE"
    assert "member_key" not in injected_payload


def test_decide_reads_the_injected_code_field():
    """Which lake column carries the code is data, not a loom literal."""
    g = _gate("class_a")
    d = g.decide(
        "pfe",
        lake_lookup=lambda t: {"industry_code": "2834", "span_id": "s1"},
        code_field="industry_code",
    )
    assert d.class_code == "2834"
    assert d.member is True
    assert "industry_code=2834" in d.evidence


def test_decide_falls_back_when_lake_empty():
    g = _gate("class_a")
    d = g.decide(
        "new",
        lake_lookup=lambda t: None,
        class_code_fallback=lambda t: "2834",
    )
    assert d.member is True
    assert d.in_lake is False
    assert "fallback" in d.evidence


def test_decide_fails_closed_on_unknown_code():
    g = _gate("class_a")
    d = g.decide("x", lake_lookup=lambda t: None, class_code_fallback=lambda t: None)
    assert d.member is False
    assert d.class_name is None
    assert "fails closed" in d.reason


def test_registry_branches_natively_on_missing_domain():
    """Unknown / roadmap worlds resolve to None via .get — no string branch."""
    registry_data = {
        "worlds": {
            "left": {"membership": {"admitted_classes": ["class_a", "class_b", "class_c"]}},
            "roadmap-world": {"roadmap": True},
        }
    }
    gates = build_gate_registry(registry_data, code_ranges=CODE_RANGES)
    assert set(gates) == {"left"}  # roadmap world skipped
    assert gate_for(gates, "left") is not None
    assert gate_for(gates, "roadmap-world") is None  # fail-closed
    assert gate_for(gates, "does-not-exist") is None


def test_spec_from_world_definition():
    # ranges travel on the world definition as data (membership.code_ranges)
    world_def = {"membership": {"admitted_classes": ["class_a"], "code_ranges": CODE_RANGES}}
    spec = MembershipSpec.from_world_definition(world_def)
    assert spec.admitted_classes == ("class_a",)
    assert spec.code_ranges["class_a"] == CODE_RANGES["class_a"]


# --------------------------------------------------------------------------
# retired axis vocabulary — removed, and loud about it
# --------------------------------------------------------------------------

def _warned(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(*args, **kwargs)
    return result, [str(w.message) for w in caught
                    if issubclass(w.category, DeprecationWarning)]


def test_a_world_definition_on_the_retired_axis_keys_fails_closed_and_loud():
    """The pre-rename membership block no longer builds a spec — it raises.

    The error names ``membership.code_ranges``, which is the actionable half:
    a world definition still on the retired keys carries no range table under
    any name loom reads, and a gate built without one would admit nothing while
    looking healthy.
    """
    world_def = {"membership": {"sic_classes": ["class_a"], "sic_ranges": CODE_RANGES}}
    with pytest.raises(ValueError) as err:
        MembershipSpec.from_world_definition(world_def)
    assert "code_ranges" in str(err.value)


def test_the_retired_range_kwarg_raises_naming_the_canonical_one():
    with pytest.raises(TypeError) as err:
        MembershipSpec.from_world_definition(
            {"membership": {"admitted_classes": ["class_a"]}}, sic_ranges=CODE_RANGES
        )
    message = str(err.value)
    assert "sic_ranges" in message and "code_ranges" in message
    assert "the pre-rename spellings were removed" in message


def test_build_gate_registry_refuses_the_retired_range_kwarg():
    with pytest.raises(TypeError) as err:
        build_gate_registry({"worlds": {}}, sic_ranges=CODE_RANGES)
    assert "code_ranges" in str(err.value)


def test_build_gate_registry_raises_on_a_membership_block_with_no_admitted_classes():
    """A misconfigured world must not silently vanish from the registry.

    Dropping it would make a bad world definition indistinguishable from a
    roadmap-only one at ``gate_for`` time — both return ``None``.
    """
    registry_data = {"worlds": {"w1": {"membership": {"sic_classes": ["class_a"]}}}}
    with pytest.raises(ValueError) as err:
        build_gate_registry(registry_data, code_ranges=CODE_RANGES)
    message = str(err.value)
    assert "admitted_classes" in message and "w1" in message


def test_a_world_with_no_membership_block_is_still_skipped_silently():
    """Only a DECLARED-but-broken membership block raises; absent stays a skip."""
    registry_data = {"worlds": {"w1": {}, "w2": {"roadmap": True}}}
    assert build_gate_registry(registry_data, code_ranges=CODE_RANGES) == {}


@pytest.mark.parametrize("retired,canonical", [
    ("sic", "class_code"),
    ("sic_class", "class_name"),
])
def test_retired_decision_attributes_raise_naming_the_canonical_field(retired, canonical):
    g = _gate("class_a")
    d = g.decide("pfe", lake_lookup=lambda t: {"class_code": "2834"})
    with pytest.raises(AttributeError) as err:
        getattr(d, retired)
    message = str(err.value)
    assert retired in message and canonical in message


def test_a_lake_row_on_the_retired_code_column_fails_CLOSED():
    """The pre-rename column is no longer read as a fallback.

    Fail-closed is the gate's documented contract for an unknown code, so the
    outcome is a refusal to spend — never a wrong admission. A deployment whose
    lake column differs injects it via ``membership.code_field``.
    """
    g = _gate("class_a")
    d, messages = _warned(
        g.decide, "pfe", lake_lookup=lambda t: {"sic": "2834", "span_id": "s1"},
    )
    assert d.class_code == ""
    assert d.member is False
    assert messages == []
    # ... and the injected column name is how a deployment makes it resolve
    d2 = g.decide("pfe", lake_lookup=lambda t: {"sic": "2834", "span_id": "s1"},
                  code_field="sic")
    assert d2.class_code == "2834" and d2.member is True


def test_retired_fallback_kwarg_raises_naming_the_canonical_one():
    g = _gate("class_a")
    with pytest.raises(TypeError) as err:
        g.decide("new", lake_lookup=lambda t: None, sic_fallback=lambda t: "2834")
    message = str(err.value)
    assert "sic_fallback" in message and "class_code_fallback" in message


def test_the_config_alias_table_is_gone():
    """Exit criterion: no rename table survives in the gate module."""
    from kgspin_loom.gates import membership_gate

    assert not hasattr(membership_gate, "MEMBERSHIP_CONFIG_ALIASES")
    assert not hasattr(membership_gate, "normalize_membership_config")
