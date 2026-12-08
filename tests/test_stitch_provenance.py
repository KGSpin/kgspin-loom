"""Unit tests for join-spec content-hash provenance."""

from __future__ import annotations

from kgspin_interface.join_spec import (
    ComparisonOperator,
    ComparisonPredicate,
    Hop,
    JoinSpec,
    PathDefinition,
    SeedRetrieval,
    StructuralJoin,
    load_join_spec_yaml_text,
)

from kgspin_loom.provenance import (
    are_comparable,
    join_spec_content_hash,
    stitch_provenance,
)


def _spec(value="pharma"):
    return JoinSpec(
        join_spec_version="1.0",
        name="lens",
        seed_retrieval=SeedRetrieval(
            entity_type="COMPANY",
            predicate=ComparisonPredicate(
                field="sic_class", operator=ComparisonOperator.EQ, value=value),
        ),
        structural_join=StructuralJoin(paths=[PathDefinition(hops=[Hop(edge_type="offers")])]),
    )


def test_hash_is_stable():
    assert join_spec_content_hash(_spec()) == join_spec_content_hash(_spec())


def test_hash_differs_on_semantic_change():
    assert join_spec_content_hash(_spec("pharma")) != join_spec_content_hash(_spec("devices"))


def test_hash_is_yaml_whitespace_and_key_order_invariant():
    """The hash is over the canonical AST, not raw YAML bytes.

    Two YAML documents that differ only in key order / whitespace describe the
    SAME lens and MUST hash identically — else comparability gates false-negative.
    """
    yaml_a = """
join_spec_version: "1.0"
name: lens
seed_retrieval:
  entity_type: COMPANY
  predicate:
    op: compare
    field: sic_class
    operator: eq
    value: pharma
structural_join:
  paths:
    - hops:
        - edge_type: offers
"""
    # same spec, keys reordered + extra blank lines/indentation noise
    yaml_b = """

join_spec_version: "1.0"
structural_join:
  paths:
    - hops:
        - edge_type: offers
name: lens
seed_retrieval:
  predicate:
    field: sic_class
    op: compare
    value: pharma
    operator: eq
  entity_type: COMPANY
"""
    spec_a = load_join_spec_yaml_text(yaml_a)
    spec_b = load_join_spec_yaml_text(yaml_b)
    assert join_spec_content_hash(spec_a) == join_spec_content_hash(spec_b)


def test_stitch_provenance_payload():
    prov = stitch_provenance(_spec(), backend="surrealdb", execution_mode="push_down")
    assert prov["join_spec_hash"] == join_spec_content_hash(_spec())
    assert prov["join_spec_hash_algorithm"] == "sha256"
    assert prov["join_spec_version"] == "1.0"
    assert prov["backend"] == "surrealdb"
    assert prov["execution_mode"] == "push_down"


def test_extra_cannot_clobber_reserved_keys():
    prov = stitch_provenance(_spec(), extra={"join_spec_hash": "FAKE", "code_sha": "abc"})
    assert prov["join_spec_hash"] != "FAKE"  # reserved key wins
    assert prov["code_sha"] == "abc"  # additive provenance preserved


def test_comparability_gate():
    a = stitch_provenance(_spec("pharma"))
    a2 = stitch_provenance(_spec("pharma"))
    b = stitch_provenance(_spec("devices"))
    assert are_comparable(a, a2) is True
    assert are_comparable(a, b) is False


def test_comparability_fails_closed_without_hash():
    assert are_comparable({}, {"join_spec_hash": "x"}) is False
    assert are_comparable({"join_spec_hash": "x"}, {}) is False
