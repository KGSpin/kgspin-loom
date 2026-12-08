"""Wire renames — and the REMOVAL of their deprecated alias shims.

Loom renamed the domain-flavored wire
vocabulary to structural generics (``seed`` / ``bridge`` / ``bridge_key`` /
``target`` / ``left_predicate`` / ``right_predicate``) and shipped a deprecated
alias for each. Those aliases have since been deleted.

This file is what the alias round-trip suite became. It asserts two things:

  * the canonical names still round-trip exactly as before — the rename is not
    what changed;
  * every retired spelling now fails **loudly, naming the canonical field**.
    A hard removal whose failure mode is a silently-empty payload or a bare
    ``AttributeError`` is the failure this file exists to prevent.

The retired spellings appear here as TEST DATA (``tests/`` is an excluded root
of the domain-agnostic audit); they no longer appear in ``src/`` at all.
"""

from __future__ import annotations

import copy
import pickle
import warnings

import pytest

from kgspin_loom.join_strategies.no_op_parity import NoOpJoinParams
from kgspin_loom.stitch.naive_join import (
    STITCHED_PATH_WIRE_FIELDS,
    Graph,
    NearMiss,
    StitchedPath,
    near_misses,
    stitch_two_hop,
)

CANONICAL = StitchedPath(
    seed="acme corp",
    left_predicate="offers",
    bridge="widget",
    right_predicate="treats",
    target="fever",
    bridge_display="widgets",
)

# The pre-rename spellings, as data. Each maps to the canonical name whose
# removal error must name it.
RETIRED_PATH_ATTRS = {
    "company": "seed",
    "company_predicate": "left_predicate",
    "offering": "bridge",
    "clinical_predicate": "right_predicate",
    "condition": "target",
    "offering_display": "bridge_display",
}
RETIRED_NEAR_MISS_ATTRS = {
    "clinical_surface": "right_surface",
    "candidate_financial_surface": "candidate_left_surface",
}
RETIRED_PARAM_ATTRS = {
    "financial_predicate": "left_predicate",
    "clinical_predicate": "right_predicate",
}


# --------------------------------------------------------------------------
# the aliases are GONE — and say so, naming the canonical fields
# --------------------------------------------------------------------------

@pytest.mark.parametrize("retired,canonical", sorted(RETIRED_PATH_ATTRS.items()))
def test_retired_stitched_path_attribute_raises_naming_the_canonical_field(
    retired, canonical
):
    with pytest.raises(AttributeError) as err:
        getattr(CANONICAL, retired)
    message = str(err.value)
    assert retired in message
    assert canonical in message
    assert "the pre-rename spellings were removed" in message


@pytest.mark.parametrize("retired,canonical", sorted(RETIRED_NEAR_MISS_ATTRS.items()))
def test_retired_near_miss_attribute_raises_naming_the_canonical_field(
    retired, canonical
):
    miss = NearMiss(right_surface="widgt", candidate_left_surface="widget",
                    reason="substring overlap")
    with pytest.raises(AttributeError) as err:
        getattr(miss, retired)
    assert canonical in str(err.value)


@pytest.mark.parametrize("retired,canonical", sorted(RETIRED_PARAM_ATTRS.items()))
def test_retired_join_param_attribute_raises_naming_the_canonical_field(
    retired, canonical
):
    params = NoOpJoinParams(left_predicate="offers", right_predicate="treats",
                            bridge_type="BRIDGE", target_type="TARGET")
    with pytest.raises(AttributeError) as err:
        getattr(params, retired)
    assert canonical in str(err.value)


def test_removal_is_silent_for_canonical_reads():
    """No warning, no error — reading a canonical field is untouched."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert CANONICAL.seed == "acme corp"
        assert CANONICAL.bridge_display == "widgets"


def test_the_error_getattr_does_not_break_copy_or_pickle():
    """The strict ``__getattr__`` must not swallow the protocol probes.

    ``copy`` and ``pickle`` look up ``__deepcopy__`` / ``__reduce_ex__`` with a
    default; a rename lecture raised for a dunder would break both.
    """
    assert copy.deepcopy(CANONICAL) == CANONICAL
    assert pickle.loads(pickle.dumps(CANONICAL)) == CANONICAL
    assert not hasattr(CANONICAL, "company")


# --------------------------------------------------------------------------
# payloads: canonical round-trips; a retired-name payload is REFUSED
# --------------------------------------------------------------------------

def test_canonical_payload_round_trips():
    payload = CANONICAL.as_wire()
    reread = StitchedPath.from_wire(payload).as_wire()
    assert {k: v for k, v in reread.items() if k != "rendered"} == {
        k: v for k, v in payload.items() if k != "rendered"
    }


def test_serialized_view_uses_canonical_wire_names():
    """The wire payload resolve_view emits carries no domain-flavored key."""
    payload = CANONICAL.as_wire()
    assert set(payload) == {"seed", "bridge", "bridge_key", "target", "rendered"}


def test_payload_written_in_retired_names_is_refused_not_silently_emptied():
    """AC: the removal's failure mode is loud, not an all-empty StitchedPath."""
    legacy = {
        "company": "acme corp",
        "offering": "widgets",
        "offering_key": "widget",
        "condition": "fever",
    }
    with pytest.raises(ValueError) as err:
        StitchedPath.from_wire(legacy)
    message = str(err.value)
    for canonical in ("seed", "bridge", "bridge_key", "target"):
        assert canonical in message
    assert "company" in message   # echoes the caller's own dead keys back


def test_a_partly_canonical_payload_still_reads():
    """One canonical key is enough — the guard catches wholly-retired payloads."""
    path = StitchedPath.from_wire({"seed": "acme corp", "company": "acme corp"})
    assert path.seed == "acme corp"


def test_empty_payload_is_an_empty_path_not_an_error():
    assert StitchedPath.from_wire({}).seed == ""


def test_wire_field_list_matches_the_dataclass_plus_the_fold_key():
    import dataclasses

    fields = {f.name for f in dataclasses.fields(StitchedPath)}
    assert set(STITCHED_PATH_WIRE_FIELDS) == fields | {"bridge_key"}


# --------------------------------------------------------------------------
# function kwargs: canonical required; retired spellings raise TypeError
# --------------------------------------------------------------------------

_LEFT = Graph(
    domain="left",
    entities=[{"text": "Acme Corp", "entity_type": "SEED"},
              {"text": "Widget", "entity_type": "BRIDGE"}],
    relationships=[{"subject": "Acme Corp", "predicate": "offers", "object": "Widget"}],
)
_RIGHT = Graph(
    domain="right",
    entities=[{"text": "Widget", "entity_type": "BRIDGE"}],
    relationships=[{"subject": "Widget", "predicate": "treats", "object": "Fever"}],
)


def test_stitch_two_hop_still_works_on_canonical_kwargs():
    paths = stitch_two_hop(_LEFT, _RIGHT, bridge_type="BRIDGE",
                           left_predicate="offers", right_predicate="treats")
    assert len(paths) == 1 and paths[0].seed == "acme corp"


@pytest.mark.parametrize("retired", sorted(RETIRED_PARAM_ATTRS))
def test_stitch_two_hop_refuses_retired_predicate_kwargs(retired):
    with pytest.raises(TypeError) as err:
        stitch_two_hop(_LEFT, _RIGHT, bridge_type="BRIDGE",
                       left_predicate="offers", right_predicate="treats",
                       **{retired: "offers"})
    message = str(err.value)
    assert retired in message
    assert "left_predicate" in message and "right_predicate" in message


def test_near_misses_refuses_the_retired_predicate_kwarg():
    with pytest.raises(TypeError) as err:
        near_misses(_LEFT, _RIGHT, bridge_type="BRIDGE",
                    clinical_predicate="treats")
    assert "right_predicate" in str(err.value)


def test_hop_predicates_are_required():
    with pytest.raises(TypeError, match="left_predicate and right_predicate are required"):
        stitch_two_hop(_LEFT, _RIGHT, bridge_type="BRIDGE")
    with pytest.raises(TypeError, match="right_predicate is required"):
        near_misses(_LEFT, _RIGHT, bridge_type="BRIDGE")
