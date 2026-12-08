"""Loom ingest/retrieval smoke after the interface `Predicate` deletion.

``kgspin-interface``
deletes the ``Predicate`` StrEnum, which froze one deployment's bundle
predicates into the contract layer. The wire field becomes an open ``str``,
matching ``graph_store.py``'s own rule that a predicate is "a domain VALUE,
never an enum".

Loom's job is to hold that line: it must never import the enum, and every
predicate must travel through ingest → assemble → stitch → serialize as an open
string. These tests are self-contained (no DB, no network) so the guard runs in
every CI lane, not only when a live store is up.

NOTE on the *other* ``Predicate``: ``kgspin_interface.join_spec.Predicate`` is
the query-predicate UNION type (``ComparisonPredicate | MatchPredicate | ...``)
used by the SurrealDB adapter. It is unrelated to the deleted StrEnum and is
NOT what this test forbids — :func:`test_no_predicate_strenum_import` pins the
distinction so a future reader does not "fix" the adapter by mistake.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from kgspin_loom.build.world_graph import (
    assemble_world,
    serialize_world,
    source_from_edge_list,
)
from kgspin_loom.stitch.naive_join import StitchSpec

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "kgspin_loom"

# The stitch vocabulary is caller-injected; these predicate strings are the
# TEST's own values — arbitrary open strings, deliberately not any real
# deployment's vocabulary.
STITCH_SPEC = StitchSpec(
    bridge_type="BRIDGE", seed_type="SEED", target_type="TARGET",
    left_predicate="left_rel", right_predicate="right_rel",
    predicate_mapping={"left_rel": "left_rel", "emits": "left_rel"},
    frequency_guard_types=frozenset({"BRIDGE"}),
)


def _world():
    left = {
        "entities": [{"text": "Acme", "entity_type": "SEED"},
                     {"text": "Widget", "entity_type": "BRIDGE"}],
        "relationships": [{"subject": "Acme", "predicate": "emits", "object": "Widget"}],
    }
    right = {
        "entities": [{"text": "Widget", "entity_type": "BRIDGE"},
                     {"text": "Outcome", "entity_type": "TARGET"}],
        "relationships": [{"subject": "Widget", "predicate": "right_rel", "object": "Outcome"}],
    }
    sources = [
        source_from_edge_list(left, {"id": "l1", "lens": "left", "partition": "P1"}),
        source_from_edge_list(right, {"id": "r1", "lens": "right",
                                      "extraction_class": "curated"}),
    ]
    return assemble_world(sources, stitch_pair=("left", "right"), stitch_spec=STITCH_SPEC)


def test_predicate_open_str():
    """Predicates are open ``str`` end to end — no enum anywhere in the flow."""
    world = _world()

    # 1. every assembled edge carries a bare str predicate
    predicates = [e["predicate"] for e in world.edges.values()]
    assert predicates, "fixture produced no edges"
    for p in predicates:
        assert type(p) is str, f"predicate {p!r} is {type(p).__name__}, not an open str"

    # 2. the raw source verb "emits" is canonicalized through the CALLER's
    #    injected predicate_mapping — an open-string table, not an enum lookup
    assert sorted(set(predicates)) == ["left_rel", "right_rel"]

    # 3. the stitch ran on caller-injected predicate strings
    assert len(world.stitched_paths) == 1
    path = world.stitched_paths[0]
    assert (path.left_predicate, path.right_predicate) == ("left_rel", "right_rel")
    assert type(path.left_predicate) is str and type(path.right_predicate) is str

    # 4. the serialized wire payload carries plain strings
    payload = serialize_world(world)
    for edge in payload["edges"]:
        assert type(edge["predicate"]) is str


def test_no_predicate_strenum_import():
    """AC-4 (static): loom imports no ``Predicate`` StrEnum from the interface.

    Walks every loom source file's import statements. Importing the *join_spec*
    query-predicate union is fine; importing the deleted enum module — or the
    top-level ``Predicate`` name — is not.
    """
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module == "kgspin_interface.predicate":
                offenders.append(f"{path.relative_to(REPO)}:{node.lineno}: {node.module}")
            elif node.module == "kgspin_interface":
                for alias in node.names:
                    if alias.name == "Predicate":
                        offenders.append(
                            f"{path.relative_to(REPO)}:{node.lineno}: "
                            f"from {node.module} import {alias.name}"
                        )
    assert not offenders, "deleted Predicate StrEnum imported in:\n" + "\n".join(offenders)


def test_join_spec_predicate_union_is_not_the_deleted_enum():
    """The adapter's ``Predicate`` is the query-predicate union, not a StrEnum."""
    join_spec = importlib.import_module("kgspin_interface.join_spec")
    predicate = getattr(join_spec, "Predicate", None)
    assert predicate is not None
    assert not isinstance(predicate, type) or not issubclass(predicate, str), (
        "kgspin_interface.join_spec.Predicate is a str subclass — the union type "
        "and the deleted StrEnum have been conflated"
    )


@pytest.mark.parametrize("predicate", ["acquired", "left_rel", "a-brand-new-verb", "ANY::thing"])
def test_arbitrary_predicate_values_ingest(predicate):
    """Any string is a legal predicate — nothing validates against a fixed set.

    With no injected ``predicate_mapping`` the canonicalization is identity
    modulo case/whitespace, so the value survives verbatim apart from folding.
    """
    src = source_from_edge_list(
        {"entities": [{"text": "A", "entity_type": "SEED"},
                      {"text": "B", "entity_type": "TARGET"}],
         "relationships": [{"subject": "A", "predicate": predicate, "object": "B"}]},
        {"id": "s1", "lens": "left"},
    )
    world = assemble_world([src])
    assert [e["predicate"] for e in world.edges.values()] == [predicate.strip().lower()]
