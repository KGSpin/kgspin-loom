"""Configuration axis renames and their deprecated key shims.

Loom replaced the domain-flavored configuration
vocabulary with generics, each with an EMPTY / no-domain default:

  * the classification axis → ``class_code`` (see ``tests/test_membership_gate.py``)
  * the source-owner axis → injected ``PartitionSpec`` (loom default: no axis)
  * the short-key regex → injected ``key_shape`` (no default at all)
  * the trailing-suffix tiers → injected ``NormalizationPolicy`` (empty default)
  * the loader dispatch keys → file-SHAPE names + a caller-supplied map

The deprecated key shims those renames shipped have since been DELETED. What this file now asserts is that the
canonical keys work unchanged and that every retired spelling fails — loudly
where a caller could otherwise not tell, silently-into-the-empty-default only
where the documented default IS the safe answer. Each such case is named below.

The retired spellings appear here as TEST DATA (``tests/`` is an excluded root
of the domain-agnostic audit); they no longer appear in ``src/`` at all.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import pytest

from kgspin_loom.build.builder import BuilderDeps, looks_like_key, sources_from_surreal
from kgspin_loom.build.world_graph import (
    FORMAT_LOADERS,
    PartitionSpec,
    build_world_from_corpus,
    partition_of,
    resolve_format_loader,
)
from kgspin_loom.snapping.normalize import (
    EMPTY_NORMALIZATION_POLICY,
    NormalizationPolicy,
    default_policy,
    load_normalization_policy,
    normalize_for_match,
    normalize_for_match_strict,
)
from kgspin_loom.stitch import repository

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "normalization_policy.fixture.json"


def _warned(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(*args, **kwargs)
    return result, [str(w.message) for w in caught
                    if issubclass(w.category, DeprecationWarning)]


# --------------------------------------------------------------------------
# partition axis (finding L9)
# --------------------------------------------------------------------------

class _FakeClient:
    def __init__(self, ent_rows=(), rel_rows=()):
        self.queries: list[str] = []
        self._ent, self._rel = list(ent_rows), list(rel_rows)

    def query(self, sql, binds=None):
        self.queries.append(sql)
        return self._ent if "FROM entity" in sql else self._rel


def test_partition_is_absent_by_default():
    """Loom's default declares NO partition axis — the column is not selected."""
    client = _FakeClient(ent_rows=[{"canonical_surface": "Acme", "entity_type": "SEED",
                                    "domain": "left", "source_id": "s1"}])
    sources = sources_from_surreal(client)
    assert sources[0]["partition"] == ""
    assert all("issuer" not in q for q in client.queries)


def test_partition_column_is_injected():
    client = _FakeClient(ent_rows=[{"canonical_surface": "Acme", "entity_type": "SEED",
                                    "domain": "left", "source_id": "s1", "owner": "O1"}])
    sources = sources_from_surreal(client, partition=PartitionSpec(column="owner"))
    assert sources[0]["partition"] == "O1"
    assert any("owner" in q for q in client.queries)


def test_partition_spec_refuses_an_empty_column():
    with pytest.raises(ValueError, match="must name a physical column"):
        PartitionSpec(column="  ")


@pytest.mark.parametrize("column", ["owner; DROP TABLE entity", "owner, secret", "1owner", "own er"])
def test_every_reader_refuses_a_column_that_is_not_a_bare_identifier(column):
    """The rule sits on PartitionSpec, so no reader can interpolate a raw column (one reader used not to check it)."""
    with pytest.raises(ValueError, match="not a valid column identifier"):
        sources_from_surreal(_FakeClient(ent_rows=[]), partition=PartitionSpec(column=column))


def test_partition_of_reads_only_the_canonical_key():
    assert partition_of({"partition": "O1"}) == "O1"
    assert partition_of({}, "fallback") == "fallback"


def test_partition_of_ignores_the_retired_key():
    """A source dict on the retired spelling gets the DEFAULT, not a domain read.

    Documented degradation: for corpus assembly the default is the source's own
    id, i.e. "no partition axis" — loom's shipped default anyway. Nothing here
    can silently mis-group, because the retired key is simply not consulted.
    """
    value, messages = _warned(partition_of, {"issuer": "O1"}, "fallback")
    assert value == "fallback"
    assert messages == []


def test_partition_graphs_validates_the_injected_column():
    client = _FakeClient(ent_rows=[])
    with pytest.raises(ValueError, match="not a valid column identifier"):
        repository.partition_graphs(client, domain="left",
                                    partition=PartitionSpec(column="owner; DROP TABLE entity"))


def test_partition_graphs_groups_by_the_injected_column():
    rows = [
        {"canonical_surface": "A", "entity_type": "SEED", "owner": "O1"},
        {"canonical_surface": "B", "entity_type": "SEED", "owner": "O2"},
    ]
    graphs = repository.partition_graphs(_FakeClient(ent_rows=rows), domain="left",
                                         partition=PartitionSpec(column="owner"))
    assert [g.domain for g in graphs] == ["left:O1", "left:O2"]


def test_the_retired_graphs_function_is_gone():
    """The pre-rename entry point no longer exists at all."""
    assert not hasattr(repository, "issuer_graphs")
    assert hasattr(repository, "partition_graphs")


# --------------------------------------------------------------------------
# key shape (finding L3)
# --------------------------------------------------------------------------

def test_key_shape_is_required_and_injected():
    shape = r"^[A-Za-z]{1,5}([.\-][A-Za-z])?$"
    assert looks_like_key("ACME", key_shape=shape) is True
    assert looks_like_key("Acme Corporation", key_shape=shape) is False
    # a different deployment's shape, same function — no loom default
    assert looks_like_key("12-3456789", key_shape=r"^\d{2}-\d{7}$") is True
    with pytest.raises(TypeError):
        looks_like_key("ACME")


def test_key_shape_accepts_a_compiled_pattern():
    assert looks_like_key("ACME", key_shape=re.compile(r"^[A-Z]+$")) is True


# --------------------------------------------------------------------------
# normalization policy (finding L4)
# --------------------------------------------------------------------------

def test_loom_default_policy_is_empty(monkeypatch):
    monkeypatch.delenv("LOOM_NORMALIZATION_POLICY_CONFIG", raising=False)
    assert default_policy() is EMPTY_NORMALIZATION_POLICY
    assert not EMPTY_NORMALIZATION_POLICY
    # nothing is peeled without an injected policy
    assert normalize_for_match("Zephyr Dynamics, Inc.") == "zephyr dynamics inc"


def test_injected_policy_peels_both_tiers():
    policy = load_normalization_policy(FIXTURE)
    assert normalize_for_match("Zephyr Dynamics, Inc.", policy=policy) == "zephyr dynamics"
    assert normalize_for_match("Liberty Group", policy=policy) == "liberty"
    # strict keeps the ambiguous tier
    assert normalize_for_match_strict("Liberty Group", policy=policy) == "liberty group"
    assert normalize_for_match_strict("Zephyr Dynamics Inc", policy=policy) == "zephyr dynamics"


def test_policy_never_empties_the_surface():
    policy = load_normalization_policy(FIXTURE)
    assert normalize_for_match("Inc", policy=policy) == "inc"


def test_env_override_injects_the_policy(monkeypatch):
    from kgspin_loom.snapping import normalize as loom_normalize

    monkeypatch.setenv(loom_normalize._ENV_OVERRIDE, str(FIXTURE))
    loom_normalize._load_cached.cache_clear()
    try:
        assert normalize_for_match("Zephyr Dynamics, Inc.") == "zephyr dynamics"
    finally:
        loom_normalize._load_cached.cache_clear()


def test_retired_suffix_tier_key_parses_to_the_empty_policy(tmp_path):
    """A policy doc on the retired key peels NOTHING — loom's documented default.

    Safe by construction: the empty policy is the shipped default, so a caller
    that missed the rename gets stricter matching (surfaces stop merging), never
    a wrong merge. §13 of docs/domain-injection-config.md states this outcome.
    """
    doc = {"legal_suffix_tiers": {"safe": ["inc"], "ambiguous": ["group"]}}
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(doc))
    policy, messages = _warned(load_normalization_policy, path)
    assert policy.all_suffixes == ()
    assert not policy
    assert messages == []


def test_canonical_suffix_tier_key_parses(tmp_path):
    doc = {"suffix_tiers": {"safe": ["inc"], "ambiguous": ["group"]}}
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(doc))
    policy = load_normalization_policy(path)
    assert policy.safe_suffixes == ("inc",)
    assert policy.ambiguous_suffixes == ("group",)


def test_flat_policy_shape_is_accepted():
    policy = NormalizationPolicy.from_dict(
        {"safe_suffixes": ["inc"], "ambiguous_suffixes": ["group"]}
    )
    assert policy.all_suffixes == ("inc", "group")


# --------------------------------------------------------------------------
# loader dispatch keys (finding L8)
# --------------------------------------------------------------------------

def test_builtin_formats_are_named_by_file_shape():
    assert set(FORMAT_LOADERS) == {"edge_list", "collapsed_triples", "extract_document"}


RETIRED_FORMATS = {"naive_join": "edge_list", "clinical_gold_mvp": "collapsed_triples"}


@pytest.mark.parametrize("retired", sorted(RETIRED_FORMATS))
def test_retired_format_names_no_longer_resolve(retired):
    loader, messages = _warned(resolve_format_loader, retired)
    assert loader is None
    assert messages == []


def test_a_manifest_written_entirely_in_retired_formats_raises(tmp_path):
    """AC: an all-unrecognized manifest raises instead of assembling an EMPTY world.

    This is the loud half of the format removal. Unknown formats are still
    skipped individually (a manifest may legitimately carry shapes this path
    does not load) — but a manifest where NOTHING resolved would otherwise
    report success over nothing at all.
    """
    (tmp_path / "manifest.json").write_text(json.dumps({
        "lenses": {"left": {"sources": [
            {"id": "s1", "path": "a.json", "format": "naive_join"},
            {"id": "s2", "path": "b.json", "format": "clinical_gold_mvp"},
        ]}},
    }))
    with pytest.raises(ValueError) as err:
        build_world_from_corpus(tmp_path)
    message = str(err.value)
    assert "edge_list" in message and "collapsed_triples" in message
    assert "naive_join" in message          # echoes the manifest's own dead names
    assert "the pre-rename spellings were removed" in message


def test_a_manifest_with_one_known_format_still_skips_the_rest(tmp_path):
    """Partial skips stay legal — only a WHOLLY unresolved manifest raises."""
    (tmp_path / "a.json").write_text(json.dumps({"entities": [], "relationships": []}))
    (tmp_path / "manifest.json").write_text(json.dumps({
        "lenses": {"left": {"sources": [
            {"id": "s1", "path": "a.json", "format": "edge_list"},
            {"id": "s2", "path": "b.json", "format": "some_shape_we_do_not_load"},
        ]}},
    }))
    world = build_world_from_corpus(tmp_path)
    assert world is not None


def test_canonical_format_name_resolves_silently():
    loader, messages = _warned(resolve_format_loader, "edge_list")
    assert loader is FORMAT_LOADERS["edge_list"]
    assert messages == []


def test_caller_supplied_format_map_wins():
    sentinel = object()
    assert resolve_format_loader("my_shape", {"my_shape": sentinel}) is sentinel
    assert resolve_format_loader("unregistered") is None


# --------------------------------------------------------------------------
# BuilderDeps fallback rename (finding L2)
# --------------------------------------------------------------------------

def test_builder_deps_canonical_field():
    deps = BuilderDeps(lake_search=lambda *_: [], class_code_fallback=lambda k: "2834")
    assert deps.class_code_fallback("X") == "2834"


def test_builder_deps_refuses_the_retired_kwarg_naming_the_canonical_one():
    with pytest.raises(TypeError) as err:
        BuilderDeps(lambda *_: [], sic_fallback=lambda k: "2834")
    message = str(err.value)
    assert "sic_fallback" in message
    assert "class_code_fallback" in message
    assert "the pre-rename spellings were removed" in message
