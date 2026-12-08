"""Deterministic plural fold in the non-master normalize key.

Covers:
  * N1 — ``strip_trailing_plural`` / ``normalize_surface(..., fold_plural=True)``:
    "discrete GPUs" (post-C2-trim "GPUs") merges with "GPU" (type-scoped); the
    conservative exception list protects the sibilant/-us/-as class; short
    tokens are untouched; ``fold_plural=False`` (the default) is a byte-identical
    no-op, so master-alias matching (``snapping.normalize``) is unaffected.
  * N2 — the fold shifts the non-master `(type, normalized-surface)` key, so
    ``MergePolicy.fingerprint()`` must cross-miss cached snapshots keyed under
    the pre-fold normalizer, for policies that actually admit the non-master
    rung — mirroring the L3 tripwire-keying only-when-relevant shape.
  * Config layer — the exception list is injectable via
    ``$LOOM_PLURAL_EXCEPTIONS_CONFIG``, additive over the built-in default.
"""

from __future__ import annotations

import pytest

from kgspin_loom.engine import merge_policy as merge_policy_module
from kgspin_loom.engine.assembly import AssemblyIndex, resolve_view
from kgspin_loom.engine.merge_policy import (
    NONMASTER_NORMALIZER_VERSION,
    MergePolicy,
    MergeTier,
    SIGNAL_NONMASTER_EXACT,
)
from kgspin_loom.snapping.normalize import normalize_for_match, normalize_for_match_strict
from kgspin_loom.stitch.naive_join import Graph, NodeIndex, join_statistics, normalize_surface
from kgspin_loom.stitch.plural import (
    DEFAULT_PLURAL_EXCEPTIONS,
    default_plural_exceptions,
    load_plural_exceptions,
    strip_trailing_plural,
)

MASTER_SNAP = "master_snap"


# ══════════════════════════════════════════════════════════════════════════════
# N1 — strip_trailing_plural: the deterministic, conservative rule set
# ══════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("plural,singular", [
    ("gpus", "gpu"),
    ("cats", "cat"),
    ("chips", "chip"),
    ("boxes", "box"),        # sibilant -xes
    ("watches", "watch"),    # sibilant -ches
    ("dishes", "dish"),      # sibilant -shes
    ("sizes", "size"),       # sibilant -zes
    ("classes", "class"),    # double-s + es -> strip "es" only
    ("glasses", "glass"),
])
def test_strip_trailing_plural_folds_regular_plurals(plural, singular):
    assert strip_trailing_plural(plural) == singular


@pytest.mark.parametrize("word", [
    "gpu", "chip", "instrument",  # already singular, no trailing s
    "class", "pass", "access",    # double-s ending — never strip a lone char off "ss"
])
def test_strip_trailing_plural_leaves_non_plurals_alone(word):
    assert strip_trailing_plural(word) == word


@pytest.mark.parametrize("token", ["us", "as", "is", "gs", "s", ""])
def test_strip_trailing_plural_leaves_short_tokens_untouched(token):
    # tokens len<=2 are never stripped, regardless of trailing "s"
    assert strip_trailing_plural(token) == token


@pytest.mark.parametrize("word", sorted(DEFAULT_PLURAL_EXCEPTIONS))
def test_strip_trailing_plural_exception_list_is_never_mangled(word):
    # the conservative default exception list (sibilant/-us/-as class + short
    # function words) is returned byte-identical, never naively "s"/"es"-stripped
    assert strip_trailing_plural(word) == word


def test_strip_trailing_plural_no_ies_to_y_stemming():
    # explicitly NOT attempted (module docstring): "-ies" is never rewritten to
    # "-y" — "companies" is left with its plain trailing-s rule (not "company"),
    # and invariant plurals like "series"/"species" are simply untouched by any
    # -ies-specific rule (no stemming dictionary).
    assert strip_trailing_plural("companies") != "company"
    assert strip_trailing_plural("series") == "series"
    assert strip_trailing_plural("species") == "species"


# ══════════════════════════════════════════════════════════════════════════════
# N1 — normalize_surface(fold_plural=...): opt-in, byte-identical default-off
# ══════════════════════════════════════════════════════════════════════════════
def test_normalize_surface_default_is_byte_identical_no_op():
    # identity/None no-op acceptance line: fold_plural defaults False, so every
    # PRE-EXISTING call (no kwarg) is untouched by the fold.
    assert normalize_surface("Pfizer Inc.") == "pfizer inc"
    assert normalize_surface("GPUs") == "gpus"          # NOT folded by default
    assert normalize_surface("  COMIRNATY  ") == "comirnaty"
    assert normalize_surface("Bristol & Myers") == "bristol and myers"


def test_normalize_surface_fold_plural_folds_final_token_only():
    assert normalize_surface("GPUs", fold_plural=True) == "gpu"
    assert normalize_surface("GPU", fold_plural=True) == "gpu"
    # only the FINAL token folds (mirrors the legal-suffix stripper's scope) —
    # "discrete GPUs" post-upstream-trim becomes bare "GPUs" elsewhere in the
    # pipeline; this normalizer's own job is the trailing-token fold.
    assert normalize_surface("discrete GPUs", fold_plural=True) == "discrete gpu"


def test_normalize_surface_fold_plural_respects_exceptions():
    assert normalize_surface("Gases", fold_plural=True) == "gases"  # exception-protected
    assert normalize_surface("Gas", fold_plural=True) == "gas"


def test_normalize_surface_fold_plural_caller_can_override_exceptions():
    custom = frozenset({"widgets"})
    assert normalize_surface("Widgets", fold_plural=True, plural_exceptions=custom) == "widgets"
    assert normalize_surface("Widgets", fold_plural=True) == "widget"  # default: not excepted


# ── master-alias matching is UNCHANGED (N1's binding constraint) ──────────────
def test_master_alias_matching_never_folds_plural():
    # snapping.normalize builds on normalize_surface but never opts into
    # fold_plural — "Texas Instruments" (a real multi-token plural-looking
    # company name) must stay untouched on the master-snap path, and a
    # would-be-folded surface like "GPUs" must NOT collapse onto "GPU" there.
    assert normalize_for_match("Texas Instruments") == "texas instruments"
    assert normalize_for_match_strict("Texas Instruments") == "texas instruments"
    assert normalize_for_match("GPUs") == "gpus"
    assert normalize_for_match("GPUs") != normalize_for_match("GPU")


# ══════════════════════════════════════════════════════════════════════════════
# N1 — naive_join's own non-master key folds consistently (module-wide)
# ══════════════════════════════════════════════════════════════════════════════
def test_naive_join_node_index_folds_plural_surfaces_together():
    g = Graph("d", entities=[
        {"text": "GPUs", "entity_type": "PRODUCT"},
        {"text": "GPU", "entity_type": "PRODUCT"},
    ])
    idx = NodeIndex.build(g)
    # both surfaces resolve to the SAME (type, normalized-surface) key
    assert idx.has("PRODUCT", "GPUs")
    assert idx.has("PRODUCT", "GPU")
    assert idx.types_for_surface("GPUs") == idx.types_for_surface("GPU") == {"PRODUCT"}
    assert len(idx.by_key) == 1  # one folded key, not two


def test_naive_join_join_statistics_merges_plural_pair_type_scoped():
    financial = Graph("financial", entities=[{"text": "GPU", "entity_type": "PRODUCT"}])
    clinical = Graph("clinical", entities=[{"text": "GPUs", "entity_type": "PRODUCT"}])
    stats = join_statistics(financial, clinical)
    assert stats.merges_by_type.get("PRODUCT") == 1
    assert stats.total_merges == 1


def test_naive_join_type_scope_still_holds_under_the_fold():
    # apple-COMPANY and apple-OFFERING must stay distinct even after folding;
    # the fold only affects the SURFACE half of the (type, surface) key.
    financial = Graph("financial", entities=[{"text": "Apples", "entity_type": "COMPANY"}])
    clinical = Graph("clinical", entities=[{"text": "Apple", "entity_type": "OFFERING"}])
    stats = join_statistics(financial, clinical)
    assert stats.total_merges == 0


# ══════════════════════════════════════════════════════════════════════════════
# N1 — the production non-master rung (engine.merge_policy)
# ══════════════════════════════════════════════════════════════════════════════
def _ent(eid, sgid, etype, surface, ckey, **extra):
    row = {
        "entity_id": eid, "source_id": sgid, "domain": "",
        "entity_type": etype, "canonical_surface": surface, "canonical_key": ckey,
        "canonical_id": None, "master_type": None,
    }
    row.update(extra)
    return row


def _nonmaster_policy(tier=MergeTier.BALANCED):
    return MergePolicy(
        tier=tier,
        tier_signals={
            MergeTier.STRICT: frozenset(),
            MergeTier.BALANCED: frozenset({SIGNAL_NONMASTER_EXACT}),
            MergeTier.AGGRESSIVE: frozenset({SIGNAL_NONMASTER_EXACT}),
        },
    )


def test_gpus_and_gpu_fold_to_one_nonmaster_node_at_balanced():
    """The reference image: 'GPUs' and 'GPU' (type-scoped PRODUCT)
    collapse into a single (type, normalized-surface) key at BALANCED."""
    ents = [
        _ent("a", "d1", "PRODUCT", "GPUs", "PRODUCT|gpus-a"),
        _ent("b", "d2", "PRODUCT", "GPU", "PRODUCT|gpu-b"),
    ]
    idx = AssemblyIndex.from_rows(ents, [])
    view = resolve_view(idx, ["d1", "d2"], merge_policy=_nonmaster_policy())
    ids = {n["id"] for n in view["nodes"]}
    assert ids == {"PRODUCT|gpu-b"}  # deterministic min representative
    node = view["nodes"][0]
    assert set(node["source_graph_ids"]) == {"d1", "d2"}


def test_gpus_gpu_demo_signal_gate_telemetry():
    """Signal gate: the merge is attributable to the plural
    fold specifically via `normalize.plural_fold.merged_count`, not just green
    unit tests / a bare cluster count."""
    ents = [
        _ent("a", "d1", "PRODUCT", "GPUs", "PRODUCT|gpus-a"),
        _ent("b", "d2", "PRODUCT", "GPU", "PRODUCT|gpu-b"),
    ]
    idx = AssemblyIndex.from_rows(ents, [])
    view = resolve_view(idx, ["d1", "d2"], merge_policy=_nonmaster_policy())
    tel = view["stats"]["cluster_telemetry"]
    assert tel["normalize.plural_fold.merged_count"] == 1


def test_strict_excludes_the_rung_so_plural_pair_stays_separate():
    ents = [
        _ent("a", "d1", "PRODUCT", "GPUs", "PRODUCT|gpus-a"),
        _ent("b", "d2", "PRODUCT", "GPU", "PRODUCT|gpu-b"),
    ]
    idx = AssemblyIndex.from_rows(ents, [])
    view = resolve_view(idx, ["d1", "d2"], merge_policy=_nonmaster_policy(tier=MergeTier.STRICT))
    ids = {n["id"] for n in view["nodes"]}
    assert ids == {"PRODUCT|gpus-a", "PRODUCT|gpu-b"}


def test_exact_pair_without_plural_shape_does_not_inflate_the_plural_signal():
    # two ALREADY-exact surfaces (no plural involved) still fold via the
    # pre-existing exact-equality rung, but plural_fold_merged_count stays 0 —
    # the metric is specific to plural-attributable merges.
    ents = [
        _ent("a", "d1", "OFFERING", "Acme Widget", "OFFERING|a"),
        _ent("b", "d2", "OFFERING", "Acme Widget.", "OFFERING|b"),
    ]
    idx = AssemblyIndex.from_rows(ents, [])
    view = resolve_view(idx, ["d1", "d2"], merge_policy=_nonmaster_policy())
    tel = view["stats"]["cluster_telemetry"]
    assert tel["nonmaster_merged_members"] == 1
    assert tel["normalize.plural_fold.merged_count"] == 0


def test_none_and_identity_policy_never_fold_plural():
    ents = [
        _ent("a", "d1", "PRODUCT", "GPUs", "PRODUCT|gpus-a"),
        _ent("b", "d2", "PRODUCT", "GPU", "PRODUCT|gpu-b"),
    ]
    idx = AssemblyIndex.from_rows(ents, [])
    for policy in (None, MergePolicy()):
        view = resolve_view(idx, ["d1", "d2"], merge_policy=policy)
        ids = {n["id"] for n in view["nodes"]}
        assert ids == {"PRODUCT|gpus-a", "PRODUCT|gpu-b"}


# ══════════════════════════════════════════════════════════════════════════════
# N2 — cache-key impact: fingerprint cross-version miss (mirrors L3 tripwire)
# ══════════════════════════════════════════════════════════════════════════════
def test_nonmaster_normalizer_version_folds_into_fingerprint_when_rung_admitted():
    policy = _nonmaster_policy()
    fp_before = policy.fingerprint()
    try:
        merge_policy_module.NONMASTER_NORMALIZER_VERSION = NONMASTER_NORMALIZER_VERSION + 1
        fp_after = policy.fingerprint()
    finally:
        merge_policy_module.NONMASTER_NORMALIZER_VERSION = NONMASTER_NORMALIZER_VERSION
    # a bumped normalizer contract must cross-miss any snapshot cached under
    # the OLD version for a policy that actually runs the non-master rung.
    assert fp_before != fp_after
    assert policy.fingerprint() == fp_before  # deterministic / restored


def test_normalizer_version_does_not_disturb_policies_that_never_run_the_rung():
    # a MASTER_SNAP-only policy never touches `_nonmaster_exact_key` — its
    # cache must NOT cold-miss on a normalizer bump it can't observe (mirrors
    # the tripwire's only-when-relevant shape, avoiding needless store-wide
    # cache invalidation).
    master_only = MergePolicy(
        tier=MergeTier.BALANCED,
        tier_signals={t: frozenset({MASTER_SNAP}) for t in MergeTier},
    )
    fp_before = master_only.fingerprint()
    try:
        merge_policy_module.NONMASTER_NORMALIZER_VERSION = NONMASTER_NORMALIZER_VERSION + 1
        fp_after = master_only.fingerprint()
    finally:
        merge_policy_module.NONMASTER_NORMALIZER_VERSION = NONMASTER_NORMALIZER_VERSION
    assert fp_before == fp_after


def test_identity_policy_fingerprint_stays_empty_regardless_of_normalizer_version():
    identity = MergePolicy()
    assert identity.fingerprint() == ""
    try:
        merge_policy_module.NONMASTER_NORMALIZER_VERSION = NONMASTER_NORMALIZER_VERSION + 1
        assert identity.fingerprint() == ""
    finally:
        merge_policy_module.NONMASTER_NORMALIZER_VERSION = NONMASTER_NORMALIZER_VERSION


# ══════════════════════════════════════════════════════════════════════════════
# Config layer — injectable, domain-blind, additive
# ══════════════════════════════════════════════════════════════════════════════
def test_default_exceptions_used_with_no_env_override(monkeypatch):
    monkeypatch.delenv("LOOM_PLURAL_EXCEPTIONS_CONFIG", raising=False)
    assert default_plural_exceptions() == DEFAULT_PLURAL_EXCEPTIONS


def test_env_override_is_additive_over_the_builtin_default(tmp_path, monkeypatch):
    fixture = tmp_path / "plural_exceptions.yaml"
    fixture.write_text("version: 1\nexceptions:\n  - widgets\n")
    monkeypatch.setenv("LOOM_PLURAL_EXCEPTIONS_CONFIG", str(fixture))

    loaded = default_plural_exceptions()
    # the built-in safety net survives (additive, never replaced)...
    assert DEFAULT_PLURAL_EXCEPTIONS <= loaded
    # ...and the caller's addition is honoured.
    assert "widgets" in loaded
    assert strip_trailing_plural("widgets", loaded) == "widgets"
    assert normalize_surface("Widgets", fold_plural=True, plural_exceptions=loaded) == "widgets"


def test_explicit_path_argument_also_works(tmp_path):
    fixture = tmp_path / "plural_exceptions.yaml"
    fixture.write_text("version: 1\nexceptions: [gizmos]\n")
    loaded = load_plural_exceptions(str(fixture))
    assert "gizmos" in loaded
    assert DEFAULT_PLURAL_EXCEPTIONS <= loaded
