"""Snapping policy configuration — the risk dial as a parameter, not branched code.

The conservative→aggressive risk dial is a *policy
parameter on one matcher*, so the Dry-Run harness can run any
policy against production-shaped data and emit the blast radius before commit.
:class:`SnapConfig` is that parameter object.

DEFAULT IS SAFE: ``enable_fuzzy=False`` — Tier-0 EXACT-only. Fuzzy (Tier-1
FUZZY-NAME) is opt-in and bounded by DETERMINISTIC limits (Levenshtein ≤ 2 and a
Jaro-Winkler floor derived from a calibration set — never an LLM, never a
project-management term like "RICE").
"""

from __future__ import annotations

from dataclasses import dataclass

# ── snap_method vocabulary ──────────────────────────────────
# Tier-0 EXACT keys carry the matched key TYPE so the snap is auditable:
# "the system snapped surface X to master Y *because key type K was identical*".
# The key-TYPE vocabulary itself is caller-injected (the deployment's
# MasterRowSpec / alias map declares its own kinds);
# the label is derived generically from whatever type matched.
SNAP_EXACT_NAME = "exact:name"          # canonical-surface exact (within Tier 0)
SNAP_EXACT_STRONG_ALIAS = "exact:strong_alias"
SNAP_FUZZY_NAME = "fuzzy:name"          # Tier-1 (gated; opt-in)
SNAP_NONE = "none"                       # no-snap (canonical_id stays null)


def snap_method_for_key_type(key_type: str) -> str:
    """The auditable snap_method label for an exact match on ``key_type`` —
    derived, so caller-injected key types get honest labels with no loom table."""
    return f"exact:{key_type}"


# Generic key-type PRECEDENCE (strongest → weakest) — the DEFAULT for labeling
# the winning candidate's snap_method when ONE master is keyed by the surface
# under MULTIPLE of its own identity key-types. Loom ships only its OWN generic key types here (``strong_alias`` >
# ``name``); a deployment whose specs declare registry-grade key types injects
# its full ordering via ``SnapConfig.key_type_precedence``. Earlier in the tuple = stronger; any
# key-type not in the tuple sorts after the known ones and is treated as no
# stronger than ``name``. The precedence changes only the recorded label,
# never the snap target, confidence-by-tier, or the collision guard.
DEFAULT_KEY_TYPE_PRECEDENCE: tuple[str, ...] = ("strong_alias", "name")


@dataclass(frozen=True)
class SnapConfig:
    """The active snapping policy (the risk dial).

    The default is the Tier-0 EXACT policy that "ships first" under a standing
    acceptance: exact-only, fuzzy off. Everything is a typed
    parameter so a Dry-Run run can sweep policies without touching code.
    """

    # ── Tier 0 — EXACT (default) ───────────────────────────────────────────
    exact_strict_confidence: float = 1.0      # identical raw string
    exact_normalized_confidence: float = 0.95  # equal after conservative normalize
    # Key-type precedence for labeling multi-key winners (strongest first).
    # Defaults to loom's generic ordering; a deployment injects its own key
    # types here (no registry vocabulary in loom).
    key_type_precedence: tuple[str, ...] = DEFAULT_KEY_TYPE_PRECEDENCE
    # A surface shorter than this (after normalization) never snaps — a guard
    # against 1–2 char tokens, NOT the false-bridge mechanism (that is structural;
    # see ExactMatcher).
    min_surface_len: int = 2

    # ── Tier 1 — FUZZY-NAME (opt-in, gated, DETERMINISTIC) ─────────────────
    enable_fuzzy: bool = False
    # Deterministic bounds (calibrated, not intuition: see
    # matchers.fuzzy.CALIBRATION_PAIRS / calibrate()).
    fuzzy_max_levenshtein: int = 2
    fuzzy_min_jaro_winkler: float = 0.93
    # Don't fuzzy-match very short surfaces: Levenshtein ≤ 2 on a 3-char token
    # matches almost anything. Fuzzy requires real lexical mass.
    fuzzy_min_surface_len: int = 5
    # Frequency cap: if a surface's normalized form is an identity key across more
    # than this many DISTINCT masters, it is a collision — skip fuzzy entirely.
    fuzzy_max_candidate_collision: int = 1
    # Fuzzy confidence is bounded strictly below an exact match.
    fuzzy_max_confidence: float = 0.85
