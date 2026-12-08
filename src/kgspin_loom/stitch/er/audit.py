"""Cross-type merge-precision audit + DS gate.

The acceptance gate for cross-type ER is a HUMAN-audited merge-precision claim. A
naive target (point ≥0.98 at the 95% Wilson *lower bound*, n=100) is
mathematically impossible — a flawless 100/100 audit gives a Wilson LB of ≈0.963,
and LB ≥0.98 needs n≈190. This module
implements the CORRECTED, achievable gate:

    PASS  ⇔  n ≥ 100 audited cross-type snaps
             AND point precision ≥ 0.98
             AND 95% Wilson lower bound ≥ 0.95

An underpowered audit (n < 100 graded) CANNOT self-declare PASS — it returns
``UNDERPOWERED_HITL`` (blocking auto-pass). The stricter LB ≥0.98 floor
(n ≥ 190) is reported as an optional escalation, only pursued if the corpus supplies
the volume.

It also wires the two methodology requirements:
  * :func:`gold_density_readout` reports how many true cross-type org
    merge OPPORTUNITIES exist, so a low/zero merge count reads as "nothing to find"
    vs "logic too conservative" (never a confirmed null on a sparse slice).
  * :func:`normalization_artifact_scan` flags snaps whose surfaces were
    flattened by over-aggressive normalization ("The NVIDIA" / "NVIDIA Corp" →
    "nvidia"); :func:`build_dual_corpus_worklist` builds a worklist that names BOTH
    entities + their source docs so the human audits the ORIGINAL corpus text of
    each, not a second surface-string comparison.

Precision math (Wilson interval) is reused from
:mod:`kgspin_loom.snapping.audit` — one implementation, unit-tested there.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from kgspin_loom.snapping.audit import wilson_interval
from kgspin_loom.snapping.models.resolution import AuditResult
from kgspin_loom.snapping.normalize import normalize_surface
from kgspin_loom.stitch.er.snapper import CrossTypeSnap

# ── the corrected gate ────────────────────────────────────────────────────────
GATE_MIN_N = 100
GATE_POINT_PRECISION = 0.98
GATE_WILSON_LB = 0.95
# Optional stricter escalation: LB ≥ 0.98 is only reachable at n ≥ 190.
STRICT_LB = 0.98
STRICT_MIN_N = 190

GATE_PROTOCOL = (
    "Cross-type merge-precision gate: PASS iff n>=100 human-"
    "audited cross-type snaps AND point precision >=0.98 AND 95% Wilson lower "
    "bound >=0.95. n<100 graded => UNDERPOWERED_HITL (cannot auto-pass). Verdicts "
    "are graded against the ORIGINAL corpus text of BOTH entities, "
    "never a second surface-string comparison and never against the gold sample."
)


class GateVerdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNDERPOWERED_HITL = "UNDERPOWERED_HITL"


@dataclass
class CrossTypeGateResult:
    n_snapped: int
    n_graded: int          # agreed + disagreed (Ambiguous excluded from denominator)
    agreed: int
    disagreed: int
    ambiguous: int
    point_precision: float | None
    wilson_lb: float | None
    wilson_hb: float | None
    meets_n: bool
    meets_point: bool
    meets_lb: bool
    verdict: GateVerdict
    note: str
    strict_lb_available: bool = False

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict.value,
            "n_snapped": self.n_snapped,
            "n_graded": self.n_graded,
            "agreed": self.agreed,
            "disagreed": self.disagreed,
            "ambiguous": self.ambiguous,
            "point_precision": self.point_precision,
            "wilson_lb": self.wilson_lb,
            "wilson_hb": self.wilson_hb,
            "gate": {
                "min_n": GATE_MIN_N,
                "point_precision_min": GATE_POINT_PRECISION,
                "wilson_lb_min": GATE_WILSON_LB,
            },
            "meets": {"n": self.meets_n, "point": self.meets_point, "lb": self.meets_lb},
            "strict_escalation": {
                "wilson_lb_min": STRICT_LB,
                "min_n": STRICT_MIN_N,
                "available": self.strict_lb_available,
            },
            "note": self.note,
            "protocol": GATE_PROTOCOL,
        }


@dataclass(frozen=True)
class AuditedSnap:
    """A cross-type snap paired with a human verdict (graded vs source text)."""

    snap: CrossTypeSnap
    verdict: AuditResult | None = None


def evaluate_gate(audited: Iterable[AuditedSnap], *, n_snapped: int | None = None) -> CrossTypeGateResult:
    """Evaluate the corrected cross-type merge-precision gate over human verdicts."""
    audited = list(audited)
    agreed = sum(1 for a in audited if a.verdict is AuditResult.AGREED)
    disagreed = sum(1 for a in audited if a.verdict is AuditResult.DISAGREED)
    ambiguous = sum(1 for a in audited if a.verdict is AuditResult.AMBIGUOUS)
    graded = agreed + disagreed
    n_snapped = n_snapped if n_snapped is not None else len(audited)

    if graded == 0:
        return CrossTypeGateResult(
            n_snapped=n_snapped, n_graded=0, agreed=agreed, disagreed=disagreed,
            ambiguous=ambiguous, point_precision=None, wilson_lb=None, wilson_hb=None,
            meets_n=False, meets_point=False, meets_lb=False,
            verdict=GateVerdict.UNDERPOWERED_HITL,
            note="no graded (Agreed/Disagreed) verdicts — run the HITL source-text audit; "
                 "cannot auto-pass.",
        )

    point = agreed / graded
    lb, hb = wilson_interval(agreed, graded)
    meets_n = graded >= GATE_MIN_N
    meets_point = point >= GATE_POINT_PRECISION
    meets_lb = lb >= GATE_WILSON_LB
    strict_available = graded >= STRICT_MIN_N

    if not meets_n:
        verdict = GateVerdict.UNDERPOWERED_HITL
        note = (
            f"underpowered: {graded} graded < n={GATE_MIN_N} floor — cannot auto-pass. "
            f"Point precision={point:.4f}, Wilson LB={lb:.4f} so far."
        )
    elif meets_point and meets_lb:
        verdict = GateVerdict.PASS
        note = (
            f"PASS: n={graded}>=100, point={point:.4f}>=0.98, Wilson LB={lb:.4f}>=0.95. "
            + (f"Strict LB>=0.98 also reachable here (n>=190)." if strict_available
               else "Strict LB>=0.98 would require n>=190.")
        )
    else:
        verdict = GateVerdict.FAIL
        note = (
            f"FAIL: n={graded}>=100 but point={point:.4f} (need >=0.98) / "
            f"Wilson LB={lb:.4f} (need >=0.95). Conservative policy must tighten."
        )

    return CrossTypeGateResult(
        n_snapped=n_snapped, n_graded=graded, agreed=agreed, disagreed=disagreed,
        ambiguous=ambiguous, point_precision=round(point, 4), wilson_lb=lb, wilson_hb=hb,
        meets_n=meets_n, meets_point=meets_point, meets_lb=meets_lb,
        verdict=verdict, note=note, strict_lb_available=strict_available,
    )


# ── gold density of the cross-type slice ─────────────────────────────────────
@dataclass
class GoldDensityReadout:
    cross_type_opportunities: int
    snaps_made: int
    status: str
    note: str

    def as_dict(self) -> dict:
        return {
            "cross_type_opportunities": self.cross_type_opportunities,
            "snaps_made": self.snaps_made,
            "status": self.status,
            "note": self.note,
        }


def count_cross_type_opportunities(peers, policy) -> int:
    """Distinct surfaces that appear under >=2 same-equivalence-class types.

    A "true cross-type org merge opportunity" is a normalized surface attested by
    surfaces of two different ORG-class types (e.g. ``nvidia`` as both COMPANY and
    RESEARCH_LAB). Counting them lets a low merge count be read honestly.
    """
    by_surface: dict[str, set[str]] = {}
    classed: dict[str, set[str]] = {}
    for p in peers:
        cls = policy.class_names_for(p.surface_type)
        if not cls:
            continue
        s = normalize_surface(p.surface)
        by_surface.setdefault(s, set()).add(p.surface_type.strip().upper())
        classed.setdefault(s, set()).update(cls)
    n = 0
    for s, types in by_surface.items():
        # >=2 distinct types that share an equivalence class
        if len(types) >= 2 and classed.get(s):
            n += 1
    return n


def gold_density_readout(peers, snaps, policy) -> GoldDensityReadout:
    opportunities = count_cross_type_opportunities(peers, policy)
    made = len(list(snaps))
    if opportunities == 0:
        status = "Empty-slice"
        note = ("no cross-type org merge opportunities in this corpus slice — a zero "
                "merge count is 'nothing to find', NOT 'logic too conservative'. "
                "Do not claim a confirmed null.")
    elif made == 0:
        status = "Conservative-null"
        note = (f"{opportunities} cross-type opportunities exist but 0 snapped — "
                "investigate whether the policy is too conservative.")
    else:
        status = "Active"
        note = f"{made} snaps over {opportunities} cross-type opportunities in-slice."
    return GoldDensityReadout(opportunities, made, status, note)


# ── normalization-artifact check + dual-corpus worklist ──────────────────────
@dataclass
class NormalizationArtifact:
    surface: str
    normalized: str
    master_surface: str
    concern: str

    def as_dict(self) -> dict:
        return {
            "surface": self.surface, "normalized": self.normalized,
            "master_surface": self.master_surface, "concern": self.concern,
        }


# Leading tokens whose stripping can over-flatten a name ("The NVIDIA" → "nvidia").
_LEADING_NOISE = {"the", "a", "an"}


def normalization_artifact_scan(snaps: Iterable[CrossTypeSnap]) -> list[NormalizationArtifact]:
    """Flag snaps that hinge on over-aggressive normalization.

    Reports a snap when matching required dropping a legal suffix, a leading article,
    or case/punctuation from EITHER side — so a human confirms the flattening did not
    merge two genuinely distinct entities ("NVIDIA Corp" vs "NVIDIA Research").
    """
    from kgspin_loom.snapping.normalize import normalize_for_match

    artifacts: list[NormalizationArtifact] = []
    for s in snaps:
        raw_surface = s.surface.strip()
        norm_surface = normalize_for_match(raw_surface)
        raw_master = s.master_surface.strip()
        norm_master = normalize_for_match(raw_master)
        concerns = []
        # leading article stripped on either side
        first = raw_surface.lower().split()[:1]
        if first and first[0] in _LEADING_NOISE:
            concerns.append("leading-article-stripped on surface")
        mfirst = raw_master.lower().split()[:1]
        if mfirst and mfirst[0] in _LEADING_NOISE:
            concerns.append("leading-article-stripped on master")
        # legal-suffix / token flattening collapsed surface≠master into equality
        if norm_surface == norm_master and raw_surface.lower() != raw_master.lower():
            concerns.append(
                f"normalized-equal but raw-distinct ('{raw_surface}' vs '{raw_master}')"
            )
        if concerns:
            artifacts.append(NormalizationArtifact(
                surface=raw_surface, normalized=norm_surface,
                master_surface=raw_master, concern="; ".join(concerns),
            ))
    return artifacts


def build_dual_corpus_worklist(snaps: Iterable[CrossTypeSnap]) -> list[dict]:
    """A HITL worklist naming BOTH entities + their corpora.

    Each item instructs the human to open the ORIGINAL source documents for BOTH
    the surface and the master and confirm they are the SAME legal/economic entity
    — not a second surface-string comparison.
    """
    work = []
    for s in snaps:
        work.append({
            "surface": s.surface,
            "surface_type": s.surface_type,
            "master_canonical_id": s.canonical_id,
            "master_surface": s.master_surface,
            "master_type_native": s.master_type_native,
            "shared_class": s.shared_class,
            "snap_method": s.snap_method,
            "instruction": (
                f"Open the SOURCE documents for BOTH '{s.surface}' ({s.surface_type}) "
                f"and '{s.master_surface}' ({s.master_type_native} → {s.canonical_id}). "
                "Confirm from the original corpus text that they are the SAME real-world "
                "legal/economic entity. Grade: agreed | disagreed | ambiguous."
            ),
            "verdict": None,
        })
    return work
