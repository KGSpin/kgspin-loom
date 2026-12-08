"""Cross-domain canonicalization precision audit.

Bridges are set-intersection on canonical entities, so a *false merge* ("Apple"
the fruit ↔ "Apple" the company) creates a giant false hub that stitches unrelated
source-graphs and poisons K-ranking — invalidating the world-graph. This is the
highest-severity correctness threat in the model. This tool makes
the canonicalization precision **falsifiable**:

* **Protocol (binding):** a **direct source-text audit** of n ≥ :data:`MIN_AUDIT_N`
  canonicalization/merge events. Each event is one ``(source_graph, canonical_key)``
  membership — "this document's mention of <surface> is correctly canonicalized to
  <canonical_key>". A human grades each against the **source text** (Agreed /
  Disagreed / Ambiguous). **Precision = Agreed / (Agreed + Disagreed)** (Ambiguous
  excluded), reported with a 95% Wilson CI. **Success = the CI lower bound > 0.90**
  (:data:`PRECISION_GATE`); if it fails, the assembly/merge logic is rejected.
  Precision is graded vs source text, NOT against the sampled gold corpus
  (off-gold ≠ false positive — the gold-data-sampling principle).

* **Recall preservation:** :func:`bridge_retention_rate`
  measures what % of *known gold bridges* present in the source-graphs survive into
  the assembled world-graph. Under-linking ER would silently produce a "sparse-slice
  null", so the result is **gold-density-gated**: a slice below
  :data:`~kgspin_loom.snapping.audit.MIN_GOLD_DENSITY` gold bridges is reported
  **Inconclusive**, never a confirmed null.

Reuses the proven Wilson-CI machinery from :mod:`kgspin_loom.snapping.audit`
(do not reinvent the statistics).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from kgspin_loom.snapping.audit import MIN_GOLD_DENSITY, wilson_interval

# The audit protocol's binding parameters (named constants, never inline magic).
MIN_AUDIT_N = 50          # minimum sample size for a reportable precision audit
PRECISION_GATE = 0.90     # success = 95% CI lower bound strictly above this

# Verdict vocabulary (graded against SOURCE TEXT).
VERDICT_AGREED = "agreed"          # the canonicalization is correct
VERDICT_DISAGREED = "disagreed"    # a false merge / poison-hub membership
VERDICT_AMBIGUOUS = "ambiguous"    # the source is genuinely unclear (excluded)

AUDIT_PROTOCOL = (
    "Direct source-text audit of n>=50 (source_graph, canonical_key) membership "
    "events. Human grades each vs the SOURCE TEXT (Agreed/Disagreed/Ambiguous). "
    "Precision = Agreed/(Agreed+Disagreed), Ambiguous excluded, 95% Wilson CI. "
    "Success = CI lower bound > 0.90. Gold is NOT used to grade precision."
)


@dataclass
class CanonEvent:
    """One canonicalization membership event, awaiting / carrying a verdict."""

    canonical_key: str
    source_graph_id: str
    entity_type: str
    surface: str
    document_frequency: int           # how many source-graphs share this key (hub size)
    verdict: str | None = None        # set by the human auditor

    def as_worklist_row(self) -> dict:
        """The row a human auditor grades (with the source-graph to read)."""
        return {
            "canonical_key": self.canonical_key,
            "source_graph_id": self.source_graph_id,
            "entity_type": self.entity_type,
            "surface": self.surface,
            "document_frequency": self.document_frequency,
            "instruction": (
                "Open the source document and confirm its mention of "
                f"'{self.surface}' truly refers to the SAME entity as the "
                f"canonical node '{self.canonical_key}'. "
                "Grade: agreed | disagreed | ambiguous."
            ),
            "verdict": self.verdict,
        }


def enumerate_canonicalization_events(
    index, *, admits=None, min_df: int = 2, restrict_source_graphs: set[str] | None = None
) -> list[CanonEvent]:
    """All canonicalization events that BRIDGE (a key shared by ≥ ``min_df`` graphs).

    Each event is a ``(source_graph, canonical_key)`` membership for a canonical
    key that appears in ≥ ``min_df`` source-graphs — i.e. a canonicalization that
    actually does bridge work (a single-document key cannot poison a bridge).
    ``admits`` (the lens bridge rule) and ``restrict_source_graphs`` (audit only a
    built world-graph) narrow the population. Order-stable so a seeded sample is
    reproducible.
    """
    events: list[CanonEvent] = []
    for ckey in sorted(index.by_canonical_key):
        holders = index.by_canonical_key[ckey]
        meta = index.key_meta.get(ckey, {})
        if admits is not None and not admits(ckey, meta):
            continue
        df = len(holders)
        if df < min_df:
            continue
        for sgid in sorted(holders):
            if restrict_source_graphs is not None and sgid not in restrict_source_graphs:
                continue
            events.append(CanonEvent(
                canonical_key=ckey,
                source_graph_id=sgid,
                entity_type=meta.get("entity_type", ""),
                surface=meta.get("canonical_surface", ckey),
                document_frequency=df,
            ))
    return events


def sample_for_audit(events: list[CanonEvent], n: int, *, seed: int = 13) -> list[CanonEvent]:
    """A reproducible random sample of ``n`` events (the audit worklist source)."""
    if n >= len(events):
        return list(events)
    rng = random.Random(seed)
    return rng.sample(events, n)


def build_worklist(sample: list[CanonEvent]) -> list[dict]:
    """The human-auditor worklist (rows to grade against source text)."""
    return [e.as_worklist_row() for e in sample]


@dataclass
class PrecisionAudit:
    """The precision readout + the binding pass/fail gate."""

    n_audited: int
    agreed: int
    disagreed: int
    ambiguous: int
    precision: float | None
    ci_low: float | None
    ci_high: float | None
    meets_gate: bool
    sample_below_min: bool
    false_merges: list[dict] = field(default_factory=list)
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "n_audited": self.n_audited,
            "agreed": self.agreed,
            "disagreed": self.disagreed,
            "ambiguous": self.ambiguous,
            "precision": self.precision,
            "precision_ci95": [self.ci_low, self.ci_high],
            "precision_gate": PRECISION_GATE,
            "meets_gate": self.meets_gate,
            "sample_below_min": self.sample_below_min,
            "min_audit_n": MIN_AUDIT_N,
            "false_merges": self.false_merges,
            "note": self.note,
        }


def precision_from_verdicts(graded: list[CanonEvent]) -> PrecisionAudit:
    """Precision + 95% Wilson CI from graded events; ``meets_gate`` = CI low > 0.90.

    Ambiguous is excluded from the denominator. ``sample_below_min`` flags an
    underpowered audit (n < :data:`MIN_AUDIT_N`) — the gate cannot pass on too few
    samples even if every verdict agreed.
    """
    agreed = sum(1 for e in graded if e.verdict == VERDICT_AGREED)
    disagreed = sum(1 for e in graded if e.verdict == VERDICT_DISAGREED)
    ambiguous = sum(1 for e in graded if e.verdict == VERDICT_AMBIGUOUS)
    false_merges = [
        {"canonical_key": e.canonical_key, "source_graph_id": e.source_graph_id,
         "surface": e.surface, "document_frequency": e.document_frequency}
        for e in graded if e.verdict == VERDICT_DISAGREED
    ]
    denom = agreed + disagreed
    graded_count = denom + ambiguous
    sample_below_min = graded_count < MIN_AUDIT_N
    if denom == 0:
        return PrecisionAudit(
            n_audited=graded_count, agreed=agreed, disagreed=disagreed,
            ambiguous=ambiguous, precision=None, ci_low=None, ci_high=None,
            meets_gate=False, sample_below_min=sample_below_min,
            false_merges=false_merges,
            note="no graded (Agreed/Disagreed) verdicts — run the human source-text audit",
        )
    ci_low, ci_high = wilson_interval(agreed, denom)
    meets_gate = (ci_low > PRECISION_GATE) and not sample_below_min
    note = "precision graded vs SOURCE TEXT (gold NOT used). "
    if sample_below_min:
        note += f"UNDERPOWERED: only {graded_count} graded < {MIN_AUDIT_N} — gate cannot pass."
    elif meets_gate:
        note += f"PASS: CI low {ci_low} > gate {PRECISION_GATE}."
    else:
        note += f"FAIL: CI low {ci_low} <= gate {PRECISION_GATE} — assembly/merge rejected."
    return PrecisionAudit(
        n_audited=graded_count, agreed=agreed, disagreed=disagreed, ambiguous=ambiguous,
        precision=round(agreed / denom, 4), ci_low=ci_low, ci_high=ci_high,
        meets_gate=meets_gate, sample_below_min=sample_below_min,
        false_merges=false_merges, note=note,
    )


# ---------------------------------------------------------------------------
# Bridge Retention Rate — recall preservation.
# ---------------------------------------------------------------------------


def bridge_retention_rate(
    index, world_source_graph_ids: list[str], gold_bridges: list[dict]
) -> dict:
    """% of known gold bridges that survive into the assembled world-graph.

    Each gold bridge: ``{canonical_key, source_graph_ids: [...]}`` — a bridge
    that, given the documents, SHOULD link those source-graphs in the world. A
    bridge is *retained* when its canonical key is present and still shared
    (df ≥ 2) among the world's source-graphs. Under-linking ER drops the rate.

    Gold-density-gated: below
    :data:`~kgspin_loom.snapping.audit.MIN_GOLD_DENSITY` gold bridges the slice is
    **Inconclusive**, never a confirmed null — a flat result on a sparse slice is
    underpowered, not success.
    """
    world = set(world_source_graph_ids)
    gold_n = len(gold_bridges)
    retained = 0
    missed: list[str] = []
    for gb in gold_bridges:
        ckey = gb["canonical_key"]
        expected = set(gb.get("source_graph_ids", []))
        present_holders = set(index.by_canonical_key.get(ckey, frozenset())) & world
        # retained iff ≥2 of the expected source-graphs carry the key in the world
        if len(present_holders & expected) >= 2:
            retained += 1
        else:
            missed.append(ckey)

    if gold_n < MIN_GOLD_DENSITY:
        return {
            "gold_density": gold_n, "retained": retained,
            "retention_rate": None, "status": "Inconclusive",
            "missed_bridges": missed,
            "note": (
                f"gold density {gold_n} < {MIN_GOLD_DENSITY}; sparse slice is "
                "Inconclusive, not a confirmed null. "
                "Confirm gold density on the bridged predicates before reading a flat result."
            ),
        }
    return {
        "gold_density": gold_n, "retained": retained,
        "retention_rate": round(retained / gold_n, 4), "status": "Reported",
        "missed_bridges": missed,
        "note": "bridge retention = gold bridges surviving into the world (recall preservation)",
    }
