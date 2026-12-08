"""The ``stitch-score/1`` explanation payload.

The R8 verification contract: **the payload alone must suffice for an independent
auditor to recompute the score exactly** and to trace every contributing term to
listed docs. These are the typed rows that payload materializes into. All display
strings use reference language ("mentions", "referenced in [doc]") — never
connection language (the badge law, §4.3.4.1).

Nothing here renders a connection, appears in a headline structure metric, or is a
probability: it is a bounded similarity RANK statistic with its evidence itemized.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

CONTRACT_VERSION = "stitch-score/1"


@dataclass(frozen=True)
class Stamp:
    """§4.3.3 stamp — a score is meaningful only at a store state (§4.3.4.6).

    ``n`` is store-wide N (``IncidenceStoreStats.n_reference_docs``); ``store_revision``
    and ``resolution_universe_fingerprint`` gate cross-stamp comparison (a persisted
    candidate list is invalidated on any delta). ``computed_at`` is caller-supplied
    (loom does not read a clock) so the payload stays reproducible.
    """

    contract_version: str
    n: int
    store_revision: str
    resolution_universe_fingerprint: str
    computed_at: str | None = None


@dataclass(frozen=True)
class GraphStat:
    """Per-graph header (§4.3.3 ``graphs``)."""

    graph_id: str
    content_key: str
    d_size: int  # |D(G)|
    total_mass: float  # Σ x_G (binary64)


@dataclass(frozen=True)
class TermRow:
    """One contributing shared entity (§4.3.3 ``terms[]``), ``idf(e) > 0``.

    Carries every input needed to recompute ``contribution = min(x_A, x_B)`` and to
    trace it to the listed contributing docs per graph.
    """

    canonical_id: str
    surface: str
    entity_type: str
    df: int
    idf: float
    n_a: int
    n_b: int
    x_a: float
    x_b: float
    contribution: float
    contributing_docs_a: tuple[str, ...]
    contributing_docs_b: tuple[str, ...]


@dataclass(frozen=True)
class ZeroWeightShared:
    """A shared entity discounted to exactly zero (``df(e) = N`` ⇒ ``idf = 0``).

    Shown explicitly: the user sees that a mega-cap is shared AND that it earns
    nothing (§4.3.3) — the honesty half of the mega-cap discount.
    """

    canonical_id: str
    surface: str
    df: int
    n_a: int
    n_b: int
    note: str = "ubiquitous — discounted to zero"


@dataclass(frozen=True)
class Diagnostics:
    """Display-only, NEVER ordering inputs (§4.3.3).

    Containments expose coverage asymmetry; the raw ``|D(G)|`` values expose the
    single-doc-graph case. The contract imposes **no numeric support floor** (a
    floor is a magic constant); the surface shows the evidence base instead.
    """

    containment_a: float  # Σmin / Σx_A
    containment_b: float  # Σmin / Σx_B
    d_size_a: int
    d_size_b: int


@dataclass(frozen=True)
class StitchScorePayload:
    """A candidate pair's full, recompute-exact explanation (§4.3.3).

    ``shared_docs`` is listed FIRST (verbatim-shared sources are the most honest and
    most dominant overlap evidence). ``score_identity`` records
    ``score = Σmin / (Σx_A + Σx_B − Σmin)`` so an auditor can verify the arithmetic.
    """

    stamp: Stamp
    graphs: tuple[GraphStat, GraphStat]
    shared_docs: tuple[str, ...]
    score: float
    sum_min: float
    sum_x_a: float
    sum_x_b: float
    terms: tuple[TermRow, ...]
    zero_weight_shared: tuple[ZeroWeightShared, ...]
    diagnostics: Diagnostics
    # comparator keys (semantic 1–3; presentation 4) — surfaced for the ranker and
    # for auditability of the total order (§4.3.2).
    shared_positive_count: int  # |S⁺|
    corroborated_support: int  # U = Σ_{e∈S} min(n_A, n_B)
    pair_content_key: str

    @property
    def score_identity(self) -> str:
        return "score = Σmin / (Σx_A + Σx_B − Σmin)"

    def as_dict(self) -> dict:
        """A plain-dict projection (JSON-friendly) for persistence / display."""
        d = asdict(self)
        d["contract_version"] = self.stamp.contract_version
        d["score_identity"] = self.score_identity
        return d
