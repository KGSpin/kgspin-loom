"""Generic-payload row + ingest builders for tests after the boundary-correction strip.

The EDGAR/CT.gov/arXiv-specific builders (``company_to_entity_row`` /
``study_to_entity_row`` / ``company_master_row`` / ``clinical_master_row``) and the
``Fake*Port`` stubs left the repo with the ``sources/`` package. These helpers build
the SAME generic storage-row shapes from plain payload dicts — with NO domain
extraction and NO network — so the storage / stitch / gate / batch / loom_service
tests keep exercising loom's join-execution surface against representative documents
submitted through the public ingest contract (coverage of the
join-execution surface must not drop when the domain sources are removed).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgspin_loom.schemas.contracts import flatten_search_terms
from kgspin_loom.ingest.batch_runner import IngestSource
from kgspin_loom.stitch.naive_join import normalize_surface
from kgspin_loom.temporal import parse_iso_utc


# ── the neutral extraction object an external lander submits ───────────────────
@dataclass
class GenericExtraction:
    """One already-extracted document's runner-shaped rows (the IngestSource payload)."""

    entities: list = field(default_factory=list)
    relationships: list = field(default_factory=list)
    spans: list = field(default_factory=list)

    def counts(self) -> dict:
        return {"entities": len(self.entities), "relationships": len(self.relationships),
                "spans": len(self.spans)}


def generic_ingest_source(name: str, *, entities=(), relationships=(), spans=()) -> IngestSource:
    """An :class:`IngestSource` wrapping one generic extraction (the public contract input)."""
    return IngestSource(name, [GenericExtraction(list(entities), list(relationships), list(spans))])


# ── listed-entity rows (mirror the deleted source→row mappers, from a plain dict) ──
def listed_company_entity_row(company: dict) -> dict:
    """A listed-COMPANY payload dict → a high-fidelity ``entity`` row (generic shape).

    Same row shape the removed ``company_to_entity_row`` produced: full payload in the
    VARIANT bag, the filing's own dates hoisted to ``event_time`` (reportDate) /
    ``document_time`` (filingDate), and ``search_terms`` flattened for exact-match.
    """
    name = company.get("name", "")
    filing = company.get("filing") or {}
    metadata = dict(company)
    ticker, cik, sic = company.get("ticker"), company.get("cik"), company.get("sic")
    canonical_key = f"COMPANY|{normalize_surface(name)}"
    return {
        "entity_id": canonical_key, "entity_type": "COMPANY",
        "canonical_key": canonical_key, "canonical_surface": name, "canonical_id": cik,
        "source_id": "listed-financial", "partition": ticker or "", "domain": "financial",
        "confidence": 1.0, "extraction_method": "edgar_api", "extraction_class": "deterministic",
        "ticker": ticker, "cik": cik, "sic": sic, "nct_id": None,
        "source_refs": [f"edgar:{filing.get('accession', '')}"] if filing.get("accession") else [],
        "event_time": parse_iso_utc(filing.get("reportDate"), field="reportDate"),
        "document_time": parse_iso_utc(filing.get("filingDate"), field="filingDate"),
        "ingestion_time": None, "metadata": metadata,
        "search_terms": flatten_search_terms(
            metadata, extra=[name, ticker, cik, sic, company.get("sicDescription")]
        ),
    }


def listed_trial_entity_row(study: dict) -> dict:
    """A listed-TRIAL payload dict → a high-fidelity ``entity`` row (generic shape)."""
    nct_id = study.get("nct_id", "")
    metadata = dict(study)
    start = (study.get("startDateStruct") or {}).get("date")
    completion = (study.get("completionDateStruct") or {}).get("date")
    canonical_key = f"CLINICAL_TRIAL|{nct_id.lower()}"
    return {
        "entity_id": canonical_key, "entity_type": "CLINICAL_TRIAL",
        "canonical_key": canonical_key, "canonical_surface": study.get("title") or nct_id,
        "canonical_id": nct_id, "source_id": "listed-clinical", "partition": "", "domain": "clinical",
        "confidence": 1.0, "extraction_method": "ctgov_api", "extraction_class": "curated",
        "ticker": None, "cik": None, "sic": None, "nct_id": nct_id,
        "source_refs": [f"ctgov:{nct_id}"] if nct_id else [],
        "event_time": parse_iso_utc(start, field="startDateStruct.date"),
        "document_time": parse_iso_utc(study.get("lastUpdate"), field="lastUpdate"),
        "ingestion_time": None, "metadata": metadata,
        "search_terms": flatten_search_terms(
            metadata, extra=[nct_id, study.get("sponsor"), study.get("phase"),
                             study.get("status"), completion]
        ),
    }


# ── master registry rows (the selector/search universe) ────────────────────────
def company_master_seed_row(
    *, cik: str, name: str, tickers, sic: str = "", sic_description: str = "",
    sic_class: str | None = None, exchanges=(), loaded: bool = False, market_rank=None,
) -> dict:
    """A ``company_master`` row from a plain payload (replaces the removed builder)."""
    norm = sorted({t.upper() for t in tickers})
    primary = norm[0] if norm else ""
    return {
        "cik": cik, "ticker": primary, "tickers": norm, "name": name,
        "sic": sic, "sic_description": sic_description, "sic_class": sic_class,
        "exchanges": list(exchanges), "market_rank": market_rank, "domain": "financial",
        "loaded": loaded,
        "search_terms": flatten_search_terms(
            None, extra=norm + [name, sic, sic_description, cik] + list(exchanges)
        ),
    }


def clinical_master_seed_row(
    *, nct_id: str, title: str = "", sponsor: str = "", conditions=(), status: str = "",
    phase: str = "", scope_tag: str = "", loaded: bool = False,
) -> dict:
    """A ``clinical_master`` row from a plain payload (replaces the removed builder)."""
    conditions = list(conditions)
    return {
        "nct_id": nct_id, "title": title, "sponsor": sponsor, "conditions": conditions,
        "status": status, "phase": phase, "scope_tag": scope_tag, "domain": "clinical",
        "loaded": loaded,
        "search_terms": flatten_search_terms(
            None, extra=[nct_id, title, sponsor, status, phase] + conditions
        ),
    }


# ── generic graph rows (for batch/gate live-DB coverage) ───────────────────────
def generic_entity_row(entity_id: str, *, surface: str, entity_type: str = "COMPANY",
                       domain: str = "generic") -> dict:
    """A minimal valid ``entity`` row from a generic surface (no domain extraction)."""
    md = {"surface": surface}
    return {
        "entity_id": entity_id, "canonical_key": f"{entity_type}|{normalize_surface(surface)}",
        "entity_type": entity_type, "canonical_surface": surface, "domain": domain,
        "confidence": 0.5, "extraction_method": "lander", "extraction_class": "heuristic",
        "source_id": "lander", "metadata": md,
        "search_terms": flatten_search_terms(md, extra=[surface]),
    }


def generic_relationship_row(rel_id: str, *, subject_surface: str, object_surface: str,
                             predicate: str = "offers", subject_type: str = "PRODUCT",
                             object_type: str = "COMPANY", domain: str = "generic") -> dict:
    """A minimal valid ``relationship`` row from generic surfaces (no domain extraction)."""
    md = {"surface": f"{subject_surface} {predicate} {object_surface}"}
    return {
        "rel_id": rel_id, "predicate": predicate, "predicate_raw": predicate,
        "subject_id": subject_surface, "object_id": object_surface,
        "subject_surface": subject_surface, "object_surface": object_surface,
        "subject_type": subject_type, "object_type": object_type, "domain": domain,
        "confidence": 0.5, "extraction_method": "lander", "extraction_class": "heuristic",
        "doc_id": f"doc:{rel_id}", "doc_path": "lander/doc", "evidence_text": md["surface"],
        "metadata": md,
        "search_terms": flatten_search_terms(md, extra=[subject_surface, object_surface, predicate]),
    }
