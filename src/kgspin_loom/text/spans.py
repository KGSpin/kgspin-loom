"""The generic span-NLP LOW-fidelity VARIANT bag.

Relocated out of the (deleted) ``sources/`` package in the boundary-correction
strip: ``span_nlp_metadata`` is GENERIC infrastructure — no domain knowledge, no
network — so it belongs with loom's text utilities, not with the data-source
plugins that left the repo.

It is the placeholder seam for free span-NLP-derived metadata (spaCy etc.):
LOW-fidelity search info for now, and the seam where domain-specific models plug in
later. Deterministic and dependency-free so the substrate stands up
without a heavy NLP stack; a real extractor swaps in behind the same shape.

PURE by contract: this module imports only loom's own pure text
normalizer and stdlib — no domain or network libraries.
"""

from __future__ import annotations

from kgspin_loom.stitch.naive_join import normalize_surface


def span_nlp_metadata(text: str, *, document_time: str | None = None) -> dict:
    """The LOW-fidelity span-NLP VARIANT bag for a relationship / non-listed ent.

    The span is the base layer that holds NLP metadata; rels/products inherit
    ``document_time`` from it (never their own minted date).
    """
    tokens = [t for t in normalize_surface(text).split() if t]
    return {
        "nlp_fidelity": "low",
        "extractor": "placeholder-span-nlp",
        "surface": text,
        "surface_tokens": tokens,
        "document_time": document_time,
    }
