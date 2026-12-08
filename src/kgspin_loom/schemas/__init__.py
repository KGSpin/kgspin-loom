"""Loom interface schemas — the contracts loom exposes to its neighbours.

These are pure data contracts (no I/O, no model code): the shapes core writes INTO
loom and a downstream tuning tool reads OUT of loom. Keeping them here,
dependency-free, makes both seams auditable in isolation.

  * :mod:`~kgspin_loom.schemas.lineage` — the FORENSIC immutable merge receipt
    (a client's why-merged panel), with calibrated confidence bound to its full
    model + calibration context.
  * :mod:`~kgspin_loom.schemas.export` — the shadow-mode JSONL label-export
    contract for a downstream tuning tool, with the raw surface and a stratified
    sampling strategy.
"""

from __future__ import annotations

from kgspin_loom.schemas.export import (
    ShadowExportRecord,
    confidence_stratum,
    stratified_sample,
    to_jsonl,
)
from kgspin_loom.schemas.lineage import (
    CandidateScore,
    LineageReceiptError,
    MergeReceipt,
)

__all__ = [
    "MergeReceipt",
    "CandidateScore",
    "LineageReceiptError",
    "ShadowExportRecord",
    "confidence_stratum",
    "stratified_sample",
    "to_jsonl",
]
